# Module-owned Muon contract

Status: implemented. Joint matrices share the resident routing path.
It replaces the container's name-based selection and model-wide head inference.
See [Muon architecture](muon_design.md) for execution and integration boundaries.

## Adding a module: CI coverage

Two automatic MR/main jobs check production module coverage. The first discovers
custom `nn.Module` classes from source without importing Torch. Every class needs
an explicit entry in `tests/unit_tests/muon_module_coverage.json`, even if it
inherits a supported module or is covered by a parent policy. The second builds
the registered model cases and isolated components on the meta device, then runs
strict collection on both complete trees and individual modules. Missing optional
dependencies fail this gate rather than skipping coverage. No forward, training,
GPU kernel or download is required.

For a new module with declarations, add a coverage entry such as:

```json
"torchtitan.models.common.new_module.NewModule": {
  "contract": "declared",
  "fixture": "components",
  "reason": "Projection uses Muon; gate and normalization use Adam."
}
```

Add its small constructor to `build_component_cases()` in
`tests/unit_tests/muon_component_cases.py`. If a shared registered model case
already constructs the class, use `"fixture": "registered_models"` instead;
no duplicate constructor is needed. Exercise configuration-dependent parameter
branches with additional cases in the shared model/component fixtures.

`declared` requires a class-local declaration and `IOptimSpecProvider`. Deliberate
`inherited` support still needs its own entry and strict coverage. `children`
checks that the module owns no parameters and delegates to its children;
`parameterless` checks that its whole tree has no parameters. `frozen` verifies
that its constructor disables every gradient. Reviewed `abstract` entries are
reserved for framework/strategy bases: their fixture must construct a concrete
descendant, and a directly instantiated base cannot use this exemption. Factory
entries can list their renamed output classes with `runtime_names`; each output
must actually be constructed and checked.
Experiments are outside this production gate. The gate verifies coverage and
geometry, while semantic decisions such as classifying a gate as Adam remain a
review responsibility.

Run the static check with `python3 scripts/ci/muon_module_inventory.py` and the
constructor check with
`python3 -m pytest tests/unit_tests/test_muon_repository_coverage.py`.

## Scope and expected behavior

For a simple module, start with two explicit roles rather than a custom method:

```python
from torch import nn
from torchtitan.protocols.optim import DeclarativeOptimSpec, OptimParamSpec

class GatedProjection(nn.Module, DeclarativeOptimSpec):
    # Define projection (bias=False) and gate using ordinary nn.Module code.
    optim_policies = (
        OptimParamSpec("projection", "muon"),
        OptimParamSpec("gate", "adam"),  # All trainable gate parameters.
    )
```

An unsplit policy may name an individual parameter or an entire child module subtree.
Module policies expand to parameter policies during collection, including optional
biases. Invalid paths and overlapping explicit declarations still fail. Module paths
apply one algorithm to all trainable descendants: Muon splits and router norm projection
require individual parameter paths.

Module policies infer no exceptions. A module-wide Muon policy is suitable for a
bias-free projection; when bias is present, declare `projection.weight` as Muon and
`projection.bias` as AdamW instead. A one-dimensional bias cannot use Muon.

`MatrixSplitSpec.group_size` explicitly combines adjacent base blocks (default 1).
It must divide `num_blocks` and cannot be combined with `sub_splits`. Generic
splits are literal and independent of global attention settings; head-aware
modules explicitly pass `options.head_split_group_size` into their split. This
also applies to batched matrices when grouping is declared on their split.

`MatrixSplitSpec.batch_ndim` counts leading tensor dimensions indexing independent
matrices, not mesh axes or specifically experts. For shape `(groups, rows, cols)` use
`batch_ndim=1`; for `(groups, heads, rows, cols)` use `batch_ndim=2`. Ordinary matrix
weights use the default zero. The public keyword was renamed from `expert_axes`;
version-1 checkpoint signatures remain stable for unchanged layouts.

Modules declare parameter semantics: Muon versus AdamW, logical matrix splits,
and optional assembly of multiple pieces into one matrix. The optimizer validates
and lowers these declarations into an executable plan. It does not infer module
semantics from parameter names, tensor rank, or the first attention layer it finds.

When Muon is selected, validation defaults to strict coverage. Every trainable
parameter must have exactly one policy. Missing declarations fail before training
and preferably before expensive distributed setup. An explicit
`unsupported_module_policy="adam"` sends uncovered parameters to AdamW and warns
with module types, parameter names, and counts. The default is `"error"`.

The fallback does not accept malformed declarations or conflicting ownership.
Frozen parameters require no optimizer policy.

## Interface

`IOptimSpecProvider` is an explicit interface implemented by custom parameter-owning
modules. Its method returns immutable declarations and performs no optimizer
construction, tensor gathering, device communication, or parameter mutation.

The public declaration API lives in `torchtitan.protocols.optim`:

```python
class IOptimSpecProvider(ABC):
    @abstractmethod
    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        ...
```

`MatrixSplitOptions` contains semantic choices such as head grouping and whether to
split output projections. It does not expose the entire optimizer config. Each
module uses its own dimensions to resolve those options, and rejects options it
cannot honor rather than silently skipping them.

The declaration types belong in `torchtitan/protocols/`, with no dependency on
the Muon runtime, Triton, distributed execution, or optimizer builders. Config
schema remains independent of these runtime declarations. The collector and
lowering code belong in `torchtitan/components/muon/`.

### Parameter identity and ownership

Declarations identify parameters by paths relative to the declaring module.
Paths are explicit references resolved against the live module, not regexes or
semantic name heuristics. This avoids retaining stale parameter objects after
parallelization replaces parameters. Diagnostics retain fully qualified paths.

A module may declare its own parameters, named descendant parameters, or a uniform
unsplit policy for a named child subtree. Subtree policies expand to every trainable
descendant without inferred exceptions; the declaring parent explicitly owns that
choice. Splits and router projection require individual parameter paths. Merely
implementing the interface does not certify unspecified custom children.

Two semantic custom declarations claiming the same parameter are an error.
Generic wrapper declarations set `ModuleOptimSpec.generic=True`; semantic parents
override these defaults. Both take precedence over exact built-in adapters. Parameterless
containers traverse their children and need no boilerplate implementation.

Coverage is checked by parameter identity as well as path: tied aliases must
resolve to one compatible policy and the parameter must be updated only once.
Conflicting policies across aliases fail. Intentional shared policies need a
canonical owner; alias handling must not depend on traversal order.

### Classification and logical matrices

`ModuleOptimSpec` contains explicit AdamW parameter policies and Muon matrix
declarations. AdamW means the existing AdamW path inside the same Muon optimizer,
preserving the single scheduler and optimizer state integration.

Each `MatrixSpec(name, pieces, dim)` concatenates its ordered
`MatrixPieceSpec(path, slices)` sources along tensor dimension `dim`. Pieces must
resolve to matrices after removing leading singleton batch dimensions. Arbitrary
transposes and reshapes are not part of this API. The validated slice mapping
is reversible so updates scatter back to their original parameter elements.

Convenience constructors can express whole matrices, per-head blocks, expert
stacks, and independent gate/up matrices. Independent matrices lower to `ItemSpec`;
joint assemblies lower to `JointMatrix`. Both use the same orthogonalization math,
with shared resident routing and reference execution. The runtime contains no per-model branches.

Policies classify whole parameters initially. All elements of a Muon parameter
must be covered exactly once by its matrix pieces. Mixing Muon and AdamW regions
inside one parameter is outside this contract and fails explicitly.

### Two different collection operations

1. Independent matrices may be batched by shape for execution. They retain
   separate orthogonalization and NorMuon statistics. This is an execution choice.
2. Multiple parameter pieces may be assembled into one logical matrix and
   orthogonalized jointly. This is a module declaration that changes the math.

Independent matrices lower to existing `ItemSpec` objects and retain resident
routing. Joint assembly lowers resolved `JointMatrix`/`JointPiece` objects into
logical items with explicit source rectangles. These use resident routing when
enabled, with a full-tensor reference fallback for unsharded or unrouted execution.
Joint NorMuon state belongs
to the assembled matrix and is stored on its first source parameter.

Joint sources must share optimizer hyperparameters and compatible update/state
semantics. Cross-model-part assembly is rejected in this design; otherwise it
would require cross-pipeline coordination beyond the current container boundary.

## Examples

### Static declarations without boilerplate

`DeclarativeOptimSpec` implements `IOptimSpecProvider.optim_spec()` from explicit
immutable class tables. It infers no roles from parameter names or shapes and
uses the same coverage, ownership, and geometry checks as a handwritten method.

```python
from torchtitan.protocols.optim import DeclarativeOptimSpec, OptimParamSpec

class Projection(nn.Module, DeclarativeOptimSpec):
    optim_policies = (
        OptimParamSpec("weight", "muon"),
        OptimParamSpec("bias", "adam"),
    )
    # Define weight, bias, and forward using ordinary nn.Module code.
```

Set `optim_matrices` to a tuple of `MatrixSpec` for static joint layouts.
Adding an undeclared raw trainable parameter still fails validation; subclassing
does not bypass that check. Standard supported child modules retain their own
policies unless the parent explicitly overrides them. For optional parameters,
configuration-dependent geometry, or `MatrixSplitOptions`, override `optim_spec()`
and return `ModuleOptimSpec` directly instead of building more class-table logic.

Subclass methods can append declarations with `ModuleOptimSpec.extend()` without
copying individual fields or losing inherited joint matrices:

```python
class GatedAttention(BaseAttention):
    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        # Preserve the parent's matrices and ownership precedence.
        return super().optim_spec(options=options).extend(
            OptimParamSpec("output_gate", "adam"),
        )
```

`extend(..., matrices=(...))` also appends matrix declarations. It does not replace
or override parent rules: conflicting policies still fail in the collector.
Generic reusable wrappers can set `optim_generic=True` on the declarative mixin;
semantic module declarations retain the default `False` and take precedence.
Class tables replace inherited tables; subclasses that add static rules should
explicitly use `optim_policies = Parent.optim_policies + (...)`. Dynamic base methods
can extend the declarative result, allowing subclasses such as GDN/KDA to supply
static gate rules while the base adds the option-dependent output split.

An attention module declares query rows split by its query-head count, key/value
rows split by its KV-head count, output columns split by its query-head count,
and biases assigned to AdamW. Different layers can use different layouts.

MLA declares latent down-projections as whole matrices and the fused KV
up-projection as explicit per-head K and V pieces. No central knowledge of names
such as `wkv_b` is required.

An expert module declares the expert axis and independent gate/up matrices,
including fused four-dimensional storage. A router declares AdamW and, if
supported, a separate typed router-norm projection annotation. Router projection
must also stop depending on name patterns.

A language-model head explicitly chooses AdamW even when implemented using
`nn.Linear`, whose generic adapter would otherwise choose Muon for its weight.
An embedding tied to that head has one AdamW policy and one update.

## Built-in PyTorch modules

Use an explicit adapter registry for supported exact built-in types:

- Linear: whole weight matrix with Muon; bias with AdamW.
- Embedding and supported normalization modules: AdamW.
- Parameterless containers: traverse children.

Other parameter-owning built-ins need adapters or explicit parent declarations.
Custom subclasses do not automatically inherit a built-in adapter: a subclass
can change semantics or add parameters. Unknown custom modules require the
interface, explicit parent coverage, or the configured AdamW fallback.

## Validation and lifecycle

The trainer calls `validate_model` only when the optimizer runtime provides this
optional hook. Muon implements it and collects a logical plan on the meta model
before parallelization; other existing optimizers keep their previous path. Muon then
recollects against final model parts at optimizer construction, resolving live
parameter paths and validating logical shapes again. No stale parameter objects
are retained across transformations. Before first-step collectives, participating
ranks compare the final plan, FQNs, shapes, and optimizer configuration.

The validator checks:

- Complete trainable-parameter coverage and explicit custom-module enablement.
- References belong to the declaring module's subtree and resolve to parameters.
- Unique ownership, including tied aliases.
- In-bounds pieces, complete source coverage, and no overlapping source elements.
- Two-dimensional matrix results and complete non-overlapping destination coverage.
- Compatible hyperparameters for joint matrices.
- Valid head groups, expert layouts, distributed placements, and model-part scope.

Each bound plan uses a version-2 signature for distributed agreement. Checkpoints
use version-3 per-parameter signatures of resolved classifications, logical
shapes, matrix source coordinates and NorMuon slot ordering. Unrelated parameters
can move between pipeline chunks without invalidating unchanged state. Joint
NorMuon matrices still require unchanged joint declaration indices because these
indices identify resident variance slots; changing those indices requires fresh
optimizer state. Unused declaration
options do not invalidate a compatible resume. Transparent framework wrapper
prefixes are excluded. Optimizer state also records NorMuon enablement, its
reduction layout, state dtype and canonical parameter identity; positional loads
that attach state to a different same-shaped parameter are rejected.

`MuonOptimizersContainer` allocates missing checkpoint buffers at step zero.
When using PyTorch's `get_optimizer_state_dict` or `set_optimizer_state_dict`
directly with a raw `Muon`, call `optimizer.initialize_checkpoint_state()`
first. This prevents DCP from creating the buffers through a synthetic training
step, which advances counters and can produce an undefined Adam update for
`eps=0`.

The container uses FP32 optimizer state. For a standalone `Muon` with
`state_dtype=torch.float16`, matrix momentum and NorMuon statistics use FP16.
Adam fallback parameters retain both moments in FP32 so that small squared
gradients survive accumulation. Loading FP16 moment tensors promotes their saved
values exactly. With positive `beta2`, a zero FP16 variance paired with a
nonzero first moment indicates lost history and requires a higher-precision
checkpoint or fresh state. When migrating a legacy standalone DCP checkpoint,
read its Adam moments into buffers matching the dtype in the source manifest
before calling `load_state_dict`. DCP casts into the supplied buffers and a
precast FP32 tensor no longer identifies its original FP16 storage.

Loading preserves configured floating-state precision even for bf16 parameters,
and keeps registered load-hook ordering. All ranks in the optimizer's routing
group must call native `load_state_dict` together, including ranks with empty
history. They check legacy FP16 moments before any rank installs the checkpoint.
Separate pipeline stages can load independently. A standalone optimizer over
local tensors with no routing group loads locally. Compatibility is validated for every
parameter before legacy metadata is migrated. Exact version-2 plans migrate to
per-parameter signatures. Version-1 declarations are accepted
only when their exact original declaration hash and relevant state-layout markers
match. Legacy raw selection requires its original layout/head markers; missing or
ambiguous metadata requires explicit migration or fresh optimizer state. Shape
equality alone is insufficient for NorMuon slots. Changing state-layout options
requires rebuilding the optimizer. Distributed ranks must agree on their model
part's plan before entering plan-dependent collectives.

## Usage and migration

Existing registered model families implement declarations in their shared and
model-specific modules. A new parameter-owning custom module must implement
`IOptimSpecProvider`, or its enabled parent must explicitly cover its parameters through
individual paths or a uniform unsplit subtree policy.
Names are used to resolve references and diagnose errors, never to infer semantics.

```python
class Projection(nn.Module, IOptimSpecProvider):
    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        return ModuleOptimSpec(policies=(
            OptimParamSpec("linear.weight", "muon", MatrixSplitSpec(num_blocks=4)),
            OptimParamSpec("linear.bias", "adam"),
        ))
```

To assemble two parameters jointly, declare both with unsplit `"muon"` policies
and add `MatrixSpec("joined", (MatrixPieceSpec("left"), MatrixPieceSpec("right")),
dim=0)` to `ModuleOptimSpec.matrices`. Pieces can partition parameters across
multiple joint matrices, but must cover every source element exactly once.

Set `optimizer.unsupported_module_policy="adam"` only when uncovered parameters
should deliberately use AdamW. It emits a warning. Invalid declarations still fail.
`adamw_patterns` overrides are rejected; replace them with module declarations.
Low-level `MuonSelection` remains available for callers supplying bare parameters,
but the model/container path always uses explicit declarations.

Packed projections and MLA sub-splits currently reject grouped heads greater than
one. They do not silently disable splitting. Joint sources must share optimizer
hyperparameters and device, and DTensor sources must cover the same mesh rank set.
All parameter gradient-presence flags must agree across ranks for distributed
module plans. Locally inactive ranks must provide zero gradients rather than
rank-varying `None` values. Shape, schedule, scheduler, resume, diagnostic, and
hyperparameter checks are coordinated before updates and parameter collectives.
This implementation exchanges compact validation hashes and flags each step;
its overhead has not been benchmarked, and future optimization must preserve the
same collective ordering and failure semantics.

Low-level `Muon(..., selection=plan)` binds the complete plan and resolves its joint
matrices and signature automatically. Explicit joint specifications must agree
with the plan. Shared module aliases contribute each matrix declaration once.

Core changes touch the trainer preflight extension point, protocol imports,
optimizer construction, and shared model definitions. Future upstream cherry-picks
must preserve these declarations and the early validation call. Parameter names and
model forward computation are unchanged.

### Starting from an Adam checkpoint

Set `optimizer.init_from_adam: true` only for the initial Adam/AdamW import. The
checkpoint loader requests source Adam fields through a load-only optimizer view,
then applies the usual backend adapter, including GFSDP2 flat checkpoint storage.
Ordinary optimizer saves and training steps fail until the import completes. Turn
the flag off when resuming the resulting Muon checkpoint; default resume remains
strict and never interprets Adam state automatically.

Muon matrices copy Adam's **biased** `exp_avg` directly as their initial momentum.
They start at step zero with zero NorMuon variance: Adam's elementwise second moment
does not describe the variance of an orthogonalized matrix. Adam-classified
parameters retain `exp_avg`, `exp_avg_sq`, and their source step, and require the
same beta settings. This transfers training history, rather than promising the
same updates as continued Adam training.

The import preserves model weights and target optimizer parameter groups, including
LR, decay, and per-group multipliers. On Adam import, scheduler restoration loads
progress counters while retaining the target schedule function and LR bases. It
immediately recomputes each target group's current LR, including newly added groups.
Ordinary optimizer resumes retain their existing scheduler restore behavior.
To start a new schedule, use the existing
`checkpoint.exclude_from_loading: ["lr_scheduler"]` setting. Missing or lazy source
history, AMSGrad/maximize, ambiguous identities, invalid layouts, and moments
that are nonfinite in the source or overflow the target state dtype are rejected.
Import also rejects a nonzero second moment that rounds to zero in target storage.
All local pipeline chunks validate before any imported state
is committed. Muon only loads the first moment, rather than allocating an unused
Adam second moment for matrix parameters.

For a standalone optimizer, provide source names when importing positional PyTorch
state. Named DCP state uses its FQNs directly:

```python
# Names follow the source optimizer's saved parameter-group order.
muon.load_adam_state_dict(
    adam.state_dict(),
    source_fqns=["projection.weight", "gate.weight", "gate.bias"],
)
# The target optimizer's groups and model weights stay unchanged.
```

`MuonOptimizersContainer.load_adam_state_dict(flattened_state)` accepts TorchTitan's
flattened, FQN-keyed optimizer state and imports every local pipeline chunk. Direct
imports clone moment buffers; the internal checkpoint load view may transfer its
owned buffers into live state to avoid a second model-sized allocation.

CheckpointManager reads the source manifest and stages each Adam moment in its
saved floating dtype. For tied weights it finds the name used by Adam, even if
module registration order has changed. Two separate Adam
histories for one tied target are ambiguous and fail the import. Direct DCP
callers can supply the same metadata and their checkpoint's optimizer key:

```python
reader = dcp.FileSystemReader(checkpoint_path)
view = optimizers.checkpoint_load_state(
    read_metadata=reader.read_metadata, state_key="optimizer"
)
dcp.load(
    {"optimizer": view, "lr_scheduler": schedulers.position_only_load_state()},
    storage_reader=reader,
)
```

The direct load view requires source metadata for tied targets. For untied
targets, `checkpoint_load_state()` without a reader accepts ordinary Adam
checkpoints with real-valued moments. It stages each requested moment in FP64
(twice the buffer size of FP32). DCP casts into these buffers before validation,
so this mode cannot verify the original storage type. With positive `beta2`,
a nonzero first moment paired with zero variance requires the manifest to
distinguish valid higher-precision history from a lost FP16 variance.
The scheduler view restores the Adam schedule position using the target's LR
bases and schedule function. For subsequent native Muon resumes, pass the
scheduler container directly to restore the saved LR groups and bases.
CheckpointManager selects the scheduler view for each load that imports Adam
history. Loading only the scheduler uses the native group checks.

## Verification

The CPU suites cover strict coverage, generic/semantic ownership, tied aliases,
invalid layouts, fallback warnings, heterogeneous head layouts, assembled-matrix
update equivalence, slice scatter, and optimizer checkpoint compatibility.
Five-step fixed-seed updates and buffers are bitwise equal to the legacy path for
matching attention, expert, and AdamW layouts, including bf16 and NorMuon cases.
Model-tree tests collect strict plans for every registered family and fused/MoE
variants on meta tensors; optional dependencies are required for their variants.
Import-only mocks can verify declarations when optional accelerator dependencies
are unavailable. These do not establish backend forward or numerical correctness.
CPU/mock adversarial cases cover low-precision checkpoint restoration, load-hook
ordering, positional state misattachment, live shape changes, and simulated
cross-rank validation failures without launching distributed processes.

Run the focused suites in a compatible development environment:

```bash
pytest tests/unit_tests/test_muon_contract.py \
       tests/unit_tests/test_muon_contract_runtime.py \
       tests/unit_tests/test_muon_joint.py \
       tests/unit_tests/test_muon_model_contracts.py \
       tests/unit_tests/test_muon_container.py
```

Distributed tests in `test_muon_module_distributed.py` require at least two CUDA
GPUs. They exercise module-plan routed/reference parity, sharded joint assembly,
and collective failure on rank disagreement. GPU execution and representative
training loss/convergence validation remain required before production rollout.
Joint assembly deliberately changes optimization and needs numerical validation
for each model configuration that enables it.
# Numerical options and Composer parity

Attention sigmoid output gates, GDN's `z_proj`, and KDA's output-gate
projections explicitly use AdamW. MLA defaults to separate K/V polar factors:
two whole matrices without head splitting, independent K/V blocks per head
with head splitting. Whole K/V matrices use joint logical items in resident routing.

AdamW parameters inherit the same `beta1`, `beta2`, and parameter-group
overrides as the standard AdamW container. Both Muon and AdamW parameters use
standard decoupled decay, `parameter *= 1 - lr * weight_decay`, with the
scheduled group LR. This replaces the stronger historical
`weight_decay * lr / initial_lr` rule and changes existing training trajectories.

`num_iters` defaults to 5 and accepts integers from 5 through 8. Additional
iterations use `(1.875, -1.25, 0.375)`. `renorm_update_rms` remains off by default;
`renorm_max_scale` controls its amplification cap (default 1.5, finite and at
least 1). BF16 remains the default orthogonalization dtype.

`nonfinite_input_policy="inherit"` is the default. With the default output
`nonfinite_policy="raise"`, a read-only scan rejects nonfinite gradients or
optimizer state before any parameter or state update. `"warn"` sanitizes inputs
and reports them; `"zero"` sanitizes silently. An explicit input policy
`"error"` rejects inputs regardless of the output policy.

An explicit `nonfinite_input_policy="repair"` repairs nonfinite moments and substitutes
nonfinite gradients with the repaired first moment. CUDA uses a fused Triton
sanitizer and reuses its output for the Nesterov combine in place, without
retaining an additional buffer per parameter between steps. The CPU fallback
uses PyTorch masks. Repairs
are reported through the existing nonfinite-check interval. CUDA read-only
checks count nonfinite entries without materializing full-size masks. Explicit
input policies override inherited behavior; output checks still apply separately.

Muon and its AdamW fallback require dense, strided gradients on each rank.
Distributed preflight rejects sparse gradients before either path updates weights
or moments.

## Communication streams

Routed Muon owns one communication stream per CUDA device, initialized lazily.
Routed packing, resident orthogonalization, and returned-piece updates use the caller's
current CUDA stream. Forward and reverse all-to-alls wait for their input on Muon's
communication stream, with completion events before compute consumes results.
Buffers are recorded on the communication stream to protect allocator lifetimes.

The next wave's forward transfer is queued before the current wave's resident
compute. All ranks use the same collective order; the memory estimate includes
one prefetched wave. CPU execution remains synchronous and creates no CUDA
streams. Joint matrices use the same resident path when routing is enabled;
unsharded or explicitly unrouted optimizers retain reference execution.

Momentum preparation, AdamW updates, and joint reference execution also use the
caller's current stream.
The routed memory estimate includes local Nesterov buffers and the selected
orthogonalization dtype, joint logical matrices, and local reverse-update buffers.

## Communication planning

`num_waves` is a positive integer and defaults to 4. Automatic wave selection is
deferred. Routing mode and wave count are fixed when the schedule is initialized;
changing them later requires a new optimizer rather than silently retaining old tables.
Resident assignment retains compute balancing and uses ownership locality
to break equal-load ties. Replicated forward regions prefer the resident's own copy.
Owner-to-self pieces bypass network packing; reverse updates still reach every
replica. A forward or reverse phase is skipped only when the complete wave metadata
shows that no rank needs remote transfer.

Each logical matrix carries its rectangular parameter sources and destination
ranges, so interleaved MLA K/V and matrices spanning multiple parameters route
without full-tensor gathers. First moments advance once per source parameter;
NorMuon moments remain per logical matrix and retain their checkpoint keys.

Static rank agreement uses initialization metadata. Healthy per-step preflight
exchanges seven int64 values per rank: an error flag, two 128-bit hashes for
gradient presence and runtime configuration, and two nonfinite input counts.
The configuration hash includes the boundaries of the ordered parameter groups
so every rank applies the same group's learning rate and decay to each parameter.
Strict input checks reuse this collective and host transfer; their counts are
interpreted only after configuration agreement. Python error details are gathered
only on failure, before any parameter-dependent collective.

The parallelism builder prepares one stage-wide optimizer group while every rank
still participates, before pipeline stages construct optimizers independently.
Its physical domain includes data replicas, sharding, context and tensor axes;
expert meshes repartition the same stage ranks. The runtime reuses that group for
preflight and routing. Direct optimizer construction without this prepared group
still requires an existing compatible covering group and fails explicitly otherwise.

GFSDP2 parameters use flat ragged ownership intervals inside fixed TP/EP partitions.
Routing decomposes these intervals into rectangular source pieces without allocating
per-element ownership maps or gathering full weights. Live replicas must have
identical ragged boundaries, as produced by the backend's deterministic bucket
partitioning. Unequal overlapping replica tilings fail after metadata gathering;
routing does not refine ownership boundaries. DCP resharding across runs remains
supported. FP32 momentum and Adam moments
retain ragged parameter placements. NorMuon shadows describe logical matrix statistics
and remain replicated reduced tensors. The GFSDP checkpoint adapter exposes ragged
parameter-shaped states as flat DCP leaves; reduced shadows pass through. DCP can
restore parameter-shaped state into different ragged ownership intervals, and newly
assigned residents seed their live statistics from loaded shadows.

GFSDP2 tensor parallelism remains unsupported by the backend. Its pipeline path
requires `Interleaved1F1B` and compatible resharding settings. CPU/mock coverage does
not establish CUDA/Triton/NCCL correctness or GPU numerical/performance equivalence.
