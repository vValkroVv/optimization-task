# Muon architecture

Muon optimizes logical matrices rather than inferring semantics from parameter names.
A model module declares which parameters use Muon or the AdamW path inside the same
optimizer, and which regions form independent or assembled matrices. See the
[module contract](muon_module_contract.md) for the public API and examples.

## Ownership and validation

`torchtitan/protocols/optim.py` contains immutable declarations without importing
PyTorch or the optimizer runtime. `DeclarativeOptimSpec` supplies a method from
static tables; `IOptimSpecProvider.optim_spec()` handles configuration-dependent layouts.

The collector resolves module-relative paths, checks complete trainable-parameter
coverage, rejects conflicting ownership, and validates reversible matrix geometry.
The trainer invokes the optimizer's model-validation extension point before
parallelization. Optimizer construction binds the plan to live parameters after
parallelization, with canonical names that omit framework wrapper segments.

Standard supported torch modules have adapters. Parameterless containers need no
boilerplate. Unsupported parameters fail by default; explicit Adam fallback warns.
The model owns semantics; it does not implement gathering, streams or state updates.

## Numerical behavior

Muon prepares the first moment and Nesterov direction, normalizes each logical
matrix in FP32, then applies Newton-Schulz orthogonalization. BF16 is the default
iteration dtype. Five through eight iterations are supported. Optional update RMS
renormalization has an explicit amplification cap and is disabled by default.

The training container defaults to BF16 communication, halving momentum/update
wire traffic while keeping persistent state in FP32. Set `wire_dtype="float32"`
for bitwise routed/reference tests. BF16 communication changes rounding and still
requires representative GPU convergence and throughput validation.

Gate/router control weights, biases, norms, embeddings and output heads use the
model-declared AdamW policies. Standard SwiGLU gate projections are matrix transforms
and use Muon. MLA can assemble whole K and V projections from interleaved storage,
or declare independent per-head blocks when head splitting is enabled.

Both optimizer paths apply standard decoupled decay, `weight_decay * current_lr`.
AdamW moments use the standard container's beta settings. By default, read-only
input validation rejects nonfinite gradients or state before updates. Inherited
`warn`/`zero` policies sanitize inputs with warnings or silently; explicit
`nonfinite_input_policy="repair"` substitutes repaired first moments and reports
repairs. Strict distributed checks reuse the seven-int64 step preflight.
Nonfinite output updates are checked separately.

Splitting changes the mathematical operation: independently orthogonalizing blocks
is different from orthogonalizing their concatenation. Batching independent matrices
of equal shape is only an execution choice and does not combine their statistics.

## Distributed execution

The runtime lowers declarations into logical items with rectangular sources and
reversible destination ranges. Rank slabs come from DTensor geometry or GFSDP2 partition-relative ragged intervals. Resident
assignment balances estimated Newton-Schulz work and uses ownership locality to
break ties. For a matrix with shorter side `s` and longer side `l`, the per-iteration
work estimate is proportional to `s*s*(2*l+s)`.

Resident-local pieces bypass network packing. Other pieces travel through forward
all-to-all, are orthogonalized by the resident, and return through reverse all-to-all
to every owning replica. Joint matrices use the same routing machinery.

On CUDA, pieces that exactly tile a contiguous FP32 parameter can share one
apply. After a piece returns, its input has already been consumed. The owner
writes the update into that part of the private Nesterov buffer and applies
the whole shard after the last piece. Other layouts and cautious groups use
piecewise apply. Aliased parameters or active diagnostics disable batching on the rank.

Muon owns one communication stream per CUDA device and uses the caller's current stream for
routed compute. Stream dependencies and allocator recording protect buffers. The
next wave's forward communication is queued before current-wave compute. The memory
estimate includes prefetch, Nesterov buffers, local returns and NorMuon shadows.
`num_waves` defaults to four; automatic selection is not implemented.

## Checkpoints and compatibility

First moments retain parameter placements. NorMuon statistics belong to logical
matrices, with resident state synchronized into replicated checkpoint shadows.
Loading preserves FP32 optimizer values even when model parameters are BF16.
Saving immediately after loading preserves restored NorMuon history.
For a routed joint matrix, every rank allocates the checkpoint tensor on the
first source parameter so distributed checkpoint loading can restore it on every rank.
Ordinary scheduler resume checks that saved LR lists match the optimizer's
parameter-group count. Adam-to-Muon import restores only scheduler progress.

Resolved per-parameter version-3 plan and state-layout signatures reject incompatible resumes before updating weights. Unrelated pipeline chunk membership does not change parameter identity. Joint NorMuon state still requires stable joint declaration indices. Unused split options do not change the resolved signature. Exact version-1 and version-2 hashes can migrate after all parameter states pass compatibility checks.
Changing logical splits, classification or state layout requires compatible explicit
migration or fresh optimizer state. Changing parameter identity/order after optimizer
construction also fails. See the contract's compatibility section for migration.

## Shared integration changes

When optimizer-state monitoring samples a step, `l2_norm/delta` measures the
actual weight change, including decay, storage rounding and router projection.
`l2_norm/direction` measures the update direction before LR scaling.
`l2_norm/grad_preclip` records the gradient before clipping.
When multiple sources sample the same step, each receives its requested
whole-parameter or per-expert norms from shared sums of squares.
With `per_expert_metrics`, a packed `GroupedExperts.w13_E2FD` reports w1
and w3 separately for each expert. GPT-OSS interleaves gate and up rows in
its first projection, so each expert gets one norm for the combined weight
and one for the combined bias.

Lazy protocol exports allow importing declarations without loading model/config
runtime dependencies. The declaration API uses optimizer-neutral provider/spec names, with `muon` and `adam` classifications. Model validation
is an optional runtime-class hook implemented by Muon; existing optimizers have no
hook and retain their previous behavior. Trainer code invokes the hook before
parallelization without building Muon-specific objects or imposing owner checks.

Muon plans, checkpoint signatures and monitoring callbacks share the same
canonical parameter names. Model additions describe existing
parameters and do not change forward computation, parameter names or checkpoint
conversion mappings. Future upstream cherry-picks must preserve the declarations,
lazy import boundary and trainer validation hook.

The math and kernel foundation was ported from Composer's Muon implementation in
[llm-foundry](https://gitlab.ai.cloud.ru/gigallms/llm-foundry), branch
`mkindulov/muon2`, commit `ede672be3`. Integration and module semantics are local
TorchTitan code.

## Validation limits

CPU/mock tests cover declaration coverage, layout geometry, routed exchange,
checkpoint continuation, nonfinite handling and stream ordering. They do not prove
CUDA/Triton/NCCL correctness, allocator behavior, training convergence or speedup.
Real distributed validation and at least ten-step performance measurements remain
required before production use. Adam-to-Muon imports have CPU/mock coverage; their
distributed checkpoint and training behavior still require hardware validation.

The integration suite defines twelve-step FSDP2 and GFSDP2 runs with Muon/NorMuon,
expert parallelism, and pipeline plus expert parallelism.
Checkpoint rows save at step ten and continue to step twenty with the same scheduler
horizon. GFSDP2 pipeline rows use its supported `Interleaved1F1B` schedule and retain
parameters after forward. GFSDP2 tensor parallelism remains unsupported by the backend.
These definitions are coverage targets, not evidence that GPU validation has run;
compare deterministic losses and gradients, then measure memory and throughput on
representative hardware before accepting numerical or performance claims.

The CI training catalog uses TP=1. To validate NorMuon pretraining with
FSDP2 and TP=2 on four GPUs, run:

```bash
NGPU=4 ./run_train.sh configs/experiments/gift_moe_debug_muon.yaml \
    --parallelism.fsdp_backend fsdp2 --parallelism.data_parallel_shard_degree 2 \
    --parallelism.tensor_parallel_degree 2 --parallelism.enable_sequence_parallel false \
    --optimizer.use_normuon true --training.steps 12
```


## YAML configuration

The optimizer is registered as `type: muon` in the lightweight schema package.
Import `configs/presets/optimizers/muon.yaml`, or start with
`configs/experiments/gift_moe_debug_muon.yaml` and its `_ep` variant. The runtime
container keeps `MuonOptimizersContainer.Config` as the schema alias; configs do
not import Torch or construct routing groups. The trainer resolves runtime owners
through `owner()` and creates the optimizer's stage domain before stage-local
pipeline work.

```bash
CONFIG_FILE=configs/experiments/gift_moe_debug_muon.yaml ./run_train.sh
```

Old Python model/config registries were removed by the YAML migration on main.
Muon integration definitions use the experiment YAML paths, including resume,
EP, PP and FSDP2/GFSDP2 variants. Model parameters and their checkpoint names
are unaffected by extracting the configuration classes.


## Numerical and resume safeguards

Normalization preserves the ordinary FP32/BF16 arithmetic and uses a max-scaled
fallback when a finite matrix overflows the FP32 norm reduction. FP16 reciprocals
stay in FP32 until normalization completes, including for zero gradients. The
fallback adds device reductions and temporary passes even for ordinary inputs;
its GPU throughput cost has not been measured. The memory estimate includes the
additional low-precision normalization workspace.

Parameter updates retain their computation dtype until learning-rate scaling and
storage, so a finite FP32 Adam direction cannot overflow an FP16 parameter merely
because it was cast before scaling. For FP16 and BF16 parameters, cautious decay
and the gradient update are computed in FP32 with a single final cast, including
for strided column slices. This can change the last bits of an update relative
to a checkpoint continued with an earlier implementation.

Nonempty checkpoint states must have the required moments, nonnegative integer
step counters, and correctly shaped/dtyped NorMuon histories. Compatibility is
validated before metadata migration or parameter mutation, including coordinated
rank error handling. Per-parameter step counters participate in rank agreement.
An empty first Muon gradient batch defers routing initialization rather than
permanently selecting the reference path. Existing partial-first-gradient checks
remain in force when a routing schedule is first built.
