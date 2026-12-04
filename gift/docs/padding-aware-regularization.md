# Padding-aware regularization

Regularizers use physical validity and fixed row/microbatch reductions. The
[SFT loss policy](sft.md#loss-policies) describes the single objective, migration
rules and supported configurations; there are no padding-correction switches.

## Implementation ownership

The stateless formulas and reductions live in
[`aux_loss_math.py`](../torchtitan/models/common/aux_loss_math.py). They retain
separate target, physical-row, raw MAIN-count and routed-assignment reductions.
The shared LSE-square primitive uses a plain FP32 composition with a detached
row maximum. Feature width must be positive; dynamic routed rows include zero
and one. CUDA fusion, peak memory and throughput need backend validation.

Producers retain the application sites, including CE/chunk integration, model
hooks, auxiliary-gradient splices and final-hidden capture. Expert count
communication stays with the expert producer. `AuxLossTracker` and the existing
executor-supplied execution scale own weighting, accounting and reporting.

## Physical validity and router populations

Physical validity describes input positions, including prompts and genuine EOS
tokens even when PAD and EOS share an ID. It is separate from CE supervision.
Trainer and Validator require the producer's physical `token_mask` when an
active consumer needs it; ignored CE labels are not a substitute.

`tok_embeddings.zero_padded_inputs` explicitly enables physical embedding-output
masking and defaults to `false`; streaming SFT requires it to be `true`. Native
`padding_idx` independently retains dedicated-PAD row behavior. PAD=EOS uses
`padding_idx: null` with output masking, preserving genuine EOS lookup gradients.
See [SFT input and collation](sft.md#input-and-collation) for migration details.

Stored-length padding uses `seq_length` to exclude serialized tail positions.
Supplied lengths must be exact integers in range. Serialized tails must have
ignored labels. Without a stored length, all stored positions are physical.
Collation retains stored width.

Router-z, sequence auxiliary loss and `tokens_per_expert_E` share a statistical
population based on producer physical validity. `router_balance_without_prefix`
intersects that population with raw source supervision, independently of router-z. The MTP input-horizon correction further excludes origins whose
required future inputs cross a document boundary or enter padding. These choices
do not change CE eligibility, trunk hidden masks, route selection or the
centered expert-bias update algorithm.

## Router reductions

Router-z averages selected positions within each row, then averages rows.
Sequence auxiliary loss computes selection frequencies and mean router scores
within each row, with equal outer row weights. Empty selected populations
contribute zero. Both use the shared population above; no global-token or pooled
assignment objective is selectable.

## Hidden penalties

For hidden activations `h`, the per-position penalty is computed in float32:

```text
coefficient * logsumexp(abs(h.float()), dim=-1)^2
```

| Consumer | Fixed reduction |
| --- | --- |
| Generic and MLA hidden penalties | Average valid activations within each original row, then average local rows |
| Final-hidden penalty | Mask invalid inputs, divide each row by its raw MAIN pre-shift target count, then average local rows |

Empty rows contribute zero and retain their outer row weight. Extra attention or
MTP head axes average within each physical position. Generic hooks align BLD
and BLHD layouts on batch and sequence; stacked decoder/MTP outputs declare
their leading head axis. Chunked `lm_head` penalties use complete original-row
counts so chunk boundaries do not select a different objective.

`HiddenZLoss.abs_zero_grad` defaults to `0`, the ordinary absolute-value
derivative at zero. Setting `1` selects the positive derivative used by the
LLMF native kernel, without changing forward values. Generic hooks and MLA
latent specifications support it; unsupported expert projections reject a
nonzero setting. Physical masking is independent of this setting.

MLA Q latent penalties follow Q normalization and scaling. KV latent penalties
follow `kv_norm` and `alpha_kv` scaling, before K/V up-projection, so gradients
also reach KV norm parameters. Q and KV paths each use the appropriate physical validity. Generic, MLA and
expert projection penalties run only in training; the final-hidden penalty
also runs in evaluation under its fixed reduction.

## Expert projection reduction

Both w1 and w3 projection penalties exclude physical padding and synthetic
dispatcher rows. The router computes dense token-choice top-k. MoE excludes
source padding from its assignments before capacity selection and dispatch;
DeepEP/HybridEP accept the final expert IDs and weights. Source validity
is not exchanged across ranks. BF16 expert hidden z-loss selects the real-token
prefix before any buffer slack using the sum of per-expert counts. FP8 selects
real per-expert prefixes from raw and padded counts.
BF16 HybridEP requires `pad_multiple: null` or `1`; expert-group alignment
padding is supported only for FP8, which requires fused permute.
There is no routed-row mask or row-map projection for this reduction.
The denominator counts valid assignments in the current
microbatch's EP group. Routed top-k copies count as separate assignments.

Router monitoring excludes physical padding from assignment histograms and mean
scores within each microbatch. Microbatch means retain equal weight, followed by
the existing DP/CP mean reduction. Prompt tokens remain included; these metrics
describe demand before capacity dropping.

For CP=1 with EP, each destination contributes:

```text
(EP_degree / TP_degree) * local_masked_sum / max(ep_valid_assignments, 1)
```

Without an EP group, the reduction is a local masked mean with ownership scale
1. Empty destinations join the count reduction; an empty group contributes
zero. Both projections share one scalar int64 count reduction per affected
expert invocation. The executor's weight
`1 / (DP * GA * PP_splits)` applies once afterward to every local objective.
Other hidden penalties do not change this denominator.

For equally weighted microbatches with penalty sums/counts `2/1` and `12/3`,
the result is `(2 + 4) / 2 = 3`. Pooling surviving assignments across the window
would give `(2 + 12) / (1 + 3) = 3.5`; that reduction is unavailable.

Validity follows retained routes and EP ownership. Dispatchers receive source
padding as expert IDs of -1 and zero routing weights. Expert penalties use real
counts and padded group sizes; dispatchers do not exchange physical-token masks
or project them through row maps.

Required row and validity counts are prepared from batch masks. There is no
extra statistics forward; ordinary activation-checkpoint recomputation is
unchanged. Physical masks and EP count exchanges have runtime costs when their
penalties are active.
