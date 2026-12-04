# Supervised fine-tuning (SFT)

Set `dataloader.type: streaming_text` and `dataloader.sft_mode: true` to train on
stored supervision labels. Configure validation's dataloader separately. The
producer reads tokenized MDS rows; it does not tokenize text or create chat labels.

Streaming SFT additionally requires TP=1 and CP=1. All training configurations
use `full_dtensor: false`; see
[supported parallelism](config.md#supported-parallelism-on-this-branch).

## Input and collation

`token_field` and `labels_field` default to `tokens` and `labels`. They must decode
to matching one-dimensional arrays. Use a signed MDS dtype (`dtype: 2` for int64
or `dtype: 3` for int32) to preserve `IGNORE_INDEX` (`-100`). FIM and token-only
transforms are unsupported in SFT.

`TextSFTCollator` truncates rows to `training.seq_len`, preserves stored label
masks, and shifts labels once for next-token prediction. Each truncated row must
contain at least one stored supervised label. It right-pads to the longest stored
row in the batch, rounded to `padding_multiple` (default `1`), with `pad_token_id`
(default `0`); added labels are ignored. `training.seq_len` must be divisible by
`padding_multiple`.

The separate `token_mask` marks physical input positions, including prompts and
real tokens whose ID equals PAD. When supplied, an integer `seq_length` excludes serialized tail padding
while retaining stored width; without it, the stored row has no declared tail padding. The length must
lie within the stored extent, and labels throughout the tail must be ignored.
Physical validity is independent of CE supervision.

Embedding input padding has two independent controls:

| Setting | Default | Behavior |
| --- | --- | --- |
| `model.config.tok_embeddings.zero_padded_inputs` | `false` | Zero lookup outputs where the producer's physical `token_mask` is false; required for streaming SFT training or enabled SFT validation |
| `model.config.tok_embeddings.padding_idx` | `null` | Native dedicated-PAD row initialization and suppression of its embedding-lookup gradients |

For PAD=EOS, set `padding_idx: null` and `zero_padded_inputs: true`. Genuine EOS
inputs remain trainable, while physically padded occurrences become zero. The
same masked embeddings feed MTP and its PP carry. A distinct dedicated PAD can
retain native `padding_idx` independently of the output-masking flag.

Trainer binds the tokenizer EOS identity before model construction. A native
padding index that aliases the bound EOS, including a normalized negative index,
is rejected with a migration error. Direct builders can use native dedicated PAD
without a tokenizer; bind a known EOS with
`bind_embedding_eos_id(model_config, eos_id)` when the model has one so this safety
check also applies. Existing EOS-alias configs must explicitly migrate to the two
settings above; tokenizer identity no longer implicitly selects output masking.
Weights load without reinitialization; loading an older zero EOS row does not
restore the values that were lost in its earlier initialization.

Sequence-length warmup slices already shifted labels and retains the final
valid next-token target when its input token lies beyond the shortened input,
provided the target stays in the same packed document. The raw row count follows
supervised source positions that remain in the input, so it can be smaller than
the aligned target count when the known tail is retained. Warmup metrics count
the aligned labels that remain.

`logical_batch_size` defaults to `null`. When set, the loader collates at that
per-rank row count, then emits `training.local_batch_size` row slices with the
same padded width. It must equal the per-rank optimizer batch size and be
divisible by the local batch size. Streaming SFT requires `drop_last: true`,
so only full row batches reach training or validation. Checkpoints are saved
after complete optimizer steps; partial logical-batch replay is unsupported.
Native Streaming cursors support DP and batch-size changes, including repeated
resizes. Grouping and floating-point results may change. See
[streaming SFT resize](checkpoint.md#streaming-sft-resize) for compatibility.

## Packed documents

`packed_sft: true` requires SFT mode and tokenizer `eos_id` and `bos_id`. Positions
reset at adjacent physical EOS/BOS seams and at the transition to padding. Rows
are not repacked. The model must use Decoder VARLEN attention with BLOCK_CAUSAL
masking so attention and recurrent state respect document boundaries.

Training and validation prepare batches after callbacks. Preparation masks MAIN
targets across document boundaries while retaining producer-owned raw counts.
MTP targets require the consumed future inputs to stay within one document. If
their target input remains in the row, it must stay in that document too; a
known tail target remains eligible when warmup removes that input. Shifted
embeddings are zeroed at boundaries. The MTP input-horizon mask independently
restricts router statistics.

A packed storage row remains the original sample, including when it contains
multiple documents. [Batch metadata](batch-metadata.md) defines the separate
target, physical-input and router populations and their PP transport. The SFT
runtime passes labels and batch metadata separately to the loss.

## Loss policies

SFT uses one fixed LLMF row/microbatch objective. There is no `sft_loss`
configuration section, alternative recipe, or bug-fix switch.

MAIN CE sums each row's eligible losses and divides by its raw pre-shift target
count; MTP uses each head's eligible shifted-target count. Each invocation
averages its original rows, including rows with no selected positions.
Vocabulary z-loss follows CE. Router-z and sequence auxiliary terms use their
own local row means; expert penalties average retained assignments per invocation.
The executor supplies `1 / (DP * GA * PP_splits)` once to CE, final-hidden and
gradient splices before any internal backward. Sequence chunking preserves full
row denominators. Validation weights each invocation's row mean by its actual
row count before pooling. Global eligible-token and document-weighted
alternatives are not supported. Loss calls do not accept an optimizer-window
token denominator. Trainer token counts remain available for progress, callbacks
and empty-window validation.

Padding corrections are part of the implementation: invalid inputs do not
contribute to masked penalties or router statistics. These populations remain
separate from CE labels. See [padding-aware regularization](padding-aware-regularization.md)
for each regularizer's denominator, including the final-hidden raw MAIN count
and the expert microbatch assignment mean. Ordinary coefficients, placement,
`abs_zero_grad`, router-prefix selection and `padding_idx` remain model controls.
A zero coefficient still disables its penalty.

## Configuration migration

Remove the old `sft_loss` section, all `bug_fix_*` keys and their compatibility
aliases from user YAML and resolved configuration dumps. Removed keys are
rejected even when their value is false; they are not silently ignored. There is
no replacement switch for selecting the old defective behavior or alternative
objective. Existing model weights retain their format, but continuing a run that
used a different objective or disabled corrections is not a numerically identical
resume merely because its weights load.

### Dispatch capacity

The router keeps dense input and output shapes, but selects top-k experts only
for physical tokens, including prompt tokens. Padding receives expert IDs of
`-1` and zero routing weights. Dispatchers omit these assignments even with
`token_drop: null`; shared experts still operate on the dense input. Router
scores and logits retain their original sequence layout for masked auxiliary
losses.
The masked router currently requires ordinary score and mask tensors
(`tp=1`, `full_dtensor: false`); DTensor inputs fail explicitly.

Finite-capacity routing uses physical validity independently of loss masks.
Physical padding is excluded before expert counts, overload checks and score
selection; the original dense-token capacity formula and per-source quotas
remain. Missing required validity is an error. Retained scores are not
renormalized, and backend alignment padding is added after selection. With
`token_drop: null`, all assignments of physical tokens are retained.

## Runtime and validation

PP training and validation producers require
`padding_multiple == training.seq_len` and `drop_last: true`. Batches must retain
the configured full local batch and sequence shape after callbacks. Nonzero
router-z and final-hidden-z require PP=1.

Stored-label SFT and its batch metadata require CP=1. Ordinary pretraining keeps
its supported metadata-free CP path. Under CP, an active generic or MLA hidden-z
penalty rejects a partial physical token mask because complete per-row counts
are unavailable; all-true and all-false masks remain supported. Other
model-specific CP guards still apply.

An optimizer window with no final MAIN targets is rejected before model work;
empty local ranks or accumulation pieces are allowed when the global window is
nonempty. Required window counts are computed from batch masks before model execution;
there is no statistics model forward.

The built-in SFT validator restores incoming module training flags, loss
accounting, MoE counters and auxiliary bindings, including on exceptions. It
does not restore process random streams. Validation retains the default metric
composition, including its existing vocabulary/final-hidden terms, rather than
selecting a metric via policy equality.
[Checkpointing](checkpoint.md#sft-random-state) describes process random state
and loader continuation.

DeepEP compilation, FP8 AllToAll, GPT-OSS projection penalties, routed projection
penalties with hidden-dimension TP, and sparse-fused FP8 projection losses are
unsupported. FP8 projection penalties require
`sparse_fused_swiglu_quant: false`. FP8 HybridEP requires blocking dispatch
(`non_blocking_capacity_factor: null`).
