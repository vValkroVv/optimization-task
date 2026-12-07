# Decoder batch metadata

`torchtitan.protocols.batch.BatchMetadata` carries per-microbatch context through
decoder forwards and language losses, including supported CP and PP paths. The container is immutable, but its
tensor leaves are borrowed. Do not mutate them until forward, activation
checkpoint replay, and loss/backward have finished using them. Metadata is runtime
context and is not saved in checkpoints. Stored-label SFT requires CP=1 and TP=1.
Token IDs are passed as model inputs.

## Fields

`B` is the number of original storage rows, including rows with packed documents.
`S` is the prepared input width after callbacks and truncation. Tensor fields are
optional and default to `None`; active consumers require their metadata. See
[SFT loss policies](sft.md#loss-policies) for the fixed reductions.

| Field | Type and shape | Meaning |
| --- | --- | --- |
| `mtp_heads` | `tuple[BatchMetadata, ...]`, default `()` | One child per training MTP head; empty during evaluation. |
| `positions` | Integer tensor `[B, S]` | Document-local positions for BLOCK_CAUSAL input; ordinary row positions otherwise. Used by attention, RoPE, MTP embedding isolation, and document-aware losses. |
| `token_mask` | Bool tensor `[B, S]` | Physical inputs, including prompt tokens. Independent of supervision and token IDs. |
| `token_labels_mask` | Bool tensor `[B, S]` | Producer-owned source supervision before shift and BOS target masking. Used when router populations exclude the prefix. |
| `pre_shift_target_counts` | Int64 tensor `[B]` | Supervised source positions retained in the input, before causal alignment and document-boundary masking. Warmup can retain an aligned tail target whose source input was cropped, so this count can be smaller than the aligned target count. |
| `input_horizon_mask` | Bool tensor `[B, S]` | Origins whose complete head input horizon is physical and within one document. Restricts MTP router statistics independently of CE targets. |

Metadata contains local invocation populations only. Training uses full batches
and the executor supplies one averaging scale, `1 / (DP * GA * PP_splits)`,
before model execution and any internal loss backward. Validation pools local
row means with actual row counts. Final MAIN token counts remain separate for
progress accounting and empty-window rejection.

## Targets and populations

Raw MAIN counts, eligible CE targets, physical inputs, and router populations are
separate quantities. The reference CE policy divides each MAIN row by its raw
count and each MTP row by its eligible shifted-target count. Hidden and router
objectives have their own fixed masks and denominators; they do not inherit CE
eligibility.

MTP children retain the trunk's positions, physical mask and source supervision
mask. The loss derives eligible target counts for each head from its shifted
labels; metadata carries only the raw source counts. Each child also carries its complete
input-horizon mask for router-z, sequence auxiliary loss, and balance counters. This does not
change CE eligibility or the physical mask for hidden penalties.

SFT MTP head `k` consumes inputs through position `t+k` and predicts the label
at `t+k`. Those consumed inputs must stay in one document. If the target input at
`t+k+1` remains in the row, it must stay in that document too; a known tail label
is eligible when warmup has removed only that input. Acceptance metrics use the
same eligible labels. `MTPLoss.__call__` takes `document_aware_loss=False` as an
explicit keyword; Trainer and Validator enable it for SFT. This policy is not a
metadata field. Pretraining leaves it disabled and
keeps row-tail target eligibility, even when document positions still isolate
attention and shifted embeddings.

## Preparation and pipeline transport

Training and validation call `prepare_decoder_batch` after producer and callback
processing. Packed MAIN boundary masking occurs after raw counts are finalized;
it must not replace them with counts derived from the masked labels.

PP splits raw dictionaries and labels by original rows with
`split_pipeline_batch`, then prepares each slice. Every slice retains its local
row counts and full sequence denominators.
Every stage receives the matching metadata through `kwarg_mbs`; targets remain
plain `[B, S]` labels. The schedule adapter passes metadata for `mb_index` into
the real deferred loss call and clears the binding after `step` or `eval`, even
on exceptions. Shape probes use the model/loss `metadata_probe` contexts.

The decoder passes metadata through transformer blocks, MTP heads and MoE. Final
hidden-z consumes explicit counts before final norm. Training and validation
pass explicit metadata on the supported CP and PP paths. Call language losses
with `loss(pred, labels, batch_metadata=metadata)`. Ordinary CE reads its
prepared token weights from `metadata.ce_weights` and passes the tensor to the
loss kernel.

Fully supervised HF text rows, including interleaved text, emit an int64 raw
count equal to their input width. CP recursively splits sequence tensors in
metadata while preserving the full-row int64 denominator and shared tensor
aliases.

Ordinary pretraining's CP path uses the same execution scale. Final-hidden-z
captures a local row mean and receives the scale once from the tracker.
When a generic or MLA hidden-z penalty is active, CP rejects a
partially valid physical `token_mask` because it does not carry complete
per-row counts for that masked reduction. All-true and all-false masks pass this
check. Model-specific CP guards remain separate.
