# Static muP forward scales

`DeepseekV3Mapper` applies `MuPNormExport` after mapping training tensor names to
HF names. The same folded tensors work in HF and in SGLang without additional
muP multiplications in the inference forward pass.

The exporter consumes `embed_scale`, `alpha_output`, `gated_norm_gain_mult`,
`gated_norm_gate_down_mult`, `branch_multiplier`, and `linear_attn_output_mult`.
Consumed configuration fields are reset to one. Their original values are
recorded in `mup_export` version 2. An export with all six factors equal to one
is an exact no-op, including on previously folded tensors.

## Residual branches

For a positive branch factor `b`, GatedNorm gain factor `g`, stored norm weight
`w`, and gate input matrix `U`, folding uses:

```
GatedNorm:             w_export = b * g * w
ZeroCenteredGatedNorm: w_export = b * (1 + g * w) - 1
Both:                 U_export = U / b
```

The inverse scaling of `U` preserves the input to the nonlinear gate. Scaling
only the norm weight would change that gate and therefore the model function.
The existing gate output matrix factor is folded independently.

Only `post_self_attn_layernorm` and `post_feedforward_layernorm` receive `b`.
Pre norms, Q/K norms, and the final norm keep their original branch-independent
gain. Dense MTP uses a decoder without the training branch multiplier, so its
post norms do not receive `b`. Sparse MTP does receive it.

Non-unit branch folding currently requires `layernorm_type: pre_post` or `post`,
uniform `GatedNorm` or `ZeroCenteredGatedNorm`, and `num_hidden_layers`. Exported
MTP post norms additionally require `mtp_block_type` (training config) or
`nextn_is_sparse` (HF config). Unsupported layouts fail explicitly. Each mapped
GatedNorm weight/up/down group must be present in one mapper chunk.

## Linear attention

For GDN and KDA, `linear_attn_output_mult` multiplies the mapped `out_proj.weight`
and its bias when present. It also covers the separate `linear_attn` path used
for attention distillation. MLA uses `o_proj` and is left unchanged.

These are static forward transformations. ProRes schedules and other training
callbacks are not folded by this helper. Mathematically equivalent folding can
introduce rounding differences for arbitrary factors in BF16; bitwise equality
is not a general guarantee.

Run focused tests from the `convertation` directory:

```
PYTHONPATH=. python -m pytest tests/unit/test_base_mappers.py \
  tests/unit/test_mup_norm_export.py tests/unit/test_mup_runtime_scaling.py
```
