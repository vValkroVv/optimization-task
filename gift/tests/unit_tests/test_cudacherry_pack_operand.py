# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Cudacherry's explicit scale-layout ABI and FP8 logical-shape metadata."""

import pytest
import torch

from torchtitan.ops.float8.fp8_tensor import Float8BlockwiseQTensor, InputLayoutType


@pytest.mark.parametrize("block_dim", [1, 2])
def test_fp8_constructor_requires_explicit_scale_layout(block_dim):
    data = torch.empty((256, 512), dtype=torch.float8_e4m3fn, device="meta")
    scale = torch.empty((4, 256), dtype=torch.float32, device="meta")
    with pytest.raises(TypeError, match="scale_block_first"):
        Float8BlockwiseQTensor(data, scale, torch.bfloat16, block_scaling_dim=block_dim)


def _cudacherry_api():
    pytest.importorskip("cudacherry.tensor.binding")

    from cudacherry.tensor.binding import pack_operand, qtensor_class
    from torchtitan.ops.float8 import _cudacherry
    from torchtitan.ops.float8.fp8_tensor import (
        Float8BlockwiseQTensor,
        InputLayoutType,
    )

    return (
        _cudacherry,
        pack_operand,
        qtensor_class,
        Float8BlockwiseQTensor,
        InputLayoutType,
    )


def _assert_metadata_round_trip(value):
    names, metadata = value.__tensor_flatten__()
    assert names == ["_data", "_scale"]

    saved_tensors, saved_metadata = value.prepare_for_saving()
    assert saved_metadata == metadata
    assert saved_metadata.orig_dtype is value._orig_dtype
    assert saved_metadata.orig_shape == tuple(value.orig_shape)
    assert saved_metadata.input_layout_type is value._input_layout_type
    assert saved_metadata.block_scaling_dim == value._block_scaling_dim
    assert saved_metadata.scale_block_first is value._scale_block_first

    inner_tensors = dict(zip(names, saved_tensors, strict=True))
    restored_values = (
        saved_metadata.restore(*saved_tensors),
        type(value).__tensor_unflatten__(inner_tensors, saved_metadata, None, None),
    )
    for restored in restored_values:
        assert type(restored) is type(value)
        assert restored._data is value._data
        assert restored._scale is value._scale
        assert restored._input_layout_type is value._input_layout_type
        assert restored._block_scaling_dim == value._block_scaling_dim
        assert restored._scale_block_first is value._scale_block_first
        assert tuple(restored.orig_shape) == tuple(value.orig_shape)


@pytest.mark.parametrize(
    ("producer", "data_shape", "scale_shape", "layout", "block_dim", "block_first"),
    [
        ("vec128", (256, 512), (4, 256), 0, 1, True),
        ("vec128_transposed", (512, 256), (4, 512), 1, 1, True),
        ("block128", (256, 512), (2, 4), 0, 2, False),
        ("block128_transposed", (512, 256), (4, 4), 1, 2, False),
        ("swiglu", (256, 512), (4, 256), 0, 1, True),
    ],
)
def test_cudacherry_meta_quantizers_pack_with_explicit_layout(
    producer, data_shape, scale_shape, layout, block_dim, block_first
):
    cuda_initialized = torch.cuda.is_initialized()
    cudacherry, pack_operand, qtensor_class, wrapper_type, _ = _cudacherry_api()
    assert qtensor_class() is wrapper_type

    meta_input = torch.empty((256, 512), dtype=torch.bfloat16, device="meta")
    if producer == "vec128":
        value = cudacherry.quantize_vec128(meta_input)
    elif producer == "vec128_transposed":
        value = cudacherry.scaling_aware_fp8_transpose(
            cudacherry.quantize_vec128(meta_input, pack=False)
        )
    elif producer == "block128":
        value = cudacherry.quantize_blk128x128(meta_input)
    elif producer == "block128_transposed":
        value = cudacherry.quantize_blk128x128(meta_input, transpose_output=True)
    else:
        value = cudacherry.swiglu_quantize(meta_input, meta_input)

    assert type(value) is wrapper_type
    assert tuple(value.shape) == data_shape
    assert tuple(value._data.shape) == data_shape
    assert tuple(value._scale.shape) == scale_shape
    assert value._data.device.type == "meta"
    assert value._scale.device.type == "meta"
    assert value._data.dtype is torch.float8_e4m3fn
    assert value._scale.dtype is torch.float32
    assert value._orig_dtype is torch.bfloat16
    assert int(value._input_layout_type) == layout
    assert value._block_scaling_dim == block_dim
    assert value._scale_block_first is block_first
    assert tuple(value.orig_shape) == data_shape

    # Every producer must supply its scale layout explicitly.
    repacked = pack_operand(
        value._data,
        value._scale,
        value._orig_dtype,
        value._input_layout_type,
        value._block_scaling_dim,
        scale_block_first=block_first,
    )
    assert type(repacked) is wrapper_type
    assert repacked._data is value._data
    assert repacked._scale is value._scale
    assert repacked._scale_block_first is block_first

    _assert_metadata_round_trip(value)
    assert torch.cuda.is_initialized() is cuda_initialized


@pytest.mark.parametrize(
    ("block_dim", "scale_shape", "explicit_block_first"),
    [(1, (256, 4), False), (2, (4, 2), True)],
)
def test_scale_order_is_independent_of_block_dimension(
    block_dim, scale_shape, explicit_block_first
):
    cuda_initialized = torch.cuda.is_initialized()
    wrapper_type = Float8BlockwiseQTensor
    layout_type = InputLayoutType
    data = torch.empty((256, 512), dtype=torch.float8_e4m3fn, device="meta")
    scale = torch.empty(scale_shape, dtype=torch.float32, device="meta")
    value = wrapper_type(
        data,
        scale,
        torch.bfloat16,
        layout_type.ROWWISE,
        block_dim,
        scale_block_first=explicit_block_first,
    )

    assert value._data is data
    assert value._scale is scale
    assert tuple(value._data.shape) == (256, 512)
    assert tuple(value._scale.shape) == scale_shape
    assert value._input_layout_type is layout_type.ROWWISE
    assert value._block_scaling_dim == block_dim
    assert value._scale_block_first is explicit_block_first
    _assert_metadata_round_trip(value)
    assert torch.cuda.is_initialized() is cuda_initialized


@pytest.mark.parametrize("input_shape", [(133, 130), (2, 133, 130)])
def test_dense_fp8_forward_supplies_logical_shape_to_swiglu(input_shape, monkeypatch):
    import sys
    from types import SimpleNamespace

    from torchtitan.models.common.ffn import FeedForward
    from torchtitan.ops.float8.cuda_gemm import FP8Linear

    with torch.device("meta"):
        config = FeedForward.Config(
            dim=130,
            hidden_dim=259,
            w1=FP8Linear.Config(in_features=130, out_features=259),
            w2=FP8Linear.Config(in_features=259, out_features=130),
            w3=FP8Linear.Config(in_features=130, out_features=259),
        )
        module = FeedForward(config)
        x = torch.empty(input_shape, dtype=torch.bfloat16)

    logical_shape = (*input_shape[:-1], 259)
    padded_shape = (*input_shape[:-1], 384)
    observed = []

    def projection(_x, *, do_unpad_out):
        assert do_unpad_out is False
        return torch.empty(padded_shape, dtype=torch.bfloat16, device="meta")

    def quantize(gate, up, *, orig_shape, **kwargs):
        # A post-result assignment cannot preserve the autograd context's shape.
        assert tuple(gate.shape) == tuple(up.shape) == padded_shape
        assert orig_shape == logical_shape
        observed.append(orig_shape)
        output = torch.empty(padded_shape, dtype=torch.bfloat16, device="meta")
        output.orig_shape = orig_shape
        return output

    monkeypatch.setattr(module.w1, "forward", projection)
    monkeypatch.setattr(module.w3, "forward", projection)
    monkeypatch.setattr(module.w2, "forward", lambda value: value)
    monkeypatch.setitem(
        sys.modules,
        "torchtitan.ops.float8._cudacherry",
        SimpleNamespace(swiglu_quantize=quantize),
    )

    output = module(x)
    assert observed == [logical_shape]
    assert output.orig_shape == logical_shape


@pytest.mark.parametrize(
    ("input_shape", "shared_quantizer", "swiglu_limit"),
    [
        ((133, 130), False, 0.0),
        ((2, 133, 130), True, 7.0),
    ],
    ids=["2d-unshared-unclipped", "3d-shared-clipped-counts"],
)
def test_dense_fp8_swiglu_meta_forward_backward_preserves_shape_metadata(
    input_shape, shared_quantizer, swiglu_limit
):
    cuda_initialized = torch.cuda.is_initialized()
    _cudacherry_api()

    from torchtitan.models.common.ffn import FeedForward
    from torchtitan.ops.float8.cuda_gemm import FP8Linear

    with torch.device("meta"):
        config = FeedForward.Config(
            dim=130,
            hidden_dim=259,
            w1=FP8Linear.Config(in_features=130, out_features=259),
            w2=FP8Linear.Config(in_features=259, out_features=130),
            w3=FP8Linear.Config(in_features=130, out_features=259),
            swiglu_limit=swiglu_limit,
        )
        config.use_shared_quantizer = shared_quantizer
        module = FeedForward(config).to(dtype=torch.bfloat16)
        clip_counts = None
        if swiglu_limit > 0.0:
            clip_counts = torch.empty(3, dtype=torch.int64, device="meta")
            module.swiglu_clip_counts = clip_counts

    x = torch.empty(
        input_shape, dtype=torch.bfloat16, device="meta", requires_grad=True
    )
    weight_shapes = [
        tuple(linear.weight.shape) for linear in (module.w1, module.w2, module.w3)
    ]
    observed = []
    backward_metadata = []

    def observe_w2_input(_module, inputs):
        (quantized,) = inputs
        assert tuple(quantized._data.shape)[-1] == 384
        assert tuple(quantized.orig_shape) == (*input_shape[:-1], 259)
        assert quantized._scale.dtype is torch.float32
        assert quantized._scale_block_first is True
        _assert_metadata_round_trip(quantized)
        observed.append(True)

    def observe_projection_output(_module, _inputs, projected):
        def observe_gradient(gradient):
            # Inspect before FP8Gemm.backward consumes and clears its storage.
            assert isinstance(gradient, Float8BlockwiseQTensor)
            assert tuple(gradient.orig_shape) == (*input_shape[:-1], 259)
            assert tuple(gradient.shape) == tuple(projected.shape)
            assert gradient._scale_block_first is True
            _assert_metadata_round_trip(gradient)
            backward_metadata.append(True)

        projected.register_hook(observe_gradient)

    hooks = [
        module.w2.register_forward_pre_hook(observe_w2_input),
        module.w1.register_forward_hook(observe_projection_output),
        module.w3.register_forward_hook(observe_projection_output),
    ]
    try:
        output = module(x)
    finally:
        for hook in hooks:
            hook.remove()

    assert output.shape == x.shape
    assert observed == [True]
    if clip_counts is not None:
        assert module.swiglu_clip_counts is clip_counts
        assert module.swiglu_clip_counts.dtype is torch.int64

    output.sum().backward()
    assert backward_metadata == [True, True]

    assert x.grad.shape == x.shape
    for linear, expected_shape in zip(
        (module.w1, module.w2, module.w3), weight_shapes, strict=True
    ):
        assert tuple(linear.weight.grad.shape) == expected_shape
    if clip_counts is not None:
        assert module.swiglu_clip_counts is clip_counts
        assert module.swiglu_clip_counts.dtype is torch.int64
    assert torch.cuda.is_initialized() is cuda_initialized
