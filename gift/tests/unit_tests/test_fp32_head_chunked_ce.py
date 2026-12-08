"""Exercise the FP32 projection through the production chunked loss entry point."""

import copy

import pytest
import torch

from tests.utils import make_loss_metadata
from torchtitan.components.batch import shift_mtp_labels
from torchtitan.components.loss import ChunkedCELoss, MTPLoss
from torchtitan.models.common.embeddings.token_debeddings import Unembedding


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires the SM90 CUDA CE extension",
)
@pytest.mark.parametrize("cap", [0.0, 30.0])
@pytest.mark.parametrize("depth", [0, 2])
def test_fp32_head_chunked_ce(cap, depth):
    generator = torch.Generator(device="cuda").manual_seed(483)
    head = (
        Unembedding.Config(
            in_features=64, out_features=257, output_in_fp32=True, logit_softcap=cap
        )
        .build()
        .to("cuda", torch.bfloat16)
    )
    hidden = torch.randn(
        (depth + 1, 2, 11, 64) if depth else (2, 11, 64),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    labels = torch.randint(257, (2, 11), generator=generator, device="cuda")
    labels[0, 3:7] = -100
    metadata = make_loss_metadata(
        labels,
        mtp_targets=tuple(shift_mtp_labels(labels, h) for h in range(1, depth + 1)),
    )

    def run(optimized):
        projection = copy.deepcopy(head)
        inputs = hidden.detach().requires_grad_()
        config = (
            MTPLoss.Config(
                num_chunks=3, loss_weights=[0.35, 0.1], use_cuda_ce=optimized
            )
            if depth
            else ChunkedCELoss.Config(num_chunks=3, use_cuda_ce=optimized)
        )
        criterion = config.build()
        criterion.set_lm_head(projection)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = criterion(inputs, labels, batch_metadata=metadata)
        loss.backward()
        assert criterion._cuda_ce_logged is optimized
        assert not criterion._cuda_ce_fallback_logged
        return loss.detach(), inputs.grad, projection.weight.grad

    reference, fused = run(False), run(True)
    torch.testing.assert_close(fused[0], reference[0], rtol=2e-6, atol=2e-6)
    for result, expected in zip(fused[1:], reference[1:], strict=True):
        torch.testing.assert_close(result, expected, rtol=8e-3, atol=2e-5)
