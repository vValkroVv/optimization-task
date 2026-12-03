# Top-k monitoring replay, 3 December 2026

[Integration review](../../../docs/group-reviews/lm-head-ce-integration-review.md#h100-monitoring-replay) owns the timings and delivery decisions. [summary.json](summary.json) contains the repeat medians, memory maxima, allocator retries, grouped-wrapper results and tie probe. [softcap-hook.json](softcap-hook.json) contains the loss and both gradients for the double-softcap reproduction. [Source digests](head-results-v2/source.txt) identify the actual replay overlay. The shared [benchmark.py](../benchmark.py) used SHA-256 `08eed7202894e82920a6eda363f6be51304151237610570254de1cfbe475391b`.

The SR008 H100 image used PyTorch `2.15.0.dev20260822+cu130`, commit `8b353065ce260336c5fdfa74d754e8bd9b91b062`. It imported GIFT from the existing personal checkout adjacent to this repository. The replay used the test fixture from the base harness, seed 2048, with synthetic BF16 hidden states, weights and packed targets. The full head used four H100s; ready-logits measurements used one each. See the integration review for the shape, active routes and GIFT memory definition.

The published scripts are the completed probes. `head_capture_main.py` supports all measured head routes. `--main-only` selects main rows when using `observer_before_ce`. `softcap_hook.py` and `topk_ties.py` are one-GPU correctness probes. Full per-sample receipts, execution logs and runner scripts remain in the corresponding experiment directory on `sr008-gpu1`. Run `summarize.py` there to rebuild the compact summary. It checks active routes, collectives and equality of top-20 ID digests, hit counts, loss and gradient samples within the intended comparison groups.

On the existing H100 image, the controls can be called from the task root as follows. Use a fresh results directory and the source matching the recorded digests.

```bash
source /etc/profile.d/wm.sh
base="$PWD/runs/lm-head-ce-speedup"
probe="$base/monitor-topk-20261203"
gift_source=/workspace-SR008.nfs2/vkropotin/gift
export PYTHONPATH="$base:$gift_source"
python=/opt/torchtitan-venv/bin/python

CUDA_VISIBLE_DEVICES=0 "$python" -Bu "$probe/ce_capture.py" \
  --arm cuda-main-native --cap 30 --warmup 10 --samples 16 \
  --out "$probe/replay/ready-main-cap30"

"$python" -Bu -m torch.distributed.run --standalone --nproc-per-node=4 \
  "$probe/head_capture_main.py" --route observer_before_ce --main-only --cap 30 \
  --out "$probe/replay/head-main-cap30"
```

The measured comparison used both caps and repeated `ce_capture.py` with `compiled-native`, `cuda-none` and `cuda-native`. Head controls used `hook_idle`, `hook_active`, and `observer_before_ce` over all folded rows. The no-hook cap-30 control used `no_hook`. The grouped hook probe used `--route grouped` on all four ranks. The separate `torch.topk` implementation is diagnostic evidence for the approved future CUDA specialization.
