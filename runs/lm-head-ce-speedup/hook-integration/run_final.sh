#!/usr/bin/env bash
set -eo pipefail

probe=$(cd "$(dirname "$0")" && pwd)
python=/opt/torchtitan-venv/bin/python
source /etc/profile.d/wm.sh
set -u
out=$1
mode=$2
overlay=${3:-$probe/final-overlay}
export PATH="/opt/torchtitan-venv/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=4 OMP_NUM_THREADS=1
export TORCH_EXTENSIONS_DIR="$overlay/extension-cache"
export TORCHINDUCTOR_CACHE_DIR="$probe/inductor-cache"
export TRITON_CACHE_DIR="$probe/triton-cache"
export PYTHONPATH="$overlay:$probe/.."
unset GIFT_FUSED_HIDDEN_Z_LOSS GIFT_CUDA_CE GIFT_LM_HEAD_DW_BACKEND

if [[ $(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l) != 4 ||
      -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
    echo "Expected four idle H100s"
    exit 1
fi
mkdir "$out"
cp "$overlay/source.txt" "$out/source.txt"

snapshot() {
    date -Is >> "$out/gpus.log"
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,temperature.gpu,clocks.sm --format=csv,noheader >> "$out/gpus.log"
}
snapshot

if [[ "$mode" == verify || "$mode" == shape-parity ]]; then
    echo "$(date -Is) fused component"
    CUDA_VISIBLE_DEVICES=0 "$python" -Bu "$probe/probe_cuda_ce_topk.py" --samples 12 \
        --module "$overlay/torchtitan/ops/cuda_ce.py" > "$out/ce.log" 2>&1
    for spec in "100b-c2 2 2048" "700b-c8 3 512" "100b-c32 2 128"; do
        read -r name batch tokens <<< "$spec"
        CUDA_VISIBLE_DEVICES=0 "$python" -Bu "$probe/probe_cuda_ce_topk.py" \
            --module "$overlay/torchtitan/ops/cuda_ce.py" --batch "$batch" --tokens "$tokens" \
            > "$out/ce-$name.log" 2>&1
    done
    if [[ "$mode" == verify ]]; then
        echo "$(date -Is) hook boundaries"
        CUDA_VISIBLE_DEVICES=0 "$python" -Bu "$probe/verify_hooks.py" > "$out/hooks.log" 2>&1
        echo "$(date -Is) real monitoring callbacks"
        CUDA_VISIBLE_DEVICES=0 "$python" -Bu "$probe/verify_monitoring.py" --device cuda > "$out/monitoring.log" 2>&1
        echo "$(date -Is) grouped sharding"
        "$python" -Bu -m torch.distributed.run --standalone --nproc-per-node=4 \
            "$probe/verify_sharding.py" --out "$out/sharding" > "$out/sharding.log" 2>&1
    fi
elif [[ "$mode" == head ]]; then
    launch() {
        local name=$1 route=$2 cap=$3
        shift 3
        echo "$(date -Is) $name"
        "$python" -Bu -m torch.distributed.run --standalone --nproc-per-node=4 \
            "$probe/measure_head.py" --out "$out/$name" --route "$route" --cap "$cap" "$@" > "$out/$name.log" 2>&1
        snapshot
    }
    for cap in 0 30; do
        launch "cap$cap-a-idle" idle "$cap"
        launch "cap$cap-a-native" native "$cap"
        launch "cap$cap-a-fused" active "$cap" --expect-fused
        launch "cap$cap-b-fused" active "$cap" --expect-fused
        launch "cap$cap-b-native" native "$cap"
        launch "cap$cap-b-idle" idle "$cap"
    done
    launch 100b-c2-cap30-plain plain 30 --chunks 2
    launch 100b-c2-cap30-fused active 30 --chunks 2 --expect-fused
    launch 700b-c8-cap30-plain plain 30 --model 700b
    launch 700b-c8-cap30-fused active 30 --model 700b --expect-fused
    launch 100b-c32-cap30-plain plain 30 --chunks 32
    launch 100b-c32-cap30-fused active 30 --chunks 32 --expect-fused
    "$python" -B "$probe/summarize.py" "$out" > "$out/summary.json"
else
    exit 1
fi
snapshot
touch "$out/complete"
