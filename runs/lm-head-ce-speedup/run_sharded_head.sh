#!/usr/bin/env bash
# Run inside the existing SR008 H100 image from the published task checkout.
set -eo pipefail
cd "$(dirname "$0")/../.."
source /etc/profile.d/wm.sh
set -u

repo="$PWD"
revision=$(git rev-parse HEAD)
run="$repo/.tmp/sharded-head"
result="$run/$revision"
fixtures="$repo/runs/head-frontier-nov/shape-matrix-1125/inputs"
mkdir -p "$run"/{ext,inductor,triton,cache/nv,tmp} "$result"
export PATH="/opt/torchtitan-venv/bin:/usr/local/cuda/bin:$PATH"
export PYTHONPATH="$repo/gift:$repo/gift/contrib/streaming"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=2
export TORCH_EXTENSIONS_DIR="$run/ext" TORCHINDUCTOR_CACHE_DIR="$run/inductor"
export TRITON_CACHE_DIR="$run/triton" XDG_CACHE_HOME="$run/cache"
export CUDA_CACHE_PATH="$run/cache/nv" TMPDIR="$run/tmp"
unset GIFT_FUSED_HIDDEN_Z_LOSS GIFT_CUDA_CE GIFT_LM_HEAD_DW_BACKEND

mode=${1:?expected test, pilot, or compare}
status_file="$result/$mode.exit-status"
trap 'echo "$?" > "$status_file"' EXIT
git diff --quiet HEAD -- gift runs/lm-head-ce-speedup
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]

launch() {
    local ranks=$1
    shift
    timeout --signal=TERM --kill-after=30s 30m \
        python -Bu -m torch.distributed.run --standalone --nproc-per-node="$ranks" "$@"
}

if [[ $mode == test ]]; then
    [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
    cd gift
    python -Bu -m pytest -q -p no:cacheprovider \
        tests/unit_tests/test_gfsdp_direct_head_dw.py \
        tests/unit_tests/test_gfsdp_buffer_order.py \
        tests/unit_tests/test_fsdp2_head_reduce.py \
        tests/unit_tests/test_pipeline_chunked_loss.py \
        tests/unit_tests/callbacks/test_lm_head_observation.py
    [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
    launch 4 -m pytest -q -s -x -p no:cacheprovider \
        tests/integration_tests/test_lm_head_sharding_gpu.py
    exit
fi

run_cell() {
    local ranks=$1 backend=$2 model=$3 cell=$4 warmup=$5 samples=$6
    local dest="$result/$backend-$model-$cell"
    [[ -d "$dest" ]] && return
    [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
    local attempt
    attempt=$(mktemp -d "$dest.XXXXXX")
    echo "$(date -Is) $backend $model $cell"
    launch "$ranks" runs/lm-head-ce-speedup/sharded_head.py \
        --backend "$backend" --model "$model" --route "${cell%%-*}" \
        --warmup "$warmup" --samples "$samples" --device-profile \
        --fixtures "$fixtures" --out "$attempt" > "$attempt/run.log" 2>&1 || {
        tail -65 "$attempt/run.log"
        exit 1
    }
    mv "$attempt" "$dest"
}

if [[ $mode == pilot ]]; then
    for backend in fsdp2 gfsdp2-pp; do
        for route in default ce optimized; do
            run_cell 4 "$backend" 100b "$route-pilot" 3 3
        done
    done
elif [[ $mode == compare ]]; then
    for backend in fsdp2 gfsdp2-pp; do
        for model in 100b 700b; do
            for cell in default-r1 ce-r1 optimized-r1 optimized-r2 ce-r2 default-r2; do
                run_cell 8 "$backend" "$model" "$cell" 10 10
            done
        done
    done
else
    echo "Unknown mode $mode" >&2
    exit 2
fi
