#!/usr/bin/env bash
# Run from the task checkout on the SR008 eight-H100 training image.
set -eo pipefail
cd "$(dirname "$0")/../.."
source /etc/profile.d/wm.sh
set -u

export PATH="/opt/torchtitan-venv/bin:/usr/local/cuda/bin:$PATH"
export PYTHONPATH="$PWD/gift:$PWD/gift/contrib/streaming"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=2
run="$PWD/.tmp/lm-head-ce-monitoring"
fixtures="$PWD/runs/head-frontier-nov/shape-matrix-1125/inputs"
mkdir -p "$run"/{ext,inductor,triton,cache/nv,tmp,output}
export TORCH_EXTENSIONS_DIR="$run/ext" TORCHINDUCTOR_CACHE_DIR="$run/inductor"
export TRITON_CACHE_DIR="$run/triton" XDG_CACHE_HOME="$run/cache" CUDA_CACHE_PATH="$run/cache/nv" TMPDIR="$run/tmp"
unset GIFT_FUSED_HIDDEN_Z_LOSS GIFT_CUDA_CE GIFT_LM_HEAD_DW_BACKEND

revision=$(git rev-parse HEAD)
campaign="$run/campaign-$revision"
mkdir -p "$campaign"
trap 'echo "$?" > "$campaign/exit-status"' EXIT
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader | awk '/H100/{n++} END{print n+0}') == 8 ]]
git diff --quiet HEAD -- gift runs/lm-head-ce-speedup/modelling_head.py

for model in 100b 700b; do
    for cell in plain-r1 native-r1 observed-r1 idle-r1 idle-r2 observed-r2 native-r2 plain-r2; do
        name="$model-$cell"
        arm=${cell%-r*}
        [[ -s "$campaign/$name/summary.json" ]] && continue
        attempt=$(mktemp -d "$campaign/$name.XXXXXX")
        [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
        echo "$(date -Is) $name"
        python -Bu -m torch.distributed.run --standalone --nproc-per-node=8 \
            runs/lm-head-ce-speedup/modelling_head.py --model "$model" --arm "$arm" \
            --seq 4096 --cap 30 --warmup 5 --samples 10 --fixtures "$fixtures" --out "$attempt" \
            > "$campaign/$name.log" 2>&1 || { tail -60 "$campaign/$name.log"; exit 1; }
        mv "$attempt" "$campaign/$name"
    done
done
