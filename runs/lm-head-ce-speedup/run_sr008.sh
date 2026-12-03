#!/usr/bin/env bash
set -eo pipefail

here=$(cd "$(dirname "$0")" && pwd)
gift=$1
out=$2
python=/opt/torchtitan-venv/bin/python
primary=(100b-c2 100b-c8 700b-c8)
edge=(100b-tail 700b-tail odd)
source /etc/profile.d/wm.sh
set -u
export PATH="/opt/torchtitan-venv/bin:$PATH"
export TORCH_EXTENSIONS_DIR="$here/cuda-cache" MAX_JOBS=4

if [[ $(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l) != 8 ||
      -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
    echo "Expected eight idle H100s" >&2
    exit 1
fi

mkdir -p "$out"
{
    git -C "$gift" rev-parse HEAD
    git -C "$gift" branch --show-current
    cd "$gift"
    sha256sum torchtitan/components/loss.py \
        torchtitan/config/schema/components/loss.py \
        torchtitan/ops/{cuda_ce.py,_cuda_ce.cu,_cuda_ce_ordered.cuh} \
        torchtitan/models/common/{nn_modules.py,embeddings/token_debeddings.py} \
        torchtitan/protocols/module.py \
        torchtitan/distributed/gfsdp/{_param_group.py,_direct_head_dw.py,_direct_head_dw_writer.py}
} > "$out/source.txt"

snapshot_gpu() {
    date -Is
    nvidia-smi --query-gpu=index,name,temperature.gpu,clocks.sm,memory.used,utilization.gpu --format=csv,noheader
}

run_case() {
    local name=$1
    shift
    "$python" -Bu "$here/campaign.py" --source "$gift" --out "$out/$name" "$@"
}

snapshot_gpu >> "$out/gpus.log"
status=0
pids=()
cases=("${primary[@]}" "${edge[@]}")
for i in "${!cases[@]}"; do
    case_name=${cases[i]}
    repeats=2
    if ((i >= ${#primary[@]})); then
        repeats=1
    fi
    CUDA_VISIBLE_DEVICES=$i run_case "ce-$case_name" --scopes ce --cases "$case_name" \
        --warmup 8 --samples 12 --repeats "$repeats" > "$out/ce-$case_name.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then status=1; fi
done

unset CUDA_VISIBLE_DEVICES
for case_name in "${primary[@]}"; do
    for cap in 0 30; do
        name="head-$case_name-cap-$cap"
        if ! run_case "$name" --scopes head --cases "$case_name" --caps "$cap" \
            --warmup 5 --samples 12 --repeats 2 > "$out/$name.log" 2>&1; then
            status=1
        fi
        snapshot_gpu >> "$out/gpus.log"
    done
done

for case_name in "${edge[@]:0:2}"; do
    name="head-$case_name"
    if ! run_case "$name" --scopes head --cases "$case_name" --arms cuda \
        --warmup 2 --samples 4 --repeats 1 > "$out/$name.log" 2>&1; then
        status=1
    fi
done
snapshot_gpu >> "$out/gpus.log"
exit "$status"
