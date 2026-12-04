#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == worker ]]; then
    shift
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
    export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
    export LOKY_MAX_CPU_COUNT="$OMP_NUM_THREADS" MPLBACKEND=Agg
    if [[ $1 == analyze ]]; then
        set -- "$@" --index "$SLURM_ARRAY_TASK_ID"
    fi
    exec "$GRID_PYTHON" -u grid.py "$@"
fi
cd "$(dirname "$0")"
script="$PWD/submit-grid.sh"
export GRID_PYTHON
GRID_PYTHON=$(python -c 'import sys; print(sys.executable)')
if [[ ${1:-} == --train ]]; then
    mkdir -p results/logs
    options=(--gres="${GPU_GRES:-gpu:1}" --cpus-per-task=4 --mem="${TRAIN_MEM:-32G}")
    if [[ -n ${GPU_PARTITION:-} ]]; then options+=(--partition="$GPU_PARTITION"); fi
    exec sbatch "${options[@]}" --chdir="$PWD" --time="${TRAIN_TIME:-12:00:00}" \
        --job-name=bert-train --output="$PWD/results/logs/train-%j.log" "$script" worker train
fi
runs=${N_RUNS:-3}
parallel=${MAX_PARALLEL:-2}
[[ $runs =~ ^[1-9][0-9]*$ && $parallel =~ ^[1-9][0-9]*$ ]] || exit 2
root=${1:?Usage: bash submit-grid.sh OUTPUT_DIRECTORY [--extend or --resume]}
mode=${2:-new}
if [[ $mode == new ]]; then
    mkdir -p "$(dirname "$root")"
    mkdir "$root"
elif [[ $mode != --extend && $mode != --resume ]]; then
    echo "Expected --extend or --resume" >&2
    exit 2
fi
root=$(cd "$root" && pwd)
mkdir -p "$root/logs"
if [[ $mode == --resume ]]; then
    batch_info=$(python -c 'import json,sys
batches=json.load(open(sys.argv[1]))["batches"]
name=list(batches)[-1]
print(name,batches[name]["first"],batches[name]["runs"])' "$root/config.json")
else
    options=(--runs "$runs")
    if [[ $mode == --extend ]]; then options+=(--extend); fi
    if [[ -n ${FIRST_SEED:-} ]]; then options+=(--first "$FIRST_SEED"); fi
    if [[ -n ${LID_NEIGHBORS:-} ]]; then options+=(--neighbors "$LID_NEIGHBORS"); fi
    if [[ -n ${PH_DIMS:-} ]]; then
        read -ra dims <<< "$PH_DIMS"
        options+=(--dims "${dims[@]}")
    fi
    batch_info=$(python grid.py plan "$root" "${options[@]}")
fi
read -r batch first added <<< "$batch_info"
echo "Batch $batch covers $added seeds starting at $first"
common=(--parsable --chdir="$PWD" --cpus-per-task=4 --output="$root/logs/%x-%A_%a.log")
gpu=(--gres="${GPU_GRES:-gpu:1}")
cpu=(--mem="${PH_MEM:-32G}")
[[ -z ${GPU_PARTITION:-} ]] || gpu+=(--partition="$GPU_PARTITION")
[[ -z ${CPU_PARTITION:-} ]] || cpu+=(--partition="$CPU_PARTITION")
dependency=()
if [[ ! -f "$root/$batch/config.json" ]]; then
    extract=$(sbatch "${common[@]}" "${gpu[@]}" --job-name=extract --mem=16G --time="${EXTRACT_TIME:-04:00:00}" "$script" worker prepare "$root" --batch "$batch" --runs "$added" --first "$first")
    echo "Extraction $extract"
    dependency=(--dependency="afterok:${extract%%;*}")
fi
missing=()
for ((i=0; i<added; i++)); do
    if [[ ! -f "$root/seed-$((first+i))/lid.csv" ]]; then missing+=("$i"); fi
done
if (( ${#missing[@]} )); then
    indices=$(IFS=,; echo "${missing[*]}")
    if (( ${#missing[@]} == added )); then indices="0-$((added-1))"; fi
    analysis=$(sbatch "${common[@]}" "${cpu[@]}" ${dependency[@]+"${dependency[@]}"} --array="$indices%$parallel" --time="${PH_TIME:-1-00:00:00}" --job-name=geometry "$script" worker analyze "$root" --batch "$batch")
    echo "Analysis $analysis"
    dependency=(--dependency="afterok:${analysis%%;*}")
fi
sbatch "${common[@]}" ${CPU_PARTITION:+--partition="$CPU_PARTITION"} ${dependency[@]+"${dependency[@]}"} --mem=4G --time=00:30:00 --job-name=summary "$script" worker summarize "$root"
