#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == worker ]]; then
    shift
    export MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$USER-${SLURM_JOB_ID}"
    if [[ $1 == layer ]]; then set -- "$@" "$SLURM_ARRAY_TASK_ID"; fi
    exec "$LID_PY" -u full_lid.py "$@"
fi
cd "$(dirname "$0")"
export LID_PY
LID_PY=$(python -c 'import sys;print(sys.executable)')
root="$PWD/results/imdb-full-lid"
case ${1:-new} in
    new) mkdir -p results; mkdir "$root";;
    --resume) test -d "$root";;
    *) echo 'Usage: bash submit-full-lid.sh [--resume]' >&2; exit 2;;
esac
mkdir -p "$root/logs"
job() {
    local name=$1 id
    shift
    id=$(sbatch --parsable --export=ALL --chdir="$PWD" --job-name="lid-$name" \
        --output="$root/logs/$name-%A-%a.log" "$@" "$PWD/submit-full-lid.sh" worker "$name" "$root")
    echo "$name: ${id%%;*}" >&2
    echo "${id%%;*}"
}
dep=()
if [[ ! -d "$root/pool" ]]; then
    gpu=$(job extract -p "${GPU_PARTITION:-GPU}" --gres="${GPU_GRES:-gpu:1}" -c 4 --mem=16G -t 01:00:00)
    dep=(--dependency="afterok:$gpu" --kill-on-invalid-dep=yes)
fi
cpu=(-p "${CPU_PARTITION:-CPU}" -c 1 --mem=8G)
layers=$(job layer "${cpu[@]}" ${dep[@]+"${dep[@]}"} --array="1-12%${MAX_PARALLEL:-3}" -t "${LID_TIME:-04:00:00}")
job summary "${cpu[@]}" --dependency="afterok:$layers" --kill-on-invalid-dep=yes -t 01:00:00 >/dev/null
