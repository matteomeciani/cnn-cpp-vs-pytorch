#!/bin/bash
# Usage: sbatch [sbatch options] scripts/slurm_job.sh <run|verify|train|check-env>
# Submitted from the repository root by the Makefile, which sets the job name,
# log files and resources per mode. Every step runs inside the same uenv image.
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00

set -euo pipefail

MODE="${1:?usage: slurm_job.sh <run|verify|train|check-env>}"

UENV_IMAGE="${UENV_IMAGE:-pytorch/v2.9.1:v2}"
VENV="${VENV:-$HOME/venvs/venv}"
NUM_RUNS="${NUM_RUNS:-30}"
NUM_WARMUP_RUNS="${NUM_WARMUP_RUNS:-10}"
BATCH_SIZE="${BATCH_SIZE:-1}"
DEVICE="${DEVICE:-cuda}"

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1

in_uenv() {
    uenv run --view=default "$UENV_IMAGE" -- bash -c "source '$VENV/bin/activate' && $1"
}

echo "Mode:  $MODE"
echo "Start: $(date)"

case "$MODE" in
    run)
        in_uenv "g++ --version | head -n1 &&
                 make build NUM_RUNS=$NUM_RUNS NUM_WARMUP_RUNS=$NUM_WARMUP_RUNS BATCH_SIZE=$BATCH_SIZE &&
                 ./build/cnn_forward &&
                 python3 src/python/benchmark.py --num-runs $NUM_RUNS --num-warmup-runs $NUM_WARMUP_RUNS --batch-size $BATCH_SIZE"
        ;;
    verify)
        in_uenv "make build && ./build/cnn_forward verify && python3 src/python/verify.py"
        ;;
    train)
        in_uenv "python3 -u src/python/train.py --device $DEVICE"
        ;;
    check-env)
        in_uenv "python3 -u src/python/check_env.py"
        ;;
    *)
        echo "Unknown mode: $MODE" >&2
        exit 1
        ;;
esac

echo "End:   $(date)"
