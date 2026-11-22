#!/usr/bin/env bash
set -Eeuo pipefail
repo="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
engine="$repo/thesis/grace_hopper_sweep_22-11-26/sweep_22-11-26.py"
export THESIS_SWEEP_ROOT="$repo"
for arg in "$@"; do
    if [[ "$arg" == --plan || "$arg" == --help || "$arg" == -h ]]; then
        exec python3 -u "$engine" "$@"
    fi
done
if [[ "${CONDA_DEFAULT_ENV:-}" != fa3 ]]; then
    if [[ ! -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
        echo 'Activate the existing fa3 environment first.' >&2
        exit 2
    fi
    set +u
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate fa3
    set -u
fi
for arg in "$@"; do
    if [[ "$arg" == --plots-only ]]; then
        exec python -u "$engine" "$@"
    fi
done
exec numactl --cpunodebind=0 --membind=0 python -u "$engine" "$@"
