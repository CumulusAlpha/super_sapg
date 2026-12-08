#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

checkpoint_dir="${1:-runs/super_sapg/mlp_2026-12-08_10-16-13}"
if (( $# > 0 )); then
    shift
fi

if [[ ! -d "$checkpoint_dir" ]]; then
    printf 'Checkpoint directory does not exist: %s\n' "$checkpoint_dir" >&2
    exit 1
fi

mapfile -d '' checkpoints < <(
    find "$checkpoint_dir" -maxdepth 1 -type f \
        -name 'model_[0-9]*.pt' -print0 | sort -zV
)

if (( ${#checkpoints[@]} == 0 )); then
    printf 'No model checkpoints found in: %s\n' "$checkpoint_dir" >&2
    exit 1
fi

eval_log="$(mktemp)"
trap 'rm -f "$eval_log"' EXIT

for checkpoint in "${checkpoints[@]}"; do
    printf '\nEvaluating %s\n' "$checkpoint" >&2
    if uv run python -m super_sapg.scripts.eval "checkpoint=$checkpoint" "$@" >"$eval_log" 2>&1; then
        # The player prints its final statistics starting with the last reward line.
        awk '/^reward: / { result = ""; found = 1 } found { result = result $0 "\n" } END { printf "%s", result }' "$eval_log" >&2
    else
        status=$?
        printf 'Evaluation failed; full output follows:\n' >&2
        cat "$eval_log" >&2
        exit "$status"
    fi
    printf '1\n'
done | uv run python -m tqdm --total "${#checkpoints[@]}" --unit checkpoint --update --null
