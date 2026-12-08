#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

checkpoint_dir="${1:-runs/super_sapg/mlp_2026-12-08_10-16-13}"
if (( $# > 0 )); then
    shift
fi
jobs="${EVAL_JOBS:-3}"
if [[ ! "$jobs" =~ ^[1-9][0-9]*$ ]]; then
    printf 'EVAL_JOBS must be a positive integer.\n' >&2
    exit 1
fi

if [[ ! -d "$checkpoint_dir" ]]; then
    printf 'Checkpoint directory does not exist: %s\n' "$checkpoint_dir" >&2
    exit 1
fi

mapfile -d '' checkpoints < <(
    find "$checkpoint_dir" -regextype posix-extended -maxdepth 1 -type f \
        -regex '.*/model_[0-9]+\.pt' -print0 | sort -zV
)

if (( ${#checkpoints[@]} == 0 )); then
    printf 'No model checkpoints found in: %s\n' "$checkpoint_dir" >&2
    exit 1
fi

csv_path="$checkpoint_dir/eval_results.csv"
if ! (set -o noclobber; : >"$csv_path") 2>/dev/null; then
    csv_path="$(mktemp "$checkpoint_dir/eval_results_XXXXXXXX.csv")"
fi
printf 'Evaluating %s checkpoints with up to %s workers. Results: %s\n' "${#checkpoints[@]}" "$jobs" "$csv_path" >&2

output_lock="$(mktemp)"
trap 'rm -f "$output_lock"' EXIT
export SUPER_SAPG_EVAL_CSV_PATH="$csv_path"
export SUPER_SAPG_EVAL_OUTPUT_LOCK="$output_lock"

evaluate_checkpoint() {
    # xargs appends the checkpoint after the caller's Hydra overrides.
    local checkpoint="${!#}"
    local eval_log status
    eval_log="$(mktemp)"
    trap 'rm -f "$eval_log"' RETURN

    {
        flock -x 9
        printf '\nEvaluating %s\n' "${checkpoint##*/}"
    } 9>"$SUPER_SAPG_EVAL_OUTPUT_LOCK" >&2

    if SUPER_SAPG_EVAL_CHECKPOINT="$checkpoint" uv run python -m super_sapg.scripts.eval \
        'checkpoint=${oc.env:SUPER_SAPG_EVAL_CHECKPOINT}' "${@:1:$#-1}" \
        'eval.csv_path=${oc.env:SUPER_SAPG_EVAL_CSV_PATH}' >"$eval_log" 2>&1; then
        {
            flock -x 9
            printf '\nFinished %s\n' "${checkpoint##*/}"
            # The player's last reward line starts its final statistics.
            awk '/^reward: / { result = ""; found = 1 } found { result = result $0 "\n" } END { printf "%s", result }' "$eval_log"
        } 9>"$SUPER_SAPG_EVAL_OUTPUT_LOCK" >&2
        printf '1\n'
    else
        status=$?
        {
            flock -x 9
            printf '\nEvaluation failed for %s (exit %s):\n' "${checkpoint##*/}" "$status"
            cat "$eval_log"
        } 9>"$SUPER_SAPG_EVAL_OUTPUT_LOCK" >&2
        # Stop xargs from starting new jobs while the active workers finish.
        return 255
    fi
}
export -f evaluate_checkpoint

printf '%s\0' "${checkpoints[@]}" |
    xargs -0 -n 1 -P "$jobs" bash -euo pipefail -c 'evaluate_checkpoint "$@"' _ "$@" |
    uv run python -m tqdm --total "${#checkpoints[@]}" --unit checkpoint --update --null

uv run python misc/plot.py "$csv_path"
