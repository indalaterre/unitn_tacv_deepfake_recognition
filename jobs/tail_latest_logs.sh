#!/usr/bin/env bash
# Usage: jobs/tail_latest_logs.sh [JOB_ID]
# Defaults to $JOB_ID, then to the newest Slurm output in the current directory.

_fakedetection_tail_latest_job() {
    if (( $# > 1 )); then
        printf 'Usage: %s [JOB_ID]\n' "${BASH_SOURCE[0]}" >&2
        return 2
    fi

    local job_id=${1:-${JOB_ID:-}} log_file= candidate
    local -a candidates

    if [[ -n $job_id && ! $job_id =~ ^[0-9]+$ ]]; then
        printf 'Invalid job ID: %s\n' "$job_id" >&2
        return 2
    fi

    shopt -s nullglob
    if [[ -n $job_id ]]; then
        candidates=(slurm-*-"$job_id".out)
    else
        candidates=(slurm-*.out)
    fi
    shopt -u nullglob

    for candidate in "${candidates[@]}"; do
        [[ -f $candidate ]] || continue
        if [[ -z $log_file || $candidate -nt $log_file ]]; then
            log_file=$candidate
        fi
    done

    if [[ -z $log_file ]]; then
        printf 'No matching Slurm output found in %s\n' "$PWD" >&2
        return 1
    fi

    printf 'Following %s\n' "$log_file"
    tail -n 50 -f -- "$log_file"
}

_fakedetection_tail_latest_job "$@"
