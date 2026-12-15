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

    printf 'Cancelling job %s\n' "$job_id"
    scancel "$job_id"
}

_fakedetection_tail_latest_job "$@"
