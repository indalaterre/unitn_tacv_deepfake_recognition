#!/usr/bin/env bash
# Usage: jobs/cancel_latest_job.sh [JOB_ID]
# Defaults to $JOB_ID, then to the newest Slurm output in the current directory.

_fakedetection_cancel_latest_job() {
    if (( $# > 1 )); then
        printf 'Usage: %s [JOB_ID]\n' "${BASH_SOURCE[0]}" >&2
        return 2
    fi

    local job_id=${1:-${JOB_ID:-}} log_file= candidate
    local -a candidates

    if [[ -z $job_id ]]; then
        shopt -s nullglob
        candidates=(slurm-*.out)
        shopt -u nullglob
        for candidate in "${candidates[@]}"; do
            [[ -f $candidate && $candidate =~ ^slurm-.+-([0-9]+)\.out$ ]] || continue
            if [[ -z $log_file || $candidate -nt $log_file ]]; then
                log_file=$candidate
            fi
        done
        if [[ -n $log_file ]]; then
            job_id=${log_file##*-}
            job_id=${job_id%.out}
        fi
    fi

    if [[ -z $job_id ]]; then
        printf 'No job ID found. Pass a job ID or set JOB_ID.\n' >&2
        return 1
    fi

    if [[ -n $job_id && ! $job_id =~ ^[0-9]+$ ]]; then
        printf 'Invalid job ID: %s\n' "$job_id" >&2
        return 2
    fi

    printf 'Cancelling job %s\n' "$job_id"
    scancel "$job_id"
}

_fakedetection_cancel_latest_job "$@"
