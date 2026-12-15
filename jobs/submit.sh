#!/usr/bin/env bash
# Source this script to keep JOB_ID in the current shell.
# Usage: source jobs/submit.sh JOB_FILE [SBATCH_OPTIONS...]

_fakedetection_submit_job() {
    if (( $# < 1 )); then
        printf 'Usage: source jobs/submit.sh JOB_FILE [SBATCH_OPTIONS...]\n' >&2
        return 2
    fi

    local job_file=$1 submission job_id
    shift

    if [[ ! -f "$job_file" ]]; then
        printf 'Job file not found: %s\n' "$job_file" >&2
        return 2
    fi

    unset JOB_ID
    if ! submission=$(sbatch --parsable "$@" "$job_file"); then
        printf 'Slurm submission failed.\n' >&2
        return 1
    fi

    # Federated clusters may return JOB_ID;CLUSTER_NAME.
    job_id=${submission%%;*}
    if [[ ! $job_id =~ ^[0-9]+$ ]]; then
        printf 'Unexpected sbatch response: %s\n' "$submission" >&2
        return 1
    fi

    export JOB_ID="$job_id"
    printf 'Submitted job %s (JOB_ID)\n' "$JOB_ID"
}

if _fakedetection_submit_job "$@"; then
    unset -f _fakedetection_submit_job
else
    unset -f _fakedetection_submit_job
    return 1 2>/dev/null || exit 1
fi
