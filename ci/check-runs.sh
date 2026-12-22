#!/usr/bin/env bash
# Print the status of the latest CI runs for a branch, using the public GitHub
# API. No credentials needed for a public repository, and nothing is written.
#
#   ci/check-runs.sh [branch]      (default: rust-rewrite)
set -uo pipefail

REPO="${REPO:-Adelkazzaz/Linucast}"
BRANCH="${1:-rust-rewrite}"
API="https://api.github.com/repos/$REPO"

runs=$(curl -fsSL "$API/actions/runs?branch=$BRANCH&per_page=5" 2>/dev/null) || {
    echo "could not reach the GitHub API"; exit 1; }

count=$(printf '%s' "$runs" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("total_count",0))')
if [ "$count" = "0" ]; then
    echo "no workflow runs for $BRANCH yet"
    exit 0
fi

printf '%s' "$runs" | python3 - "$BRANCH" <<'PY'
import json, sys
branch = sys.argv[1]
data = json.load(sys.stdin)
for run in data.get("workflow_runs", [])[:3]:
    print(f"run {run['id']}  {run['name']}  {run['head_sha'][:8]}  status={run['status']} conclusion={run['conclusion']}")
    print(f"  {run['html_url']}")
    jobs = f"https://api.github.com/repos/{run['repository']['full_name']}/actions/runs/{run['id']}/jobs"
    import urllib.request
    try:
        with urllib.request.urlopen(jobs, timeout=20) as r:
            jd = json.load(r)
        for job in jd.get("jobs", []):
            print(f"  job {job['name']}: status={job['status']} conclusion={job['conclusion']}")
            for step in job.get("steps", []):
                if step.get("conclusion") not in (None, "success", "skipped"):
                    print(f"    step failed: {step['name']} ({step.get('conclusion')})")
    except Exception as e:
        print(f"  (job details unavailable: {e})")
PY
