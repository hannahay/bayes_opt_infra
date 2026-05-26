#!/usr/bin/env bash
# Start a Prefect worker for bayes-opt-local pool (keep running for scheduled runs).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate RCS_SC_env

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

export PREFECT_API_URL="${PREFECT_API_URL:-http://127.0.0.1:4200/api}"

echo "Starting Prefect worker (pool: bayes-opt-local, cwd: $PROJECT_ROOT)"
exec prefect worker start --pool bayes-opt-local
