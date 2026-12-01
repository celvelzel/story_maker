#!/usr/bin/env bash
# The production launcher lives at the project root, because that is where
# the virtual environment, the requirements and app.py live.  This entry
# point only forwards to it, keeping the arguments and the exit code.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "$PROJECT_ROOT/start_project_prod.sh" "$@"
