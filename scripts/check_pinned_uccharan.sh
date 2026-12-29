#!/usr/bin/env bash
# Check that the Hungarian (hu) phonemization path works with the pinned
# uccharan versions: Python from uv.lock and npm from js/package.json.
#
# Usage: bash scripts/check_pinned_uccharan.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY_VERSION="$(awk '/^name = "uccharan"/{f=1} f && /^version = "/{gsub(/"/,"",$3); print $3; exit}' uv.lock)"
JS_VERSION="$(node -p "require('./js/package.json').dependencies.uccharan")"

echo "Pinned uccharan: python=$PY_VERSION npm=$JS_VERSION"

# Python: run the textnorm/Hungarian tests in a temporary venv with the pinned version.
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
python3 -m venv "$TMP/venv"
"$TMP/venv/bin/pip" install -q "uccharan==$PY_VERSION" "pytest>=8.0" "numpy>=1.26"
"$TMP/venv/bin/python" -c "import uccharan; assert uccharan.__version__ == '$PY_VERSION', uccharan.__version__"
"$TMP/venv/bin/python" -m pytest -q tests/unit/cli/test_textnorm.py
echo "Python uccharan $PY_VERSION: Hungarian path OK"

# npm: install from the lockfile (exact pinned uccharan) and run the JS tests.
(
  cd js
  npm ci --no-audit --no-fund
  node -e "const v=require('./node_modules/uccharan/package.json').version; if (v!=='$JS_VERSION') { console.error('expected $JS_VERSION, got '+v); process.exit(1); }"
  npm test
)
echo "npm uccharan $JS_VERSION: Hungarian path OK"
