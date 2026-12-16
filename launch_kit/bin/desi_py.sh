#!/bin/bash
# Run Python under the pinned DESI stack (DESI_ENV_SCRIPT DESI_ENV_VERSION in pins.env) — the stack
# Nevis production used — in a subshell, so the caller's environment is untouched.
#   bin/desi_py.sh kit/desi_reader.py ...
# No user site, no bytecode written anywhere (the reference mirror and the frozen checkout stay
# untouched), tool caches redirected into the workspace.
set -euo pipefail
KIT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd -P)"
# shellcheck source=/dev/null
source "$KIT/pins.env"
[ -z "${DESICONDA:-}${DESIMODULES:-}${VIRTUAL_ENV:-}" ] || { echo "desi_py: a DESI stack or venv is already loaded; use a clean shell" >&2; exit 2; }
export KIT_ROOT="$KIT" W="$WRITE_ROOT_HOME"
exec bash -c 'set +u; source "$0" "$1" >/dev/null 2>&1 || { echo "desi_py: cannot load $0 $1" >&2; exit 97; }; shift
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$W/cache/xdg-cache" XDG_CONFIG_HOME="$W/cache/xdg-config" MPLCONFIGDIR="$W/cache/mpl"
  exec python -B "$@"' "$DESI_ENV_SCRIPT" "$DESI_ENV_VERSION" "$@"
