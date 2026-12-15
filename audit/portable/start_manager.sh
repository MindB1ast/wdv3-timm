#!/bin/sh
set -eu
cd -P "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
if [ "${1:-}" = "--retry-vocab" ]; then
    exec ./python/bin/python3.12 -B -m manager --install "$@"
fi
if [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
    set -- --no-browser "$@"
fi
exec ./python/bin/python3.12 -B -m manager --launch --no-vocab "$@"
