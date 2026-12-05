#!/bin/bash
# Source from any working directory: source /path/to/apgi-validation/activate.sh
_apgi_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$_apgi_root/.venv/bin/activate" ]]; then
    source "$_apgi_root/.venv/bin/activate"
elif [[ -f "$_apgi_root/venv-py312/bin/activate" ]]; then
    source "$_apgi_root/venv-py312/bin/activate"
else
    echo "APGI environment missing; run setup_environment.py first." >&2
    return 1 2>/dev/null || exit 1
fi
unset _apgi_root
