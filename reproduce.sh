#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--check" ) ]]; then
    echo "Usage: bash reproduce.sh [--check]" >&2
    exit 2
fi
py=.venv/bin/python
if command -v uv >/dev/null 2>&1; then
    if [[ ! -x "$py" ]]; then uv venv --python 3.11 .venv; fi
    uv pip install --python "$py" -r requirements.txt
else
    if [[ ! -x "$py" ]]; then python3.11 -m venv .venv; fi
    "$py" -m pip install -r requirements.txt
fi
if [[ $# -eq 1 ]]; then
    "$py" src/verify_saved.py
    "$py" src/phase_audit.py --check
    "$py" src/operator_audit.py --check
    exit 0
fi
mkdir -p figures followup
"$py" src/download.py
for step in e0 e1 e2 e3 supplement; do
    echo "Running $step"
    "$py" "src/$step.py" --smoke
    "$py" "src/$step.py"
done
"$py" src/pilot.py
"$py" src/checks.py
"$py" src/phase_audit.py
"$py" src/verify_saved.py
"$py" src/plots.py
"$py" src/followup_plots.py results
"$py" src/compare.py
"$py" src/plot_phase_audit.py
"$py" src/operator_audit.py
"$py" src/path_table.py
"$py" src/audit_plots.py --out figures/audit
echo 'Finished. See results/, figures/ and followup/.'
