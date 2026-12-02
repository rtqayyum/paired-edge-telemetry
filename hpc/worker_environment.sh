# Source after loading anaconda3 and setting ROOT to this study's HPC root.
export PYTHONNOUSERSITE=1
unset PYTHONPATH
SUMO_HOME="$("$ROOT/.venv/bin/python" - "$ROOT" <<'PY'
import json,sys
from pathlib import Path
print(json.loads((Path(sys.argv[1])/'results/setup/environment.json').read_text())['sumoHome'])
PY
)"
export SUMO_HOME
export PROJ_DATA="$SUMO_HOME/data/proj"
export PROJ_LIB="$PROJ_DATA"
if [[ ! -f "$PROJ_DATA/proj.db" ]]; then
    printf 'Missing SUMO projection database: %s\n' "$PROJ_DATA/proj.db" >&2
    return 1
fi
