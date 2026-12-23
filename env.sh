# Puts every code folder on PYTHONPATH, so the scripts keep importing each other by module name
# (e.g. cnn/run_cnn.py does `from mnist_common import ...`, which lives in mlp/).
# The job scripts source this; for interactive use, from the repository root:
#   source env.sh
#   python cnn/analyse_cnn.py ...
_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$_ROOT/core:$_ROOT/ising:$_ROOT/mlp:$_ROOT/cnn:$_ROOT/analysis${PYTHONPATH:+:$PYTHONPATH}"
unset _ROOT
