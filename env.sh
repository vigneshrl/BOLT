# BOLT environment. The launchers source this; source it yourself before running a script by hand:
#   source env.sh
# Edit the defaults below (or export the variables before sourcing) to match your machine.
export BOLT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export ISAACSIM_PYTHON="${ISAACSIM_PYTHON:-$HOME/isaacsim-5.1.0/python.sh}"   # Isaac Sim 5.1
export ISAACLAB_PY="${ISAACLAB_PY:-$HOME/envs/isaaclab_venv/bin/python}"     # Isaac Lab venv (terrain tiles only)
export BOLT_PY="${BOLT_PY:-$(command -v python)}"                          # torch env: training and the model server
export GR00T_PY="${GR00T_PY:-$BOLT_PY}"                                     # SONIC / GR00T / PHP policy servers
export EVORA_PY="${EVORA_PY:-$BOLT_PY}"                                     # EVORA baseline only

export BOLT_BASELINES="${BOLT_BASELINES:-$BOLT_ROOT/third_party}"
export BOLT_ISAAC_ASSETS="${BOLT_ISAAC_ASSETS:-$BOLT_ROOT/third_party/isaac_assets}"
export BOLT_SCENE_ASSETS="${BOLT_SCENE_ASSETS:-$BOLT_ROOT/third_party/scene_assets}"
export PEGASUS_DIR="${PEGASUS_DIR:-$BOLT_ROOT/third_party/PegasusSimulator}"

export PYTHONPATH="$BOLT_ROOT:$PYTHONPATH"     # makes `import bolt` work (or: pip install -e .)
