#!/usr/bin/env bash
# Registers the chem-env conda environment as a Jupyter kernel. This is the
# conda counterpart of `pixi run install-kernel`.
#
#   bash scripts/install-conda-kernel.sh
#   bash scripts/install-conda-kernel.sh my-env    # if chem-env has another name
# 
# Jupyter starts the kernel's python directly, without `conda activate`, so the
# environment's PATH is saved into the kernelspec, with .gxtb/bin (from
# `bash scripts/install-gxtb.sh`) first if it exists.
# Rerun after recreating or moving the environment, or after installing g-xTB.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
gxtb_bin="$repo_root/.gxtb/bin"
[ -x "$gxtb_bin/xtb" ] || gxtb_bin=""

env_name="${1:-chem-env}"
kernel_name="${KERNEL_NAME:-peregrine-conda}"
display_name="${KERNEL_DISPLAY_NAME:-peregrine (conda)}"
conda_cmd="${CONDA:-conda}"

# Single quotes: $PATH must be expanded inside the activated environment.
"$conda_cmd" run --no-capture-output -n "$env_name" bash -c '
    python -m ipykernel install --user \
        --name "$1" --display-name "$2" --env PATH "${3:+$3:}$PATH"
' _ "$kernel_name" "$display_name" "$gxtb_bin"
