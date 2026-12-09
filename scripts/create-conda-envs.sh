#!/usr/bin/env bash
# Creates the extra conda environments defined in envs/*.yml inside this
# repository, at .conda/envs/<name>. This is the conda counterpart of
# `pixi install -e <name>`, which uses .pixi/envs/<name>.
#
#   bash scripts/create-conda-envs.sh              # all of them
#   bash scripts/create-conda-envs.sh uma orbmol   # just these
#
# Re-running updates an environment that already exists. Set CONDA=mamba to
# use mamba instead of conda.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
conda_cmd="${CONDA:-conda}"

if [ "$#" -gt 0 ]; then
    names=("$@")
else
    names=()
    for f in "$repo_root"/envs/*.yml; do
        names+=("$(basename "$f" .yml)")
    done
fi

for name in "${names[@]}"; do
    spec="$repo_root/envs/$name.yml"
    prefix="$repo_root/.conda/envs/$name"
    if [ ! -f "$spec" ]; then
        echo "No environment file $spec" >&2
        exit 1
    fi
    if [ -d "$prefix/conda-meta" ]; then
        echo "Updating $name in $prefix"
        "$conda_cmd" env update -f "$spec" -p "$prefix" --prune
    else
        echo "Creating $name in $prefix"
        "$conda_cmd" env create -f "$spec" -p "$prefix" -y
    fi
done
