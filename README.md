# Peregrine

__Project is under construction__

Software for building transition states in a high-throughput fashion. Input TS geometry and SMILES => Output TS structures. Enables reactivity screening and building datasets for MLPs and AI/ML applications.

# The big idea proposition in 30 seconds

Chemist needs to optimise reaction for an industrial process. They will need to explore 100s of possibilities to build a map get to a final solution, a very resource intensive process when done in the laboratory.

Building that same map can be done computationally, using a fraction of the resources versus map making in the laboratory.

However, experimental chemists typically lack the programming and computational expertise to build maps computationally, this is where my no-code software idea comes in.

# Installation

Python Version 3.12 and all packages can be installed in one of two ways. [__pixi__](https://pixi.sh) is the newer option: it reads the environment from `pyproject.toml`, pins every package in `pixi.lock` and also handles g-xTB and CREST. The original conda route with `environment.yml` is still supported. Both pixi and __Miniforge__ have BSD 3-clause licenses, handy for commercial use.

## Option 1: pixi

### Installing Dependencies and Peregrine itself
```
pixi install
```
This downloads everything from conda-forge into a `.pixi` folder inside this repository and installs Peregrine in editable mode, so there is no separate `pip install -e .` step.

### Use the pixi environment
Run a single command inside the environment:
```
pixi run python my_script.py
```
or open a shell with the environment activated:
```
pixi shell
```
On Linux, `pixi install` picks the CUDA build of PyTorch when it finds an NVIDIA driver supporting CUDA 12 or newer, and the CPU build otherwise.

### Install g-xTB
g-xTB is not on conda-forge, so it is downloaded from the [Grimme Lab GitHub](https://github.com/grimme-lab/g-xtb) release instead:
```
pixi run install-gxtb
```
This puts the binary in `.pixi/gxtb/bin`, which the pixi environment adds to `PATH`. `pixi run test` runs it automatically if needed. Supported platforms are Linux x86_64 and macOS (arm64 and x86_64).

### CREST
CREST has its own environment, because the conda-forge `crest` package brings the conda-forge `xtb` with it:
```
pixi run -e crest crest --version
```
To run CREST jobs from SLURM scripts written by `WriteCRESTInput`, activate the environments with `pixi shell-hook`:
```python
manifest = "--manifest-path /path/to/Peregrine/pyproject.toml"
ms.WriteCRESTInput(
    crest_file_directory=Path("crest_runs"),
    activate_CREST=f'eval "$(pixi shell-hook -e crest {manifest})"',
    # Only used with runtype="dynamics", to switch back to Peregrine afterwards.
    activate_peregrine=f'eval "$(pixi shell-hook {manifest})"',
)
```

### Machine-learned potentials (SevenNet, UMA, OrbMol)
Each potential has its own environment, because their dependencies clash with each other and with Peregrine's. `pixi install` only installs the default environment, so install the ones you need:
```
pixi install -e sevennet -e uma -e orbmol
```
or everything at once with `pixi install --all`. These environments are available on Linux and Apple-silicon macOS.

The UMA weights are gated: accept the licence for `facebook/UMA` on Hugging Face, then log in once with `pixi run -e uma hf auth login`.

Pass each environment's folder to the matching method:
```python
envs = Path("/path/to/Peregrine/.pixi/envs")
molObj.OptimiseGeometry_7net_bin(
    sevennet_env_path=envs / "sevennet",
    sevennet_model_path="/path/to/sevennet-checkpoints",
    sevennet_model="checkpoint_7net_nano_4.5.pth",
)
molObj.OptimiseGeometry_UMA_bin(uma_env_path=envs / "uma")
molObj.OptimiseGeometry_OrbMol_bin(
    orbmol_env_path=envs / "orbmol",
    orbmol_model_path="/path/to/orbmol-checkpoints",
    orbmol_model="orb-v3-conservative-omol-20250820.ckpt",
)
```

### Test to make sure Peregrine is correctly installed and working
```
pixi run test
```

## Option 2: conda

All packages are downloaded within the conda environment that must be called "chem-env". All packages are managed with __Miniforge__, works well across different platforms.

### Installing Dependencies for chem-env, the python environment for Peregrine
```
conda env create -f environment.yml --name chem-env -y
```

### Activate the conda environment
```
conda activate chem-env
```

### Install Peregrine itself
```
pip install -e .
```

### Register the Jupyter kernel
```
bash scripts/install-conda-kernel.sh
```
This adds a "peregrine (conda)" kernel that runs chem-env, next to the pixi "peregrine" kernel. Rerun it after recreating the environment.

### Install the latest g-xTB release
Download the latest release from the [Grimme Lab GitHub](https://github.com/grimme-lab/g-xtb). The files in the g-xTB release may flag the MacOS quarantine check. If this happens run:

```
cd /path/to/xtb-bleed-*/
xattr -dr com.apple.quarantine .
chmod +x bin/*
./bin/xtb --version
```

### Test to make sure Peregrine is correctly installed and working
```
pytest -v -s
```
Make sure the pathway to the xtb binary is set.

### CREST and machine-learned potentials
CREST, SevenNet, UMA and OrbMol each get their own environment, defined in the `envs` folder. Create all of them, or just the ones you name, inside this repository at `.conda/envs/<name>`:
```
bash scripts/create-conda-envs.sh
bash scripts/create-conda-envs.sh uma orbmol
```
Running it again updates environments that already exist. Set `CONDA=mamba` to use mamba.

The UMA weights are gated: accept the licence for `facebook/UMA` on Hugging Face, then log in once with `conda run -p .conda/envs/uma hf auth login`.

Pass the environment folders to Peregrine in the same way as in the pixi section, with `.conda/envs` in place of `.pixi/envs`. For CREST jobs:
```python
ms.WriteCRESTInput(
    crest_file_directory=Path("crest_runs"),
    activate_CREST="conda activate /path/to/Peregrine/.conda/envs/crest",
)
```
`activate_peregrine` defaults to `conda deactivate` followed by `conda activate chem-env`, so it only needs setting if your Peregrine environment has another name.

# Description of Dependencies

## Chemistry Related Dependencies
__RDKit__ is a critical package that would be very hard to replace. Very good at handling if `smiles` and `SMARTS` strings, machine readable information for chemical structures. Has atom mapping capabilities, heavily utilised in this project by mapping `SMARTS` that is used build transition states with the `Molecule` class.

__Openbabel__ has extremely useful functionality for assigning 3D coordinates to `smiles` strings and thus converting them to `.xyz` files or our preferred file `.mol2` files. `.mol2` files are very useful since they contain not only the cartesian coordinates of the atoms but also the bonding, and atom properties information. Openbabel has optimising functions to optimise molecules with the Universal Force Field (UFF).

__xyzgraph__ and __RCgraph__ are excellent packages developed by Alister Goodfellow, really handy for characterising transition states and assigning bonds to XYZ coordinates.

__ASE__ (Atomic Simulation Environment) Can be thought of as an adapter for linking packages that calculate molecular properties to interface with python. For example, it can interface with xTB to optimise molecules, or maybe a Machine Learning Potential (MLP). It would be faster to interface with xTB direct in the command line but ASE can do constrained optimisations and Nudge Elastic Band (NEB) calculations to find Transition States (TS).

__PySCF__ can run all sorts of quantum chemical calculations and is highly customisable. Only works on linux, so if using windows please use __wsl__ to run __PySCF__.

__tblite__ can run xtb calculations very quickly with the added benefit of retrieving the matrices used to perform the calculations.

## Python Classics
__Numpy__, __Pandas__, and __Matplotlib__ are the holy trinity of basic scientific python programming. NumPy and pandas are by far the most useful, matplotlib is occasionally used to visualise results and trying to understand certain problems better but it is not integral for the project at all. But I like to have it installed just in case.

## Add ons that may or may not be useful in the final product
__Scipy__ and __scikit-learn__

## GUI Related Dependencies
__PyVista__ an excellent toolkit for 3D modelling of out molecules. __PyQt5__ Don't quite know how to install the exact version but it should not matter to much. __VTK__ (Visualisation Tool Kit).
