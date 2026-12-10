# Peregrine

__Project is under construction__

Software for building transition states in a high-throughput fashion. Input TS geometry and SMILES => Output TS structures. Enables reactivity screening and building datasets for MLPs and AI/ML applications.

# The big idea in 30 seconds

A chemist needs to optimise a reaction for an industrial process. They will need to explore hundreds of possibilities to build a map and reach a final solution, a very resource-intensive process when done in the laboratory.

Building that same map can be done computationally, using a fraction of the resources needed in the laboratory.

However, experimental chemists typically lack the programming and computational expertise to build maps computationally. This is where my no-code software idea comes in.

# Installation

Peregrine needs Python 3.12. Everything can be installed in one of two ways:

- [__pixi__](https://pixi.sh) is the newer option. It reads the environments from `pyproject.toml` and pins every package in `pixi.lock`.
- __conda__ (via [__Miniforge__](https://github.com/conda-forge/miniforge)) uses `environment.yml` and the files in `envs/`.

Both routes cover the same things: Peregrine itself, g-xTB, a Jupyter kernel, CREST and the machine-learned potentials. pixi and Miniforge both have BSD 3-clause licences, handy for commercial use.

## Option 1: pixi

### Install Peregrine and its dependencies
```
pixi install
```
This downloads everything from conda-forge into a `.pixi` folder inside this repository and installs Peregrine in editable mode. On Linux it picks the CUDA build of PyTorch when it finds an NVIDIA driver supporting CUDA 12 or newer, and the CPU build otherwise.

### Install g-xTB and the Jupyter kernel
```
pixi run setup
```
This runs two tasks, which can also be run on their own:

- `pixi run install-gxtb` downloads g-xTB from the [Grimme Lab GitHub](https://github.com/grimme-lab/g-xtb) into `.pixi/gxtb`, because g-xTB is not on conda-forge. The pixi environment puts `.pixi/gxtb/bin` on `PATH`. Supported platforms are Linux x86_64 and macOS (arm64 and x86_64).
- `pixi run install-kernel` registers the environment as the `peregrine-pixi` Jupyter kernel. Rerun it after moving or re-cloning the repository, because the kernel stores absolute paths.

### Use the environment
Run a single command inside the environment:
```
pixi run python my_script.py
```
open a shell with the environment activated:
```
pixi shell
```
or pick the `peregrine-pixi` kernel in Jupyter.

### Test that Peregrine is installed and working
```
pixi run test
```
This installs g-xTB first if it is missing.

### CREST
CREST has its own environment, because the conda-forge `crest` package brings the conda-forge `xtb` with it, which has no g-xTB:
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

### Machine-learned potential environments
`pixi install` only installs the default environment. Install the potentials you need:
```
pixi install -e sevennet -e uma -e orbmol
```
or every environment at once with `pixi install --all`. These environments are available on Linux and Apple-silicon macOS. They end up in `.pixi/envs/<name>`; see [Machine-learned potentials](#machine-learned-potentials-sevennet-uma-orbmol) for how to use them.

## Option 2: conda

The Peregrine environment must be called `chem-env`. Run these commands from the repository folder.

### Create chem-env and install Peregrine
```
conda env create -f environment.yml --name chem-env -y
conda activate chem-env
pip install -e .
```

### Install g-xTB
g-xTB is not on conda-forge, so download the same pinned release that pixi uses:
```
bash scripts/install-gxtb.sh
```
This puts the binary in `.gxtb/bin` and checks the download against a pinned checksum. Peregrine finds `xtb` on `PATH`, so add it to chem-env's activation (with chem-env active):
```
sudo mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
echo "export PATH=\"$PWD/.gxtb/bin:\$PATH\"" | sudo tee "$CONDA_PREFIX/etc/conda/activate.d/gxtb.sh" > /dev/null
conda activate chem-env
```
Peregrine ignores any `xtb` whose path contains `conda` or `miniforge` (to avoid the conda-forge build), so do not move g-xTB into a conda folder. Set `GXTB_DIR` before running the script to install it somewhere else.

### Register the Jupyter kernel
```
bash scripts/install-conda-kernel.sh
```
This adds a `peregrine-conda` kernel. It puts `.gxtb/bin` first on the kernel's `PATH`, so install g-xTB before registering. Rerun it after recreating the environment or installing g-xTB.

### Test that Peregrine is installed and working
```
pytest -v -s
```

### CREST and machine-learned potential environments
CREST, SevenNet, UMA and OrbMol each get their own environment, defined in the `envs` folder. Create all of them, or just the ones you name, inside this repository at `.conda/envs/<name>`:
```
bash scripts/create-conda-envs.sh
bash scripts/create-conda-envs.sh uma orbmol
```
Running it again updates environments that already exist. Set `CONDA=mamba` to use mamba.

For CREST jobs:
```python
ms.WriteCRESTInput(
    crest_file_directory=Path("crest_runs"),
    activate_CREST="conda activate /path/to/Peregrine/.conda/envs/crest",
)
```
`activate_peregrine` defaults to `conda deactivate` followed by `conda activate chem-env`, so it only needs setting if your Peregrine environment has another name.

## Machine-learned potentials (SevenNet, UMA, OrbMol)

Each potential runs in its own environment, because their dependencies clash with each other and with Peregrine's. Peregrine starts that environment's Python as a separate process, so it works from scripts and from either Jupyter kernel. Pass each method the environment folder: `.pixi/envs/<name>` for pixi or `.conda/envs/<name>` for conda.

```python
envs = Path("/path/to/Peregrine/.pixi/envs")   # or .conda/envs

result = molObj.OptimiseGeometry_7net_bin(
    sevennet_env_path=envs / "sevennet",
    sevennet_model_path="/path/to/checkpoints/sevennet",
    sevennet_model="checkpoint_7net_nano_4.5.pth",
)
result = molObj.OptimiseGeometry_UMA_bin(
    uma_env_path=envs / "uma",
    uma_model_path="/path/to/checkpoints/uma",   # optional, see below
    uma_model="uma-s-1p2p1.pt",
)
result = molObj.OptimiseGeometry_OrbMol_bin(
    orbmol_env_path=envs / "orbmol",
    orbmol_model_path="/path/to/checkpoints/orbmol",
    orbmol_model="orb-v3-conservative-omol-20250820.ckpt",
)
```
Each method returns a dictionary with `converged`, `steps`, `initial_energy_eV`, `final_energy_eV`, `max_force_eV_per_A`, the optimised `positions_A` and the final `forces_eV_per_A`. It does not update the molecule's coordinates yet.

### UMA weights
- With `uma_model_path`, the checkpoint file is loaded directly, for example `uma-s-1p2p1.pt` downloaded from [facebook/UMA](https://huggingface.co/facebook/UMA). `.pt` is added to `uma_model` if missing.
- Without it, `uma_model` is a model name that fairchem downloads itself. The weights are gated: accept the licence for `facebook/UMA` on Hugging Face, then log in once with `pixi run -e uma hf auth login` or `conda run -p .conda/envs/uma hf auth login`. A name only works if the installed fairchem version lists it.

### OrbMol weights
orb-models loads PyTorch `.ckpt` files, but [Orbital-Materials/OrbMol](https://huggingface.co/Orbital-Materials/OrbMol) on Hugging Face provides `.safetensors`. Convert them once with the orbmol environment, which includes `safetensors`:
```
envs/orbmol/bin/python -c "import sys, torch; from safetensors.torch import load_file; torch.save(load_file(sys.argv[1]), sys.argv[2])" \
    orb-v3-conservative-omol-20250820.safetensors orb-v3-conservative-omol-20250820.ckpt
```
Replace `envs/orbmol` with `.pixi/envs/orbmol` or `.conda/envs/orbmol`.

# Description of Dependencies

## Chemistry Related Dependencies
__RDKit__ is a critical package that would be very hard to replace. It is very good at handling `smiles` and `SMARTS` strings, machine-readable representations of chemical structures. It has atom-mapping capabilities, which this project relies on heavily: the `Molecule` class maps `SMARTS` strings to build transition states.

__Openbabel__ has extremely useful functionality for assigning 3D coordinates to `smiles` strings and converting them to `.xyz` files or our preferred `.mol2` files. `.mol2` files are very useful since they contain not only the Cartesian coordinates of the atoms but also the bonding and atom properties. Openbabel can also optimise molecules with the Universal Force Field (UFF).

__xyzgraph__ and __RCgraph__ are excellent packages developed by Alister Goodfellow, really handy for characterising transition states and assigning bonds to XYZ coordinates.

__ASE__ (Atomic Simulation Environment) can be thought of as an adapter that lets packages calculating molecular properties talk to Python. For example, it can drive xTB or a machine-learned potential (MLP) to optimise molecules. Calling xTB directly from the command line would be faster, but ASE can do constrained optimisations and Nudged Elastic Band (NEB) calculations to find transition states (TS).

__PySCF__ can run all sorts of quantum chemical calculations and is highly customisable. It does not run natively on Windows, so use __WSL__ there.

__tblite__ can run xtb calculations very quickly, with the added benefit of retrieving the matrices used to perform the calculations.

## Python Classics
__NumPy__, __pandas__ and __Matplotlib__ are the holy trinity of basic scientific Python programming. NumPy and pandas are by far the most useful. Matplotlib is occasionally used to visualise results and understand certain problems better, but it is not integral to the project. I like to have it installed just in case.

## Add-ons that may or may not be useful in the final product
__SciPy__ and __scikit-learn__

## GUI Related Dependencies
__PyVista__ is an excellent toolkit for 3D modelling of our molecules, built on __VTK__ (Visualization Toolkit). __PyQt__ provides the window it runs in; the exact version should not matter much.
