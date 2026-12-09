import os
import re
import shutil
import zipfile
from pathlib import Path
import subprocess
import glob
import warnings
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from functools import partial
import itertools
import traceback
import tempfile
import shutil
import time

import h5py

from sklearn.manifold import MDS
from sklearn.cluster import DBSCAN

import kmedoids

from .atom import Atom
from .molecule import Molecule

from .molecule import BohrRad_to_Angstrom

import pandas as pd

import numpy as np

from dscribe.descriptors import SOAP

from peregrine.molecule import _GeneralHelper_MinutesToHHMMSS


def _GeneralHelper_CalculateRAM(
    package: str,
    method: str,
    number_of_primitives: int,
) -> int:
    """
    RAM (MB) = A * (primitives ^ x) + c
    """
    coeff_dict = {
        "Psi4": {
            "wb97m-d3bj": {
                "A": 2.98120298e-01,
                "x": 1.95881368e00,
                "c": 4000,
            },
        }
    }
    if method in coeff_dict[package]:
        A = coeff_dict[package][method]["A"]
        x = coeff_dict[package][method]["x"]
        c = coeff_dict[package][method]["c"]
        return int((A * (number_of_primitives**x)) + c)
    else:
        return None


def _GeneralHelper_TooSmallBondAngle(
    molObj: Molecule, minimum_bond_angle: float
) -> bool:
    for atomObj in molObj.AtomsList:
        n_atoms = molObj.GetAtomNeighbours(AtomObject=atomObj)
        for atomObj1, atomObj2 in itertools.combinations(n_atoms, 2):
            theta = np.rad2deg(
                molObj.GetBondAngle(AtomObjects=[atomObj1, atomObj, atomObj2])
            )
            if theta <= minimum_bond_angle:
                return True
    return False


def _GeneralHelper_RattleCoordinates(args):
    # Written by Claude Opus 5.5, function is untested
    key, coords, sigma, max_displacement, seed_seq = args
    rng = np.random.default_rng(seed_seq)
    n_atoms = coords.shape[0]
    directions = rng.normal(size=(n_atoms, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    distances = np.abs(rng.normal(0.0, sigma, size=n_atoms))
    distances = np.minimum(distances, max_displacement)
    return key, coords + directions * distances[:, None]


def _GeneralHelper_TooLargeBondLength(
    molObj: Molecule, maximum_bond_length: float
) -> bool:
    for atomObj in molObj.AtomsList:
        for n_atom in molObj.GetAtomNeighbours(AtomObject=atomObj):
            length = np.linalg.norm(atomObj.Coordinates - n_atom.Coordinates)
            if length > maximum_bond_length:
                return True
    return False


def _xTBBinHelper_OptimiseOne(args):
    (
        identifier,
        Molecule,
        xtb_bin_path,
        solvent_model,
        solvent,
        opt_tol,
        opt_cycles,
        xtb_method,
        fixed_atoms,
        time_limit,
        optimise_geometry,
        get_gradients,
    ) = args
    try:
        new_molecule = Molecule.OptimiseGeometry_xTB_bin(
            xtb_binary_path=xtb_bin_path,
            solvent_model=solvent_model,
            solvent=solvent,
            opt_tol=opt_tol,
            opt_cycles=opt_cycles,
            xtb_method=xtb_method,
            fixed_atoms=fixed_atoms,
            time_limit=time_limit,
            optimise_geometry=optimise_geometry,
            get_gradients=get_gradients,
        )
    except Exception:
        return identifier, None, traceback.format_exc()
    return identifier, new_molecule, None


def _xTBHelper_FindBinary() -> str:
    """
    Locate a standalone (non-conda) xtb binary and return its bin/ directory.

    Search order:
      1. $XTB_BIN (path to the xtb executable or its bin/ directory)
      2. PATH
      3. ~/xtb-*/bin/xtb and ~/*/xtb-*/bin/xtb  (Linux/macOS)
      4. Spotlight (macOS only)
    """

    def _ok(p: str) -> bool:
        return os.path.isfile(p) and os.access(p, os.X_OK)

    def _is_conda(p: str) -> bool:
        return "conda" in p or "miniforge" in p

    hits: list[str] = []

    def _add(p: str) -> None:
        rp = os.path.realpath(p)
        if _ok(rp) and rp not in hits:
            hits.append(rp)

    # 1. Explicit override
    if env := os.environ.get("XTB_BIN"):
        _add(os.path.join(env, "xtb") if os.path.isdir(env) else env)

    # 2. PATH
    if p := shutil.which("xtb"):
        _add(p)

    # 3. Common install locations in $HOME
    home = os.path.expanduser("~")
    for pattern in ("xtb-*/bin/xtb", "*/xtb-*/bin/xtb", "xtb/bin/xtb"):
        for p in sorted(glob.glob(os.path.join(home, pattern)), reverse=True):
            _add(p)  # reverse sort -> newest version first

    # 4. Spotlight (macOS)
    try:
        out = subprocess.run(
            ["mdfind", "-name", "xtb"], capture_output=True, text=True, timeout=30
        ).stdout
        for p in out.splitlines():
            if p.endswith("/bin/xtb"):
                _add(p)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    for hit in hits:
        if hit.endswith("/bin/xtb") and not _is_conda(hit):
            return os.path.dirname(hit) + os.sep  # ".../bin/"

    raise ValueError(
        "Could not find a standalone xtb binary. Checked: $XTB_BIN, PATH, "
        f"~/xtb-*/bin/xtb, Spotlight. Candidates found (rejected): {hits or 'none'}"
    )


def _solvate_worker(key, molObj, kwargs):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_STACKSIZE"] = "4G"

    original_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix=f"{key}_") as tmpdir:
        os.chdir(tmpdir)
        try:
            molObj.SolvateAndOptimiseMetalCentre(**kwargs)
        except Exception as e:
            raise RuntimeError(
                f"{e!r}\n"
                f"filename={getattr(e, 'filename', None)}\n"
                f"cwd={os.getcwd()}\n"
                f"xtb on PATH: {shutil.which('xtb')}\n"
                f"{traceback.format_exc()}"
            ) from None
        finally:
            os.chdir(original_cwd)
    return key, molObj


def _GeneralHelper_ReadSMILESStrings(args):
    SMILES, Identifier, AddHydrogens, mol_file_directory = args
    molObj = Molecule.ReadSMILESString(SMILES, Identifier, AddHydrogens=AddHydrogens)
    if molObj is None:
        return None
    if mol_file_directory is None:
        return molObj
    else:
        with open(f"{str(mol_file_directory)}/{molObj.Identifier}.mol", "w") as f:
            f.write(molObj.WriteMolString())
            f.close()


def _GeneralHelper_LoadMolFile(mol_file_directory: str, mol_file: str) -> "Molecule":
    with open(f"{mol_file_directory}/{mol_file}") as f:
        return Molecule.ReadMolString(f.read())


def _MACEHelper_InitWorker():
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")


def _MACEHelper_OptimiseOne(item):
    key, molObj = item
    molObj.OptimiseGeometry_MACE(logfile=None)
    return key, molObj


class MoleculeSet:
    def __init__(self):
        self.ResultsDF: pd.DataFrame | None = None
        self.MoleculesDict: dict[str, Molecule] = {}

    def UpdateDictionaryNames(self):
        new_dict = {}
        for molObj in self.MoleculesDict.values():
            new_dict[molObj.Identifier] = molObj
        self.MoleculesDict = new_dict

    def AddMolecule(self, MoleculeObject: "Molecule | list[Molecule] | MoleculeSet"):
        if type(MoleculeObject) == list:
            for molObj in MoleculeObject:
                self.MoleculesDict[molObj.Identifier] = molObj
        elif type(MoleculeObject) == MoleculeSet:
            for molObj in MoleculeObject.MoleculesDict.values():
                self.MoleculesDict[molObj.Identifier] = molObj
        else:
            self.MoleculesDict[MoleculeObject.Identifier] = MoleculeObject

    # === Filter MoleculeSet ===

    def RemoveMolecule(self, MoleculeObject: Molecule | list[Molecule]):
        if type(MoleculeObject) == list:
            for molObj in MoleculeObject:
                del self.MoleculesDict[molObj.Identifier]
        else:
            del self.MoleculesDict[MoleculeObject.Identifier]

    def RemoveDuplicateMolecules(self):
        if self.ResultsDF is None:
            self.ResultsDF = pd.DataFrame(
                {
                    "Identifier": [
                        molObj.Identifier for molObj in self.MoleculesDict.values()
                    ],
                    "Inchi strings": [
                        molObj.WriteInchiString()
                        for molObj in self.MoleculesDict.values()
                    ],
                }
            )
        else:
            print("Need to add fast functionality here")
        self.ResultsDF = self.ResultsDF.drop_duplicates(
            subset="Inchi strings", keep="first"
        ).reset_index(drop=True)
        identifiers = set(self.ResultsDF["Identifier"])
        self.MoleculesDict = {
            key: molObj
            for key, molObj in self.MoleculesDict.items()
            if molObj.Identifier in identifiers
        }

    def RemoveNonsensicalGeometries(
        self,
        minimum_bond_angle: float = 50,
        maximum_bond_length: float = 4,
    ):
        identifiers_to_remove = []
        for molObj in self.MoleculesDict.values():
            if _GeneralHelper_TooSmallBondAngle(molObj, minimum_bond_angle):
                identifiers_to_remove.append(molObj.Identifier)
                continue
            if _GeneralHelper_TooLargeBondLength(molObj, maximum_bond_length):
                identifiers_to_remove.append(molObj.Identifier)
                continue
        for identifier in identifiers_to_remove:
            del self.MoleculesDict[identifier]

    # === Read in molecule information (mainly from directories) ===

    def WriteXYZFileDirectory(self, xyz_file_directory: str):
        os.makedirs(xyz_file_directory, exist_ok=True)

        def write(item):
            identifier, molObj = item
            with open(f"{xyz_file_directory}/{identifier}.xyz", "w") as f:
                f.write(molObj.WriteXYZString())

        workers = max(1, (os.cpu_count() or 2) // 2)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            # list() forces iteration, so exceptions propagate instead of being swallowed
            list(executor.map(write, self.MoleculesDict.items()))

    @classmethod
    def ReadXYZFileDirectory(
        cls,
        xyz_directory_path: str,
        template_MoleculeSet: "MoleculeSet | None" = None,
        template_Molecule: "Molecule | None" = None,
    ) -> "MoleculeSet":
        xyz_dir = os.listdir(xyz_directory_path)
        instance = cls()
        if template_Molecule is not None:
            for xyz_file in xyz_dir:
                with open(f"{xyz_directory_path}/{xyz_file}", "r") as f:
                    xyz_str = f.read()
                    f.close()
                AtomsList = Molecule.XYZFileToAtomsList(
                    xyz_file=f"{xyz_directory_path}/{xyz_file}"
                )
                if len(AtomsList) != len(template_Molecule.AtomsList):
                    raise ValueError("AtomLists lengths not matching")
                for atomObj, template_atomObj in zip(
                    AtomsList, template_Molecule.AtomsList
                ):
                    atomObj.FormalCharge = template_atomObj.FormalCharge
                    atomObj.Multiplicity = template_atomObj.Multiplicity
                molObj = deepcopy(template_Molecule)
                molObj.AtomsList = AtomsList
                molObj.Identifier = f"{molObj.Identifier}_{xyz_file.split(".")[0]}"
                instance.AddMolecule(molObj)
        elif template_MoleculeSet is not None:
            raise ValueError("Write some code here!")
        else:
            raise ValueError("Also write some code here!")
        return instance

    @classmethod
    def ReadMolFileDirectory(
        cls,
        mol_file_directory: str,
        do_not_read_opt_traj_files: bool = False,
        n_workers: int | bool = False,
        read_n_mol_files: int | None = None,
    ) -> "MoleculeSet":
        mol_file_list = [
            i for i in os.listdir(mol_file_directory) if i.endswith(".mol")
        ]
        if read_n_mol_files is not None:
            mol_file_list = mol_file_list[:read_n_mol_files]
        if do_not_read_opt_traj_files == True:
            mol_file_list = [i for i in mol_file_list if "_TRAJ" not in i]

        if n_workers == False:
            self = cls()
            for mol_file in mol_file_list:
                molObj = _GeneralHelper_LoadMolFile(mol_file_directory, mol_file)
                self.MoleculesDict[molObj.Identifier] = molObj
            return self
        else:
            self = cls()
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                for molObj in executor.map(
                    partial(_GeneralHelper_LoadMolFile, mol_file_directory),
                    mol_file_list,
                ):
                    self.MoleculesDict[molObj.Identifier] = molObj
            return self

    @classmethod
    def ReadTRJFile(cls, trj_file: str) -> "MoleculeSet":
        with open(trj_file, "r") as f:
            trj_str = f.read()
            f.close()
        # Split file up into molecule objects
        trj_list = trj_str.split("\n")
        if trj_list[-1] == "":
            del trj_list[-1]
        NumberOfAtoms = int(trj_list[0])
        xyz_file_length = NumberOfAtoms + 2
        number_of_mols = len(trj_list) / xyz_file_length
        instance = cls()
        conf_id = 0
        for idx in range(0, len(trj_list), xyz_file_length):
            AtomsList = []
            for atom_coords in trj_list[idx + 2 : idx + xyz_file_length]:
                atom_coords = [i for i in atom_coords.split(" ") if i != ""]
                AtomsList.append(
                    Atom(
                        AtomicSymbol=atom_coords[0],
                        Coordinates=np.array(
                            [
                                float(atom_coords[1]),
                                float(atom_coords[2]),
                                float(atom_coords[3]),
                            ]
                        ),
                        FormalCharge=0,
                        Multiplicity=1,
                    )
                )
            molObj = Molecule(
                Identifier=f"conf{conf_id}",
                BondOrderMatrix=np.zeros((NumberOfAtoms, NumberOfAtoms)),
                AtomsList=AtomsList,
            )
            conf_id += 1
            instance.AddMolecule(molObj)
        return instance

    @classmethod
    def ReadZippedMolFileDirectory(
        cls,
        zip_file_path: str,
        do_not_read_opt_traj_files: bool = False,
        parallel: bool = False,
        read_n_mol_files: int | None = None,
    ) -> "MoleculeSet":
        zip_file_path = Path(zip_file_path)
        if not zipfile.is_zipfile(zip_file_path):
            raise ValueError(f"{zip_file_path} is not a valid zip file")

        with (
            zipfile.ZipFile(zip_file_path) as zf,
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            file_counter = 0
            seen = set()
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = Path(info.filename).name
                # skip non-mol files and macOS zip junk (__MACOSX/, ._file.mol)
                if (
                    not name.endswith(".mol")
                    or name.startswith("._")
                    or "__MACOSX" in info.filename
                ):
                    continue
                if name in seen:
                    raise ValueError(
                        f"Duplicate file name '{name}' in different folders inside {zip_file_path}"
                    )
                seen.add(name)
                # write by base name only: flattens subfolders and blocks ../ path tricks
                with zf.open(info) as src, open(Path(tmpdir) / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                    file_counter += 1
                if read_n_mol_files is not None and file_counter == read_n_mol_files:
                    break

            return cls.ReadMolFileDirectory(
                tmpdir,
                do_not_read_opt_traj_files=do_not_read_opt_traj_files,
                n_workers=parallel,
            )

    @classmethod
    def ReadMol2File(cls, mol2_file: str) -> "MoleculeSet":
        """
        Reads all `.mol2` files in a given directory and parses them into Molecule objects.

        The method:
        - Scans the input directory for all `.mol2` files.
        - Reads each file and parses molecular data.
        - Stores all molecules in MoleculesDict indexed by Identifier.
        - Provides feedback on the number of molecules loaded.

        Args:
            mol2_directory (str): Path to the directory containing `.mol2` files.

        Raises:
            FileNotFoundError: If the directory does not exist.
            IOError: If files cannot be read.

        Example:
            mol_set = MoleculeSet()
            mol_set.ReadMol2Files("./mol2_files")
            print(mol_set.MoleculesDict.keys())
        """
        with open(mol2_file, "r") as f:
            file_content = f.read()
        # Split multiple molecules in file if present
        molecule_string_list = [
            i
            for i in file_content.split("@<TRIPOS>MOLECULE\n")
            if i != "" and "@<TRIPOS>ATOM" in i
        ]

        # Instantiate a new MoleculeSet
        instance = cls()
        for molecule_string in molecule_string_list:
            molObj = Molecule.ReadMol2String(molecule_string)
            if molObj is None:
                continue
            instance.MoleculesDict[molObj.Identifier] = molObj
        return instance

    @classmethod
    def ReadSMILESList(
        cls,
        SMILES_list: list,
        Identifier_List: list,
        AddHydrogens: bool = True,
        chunksize: int | None = None,
        print_every: int | None = None,
        max_workers: int | None = None,
        mol_file_directory: str | None = None,
    ) -> "MoleculeSet":

        if mol_file_directory is None:
            instance = cls()
        else:
            os.makedirs(mol_file_directory, exist_ok=True)

        if max_workers is not None:
            pass
        else:
            try:
                max_workers = len(os.sched_getaffinity(0))
            except AttributeError:  # not available on macOS
                max_workers = max(1, os.cpu_count() - 2)

        args = [
            (SMILES, Identifier, AddHydrogens, mol_file_directory)
            for SMILES, Identifier in zip(SMILES_list, Identifier_List)
        ]
        n_total = len(args)
        chunksize = chunksize or max(1, n_total // (max_workers))
        print_every = print_every or max(1, n_total // 10_000)

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for molObj in executor.map(
                _GeneralHelper_ReadSMILESStrings, args, chunksize=chunksize
            ):
                if molObj is not None and mol_file_directory is None:
                    instance.MoleculesDict[molObj.Identifier] = molObj

        if mol_file_directory is None:
            return instance
        else:
            return None

    @classmethod
    def ReadHDF5File(
        cls,
        hdf5_file_path: str,
        group_name: str = "Molecules",
        convert_coords_units: str = "Bohr_to_Ang",
        convert_grad_units: str = "Eh/Bohr_to_Eh/Ang",
    ) -> "MoleculeSet | None":
        """
        Reads a HDF5 file containing serialized Molecule objects and returns a MoleculeSet.

        Args:
            hdf5_file_path (str): Path to the HDF5 file.
            group_name (str): Name of the group in the HDF5 file where molecules are stored.

        # TODO: need to take into account formal charges and assign them
        # TODO: need to take into accound formal multiplcities
        # TODO: proper treatment of mayers bond orders
        """
        from .atom import ATOMIC_NUMBERS_TO_SYMBOLS

        with h5py.File(hdf5_file_path) as hdf5_file:
            try:
                group = hdf5_file[group_name]
                atomic_numbers = group["atomic_numbers"][()].astype(int)
                conformations = group["conformations"][()]
                elec_ens = group["dft_total_energy"][()]
                gradients = group["dft_total_gradient"][()]
                mayer_BOs = group["mayer_indices"][()]
                chargess = group["mbis_charges"][()]
            except KeyError:
                print(f"Group '{group_name}' not found. File structure:\n")

                def _show(name, obj):
                    indent = "  " * name.count("/")
                    leaf = name.rsplit("/", 1)[-1]
                    if isinstance(obj, h5py.Group):
                        print(f"{indent}{leaf}/")
                    else:
                        print(f"{indent}{leaf:30s} shape={obj.shape} dtype={obj.dtype}")

                hdf5_file.visititems(_show)
                return None
        # Conversion for before making Molecule Objects
        atomic_symbols = [
            ATOMIC_NUMBERS_TO_SYMBOLS[atomic_number] for atomic_number in atomic_numbers
        ]
        if convert_coords_units == "Bohr_to_Ang":
            conformations = conformations * BohrRad_to_Angstrom
        if convert_grad_units == "Eh/Bohr_to_Eh/Ang":
            gradients = gradients * (1 / BohrRad_to_Angstrom)
        instance = cls()
        idx = 0
        for elec_en, mayer_BO, gradient, conformation, charges in zip(
            elec_ens,
            mayer_BOs,
            gradients,
            conformations,
            chargess,
        ):
            print(int(round(np.array(charges).sum(), 0)))
            molObj = Molecule.MoleculeFromScratch(
                AtomicSymbols=atomic_symbols,
                FormalCharges=[
                    0
                    for _ in [int(round(np.array(charges).sum(), 0))]
                    + atomic_symbols[1:]
                ],
                FormalMultiplicities=[1 for _ in atomic_symbols],
                Coordinates=conformation,
                Gradients=gradient,
                BondOrderMatrix=mayer_BO,
                Identifier=f"{group_name}_{idx}",
            )
            idx += 1
            molObj.electronic_energy = elec_en
            instance.MoleculesDict[molObj.Identifier] = molObj
        return instance

    def ReadORCA6OutputDirectory(
        self,
        input_file_path: str,
        output_file_path: str,
    ):
        # TODO: test this code, it was written by Claud Haiku 4.5
        """
        Reads ORCA 6.0 optimization output files from a directory and converts them to Molecule objects.

        The method:
        - Scans the input directory for `.out` files.
        - Parses each ORCA output file into Molecule objects.
        - Stores all molecules in MoleculesDict indexed by Identifier.
        - Writes each molecule to a separate `.mol` file in the output directory.

        Args:
            input_file_path (str): Path to the directory containing ORCA `.out` files.
            output_file_path (str): Path to the directory where `.mol` files will be written.

        Raises:
            FileNotFoundError: If the input directory does not exist.
            IOError: If output files cannot be written.

        Example:
            mol_set = MoleculeSet()
            mol_set.ReadORCA6OptOutput(
                input_file_path="./orca_outputs",
                output_file_path="./mol_files"
            )
        """
        os.makedirs(output_file_path, exist_ok=True)

        # Collect all .out files from input directory
        orca_file_list = [
            f"{input_file_path}/{filename}"
            for filename in os.listdir(input_file_path)
            if filename.split(".")[-1] == "out"
        ]

        # Parse all ORCA files and collect molecules
        molecule_list = []
        for orca_file in orca_file_list:
            molecules_from_file = Molecule.ReadORCA6Output(
                ORCA_output_filepath=orca_file
            )
            molecule_list.extend(molecules_from_file)

        # Store molecules in dictionary and write to .mol files
        self.MoleculesDict = {mol.Identifier: mol for mol in molecule_list}

        for identifier, mol_obj in self.MoleculesDict.items():
            output_file = f"{output_file_path}/{identifier}.mol"
            with open(output_file, "w") as f:
                f.write(mol_obj.WriteMolString())

    def ReadORCA6OptimisationOutput(
        self,
        input_file_path: str,
        output_file_path: str,
    ):
        """
        Uses Molecule.ReadORCA6OutputGradients()
        The default of this function is that it does not fully derive molecule attributes
        """
        os.makedirs(output_file_path, exist_ok=True)
        dir_list = [
            f"{input_file_path}/{i}"
            for i in os.listdir(input_file_path)
            if i.split(".")[-1] == "out"
        ]
        NewMoleculesDict = {
            mol.Identifier: mol
            for sublist in [
                Molecule.ReadORCA6OutputGradients(
                    ORCA_output_filepath=out_file,
                    template_molObj=(
                        self.MoleculesDict[out_file.split("/")[-1].split(".")[0]]
                        if out_file.split("/")[-1].split(".")[0] in self.MoleculesDict
                        else None
                    ),
                )
                for out_file in dir_list
            ]
            for mol in sublist
        }
        for Identifier in NewMoleculesDict:
            with open(f"{output_file_path}/{Identifier}.mol", "w") as f:
                f.write(NewMoleculesDict[Identifier].WriteMolString())
                f.close()

    # === Write molecule information into directories ===

    def WriteMolFileDirectory(self, mol_file_directory: str, zipped: bool = False):
        os.makedirs(mol_file_directory, exist_ok=True)

        def write(item):
            identifier, molObj = item
            with open(f"{mol_file_directory}/{identifier}.mol", "w") as f:
                f.write(molObj.WriteMolString())

        workers = max(1, (os.cpu_count() or 2) // 2)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            # list() forces iteration, so exceptions propagate instead of being swallowed
            list(executor.map(write, self.MoleculesDict.items()))

        if zipped == True:
            shutil.make_archive(
                mol_file_directory,
                "zip",
                mol_file_directory,
            )
            shutil.rmtree(mol_file_directory)

    def WritePySCFInput(
        self,
        pyscf_file_directory: str,
        method: str = "hf",
        basisset: dict | str = "def2-svp",
        ecp: list[str] | None = None,
        restricted: bool = True,
        calculation_type: str = "single point",
        get_gradients: bool = True,
        get_fock_matrix: bool = True,
        max_memory: int = 1000,  # in MB
        grid_density: int = 5,
        prune_grids: None | bool = True,
        optimisation_convergence_settings: dict | None = None,
        job_scheduler_used: None | str = "slurm",
        CPU_count: int = 4,
        max_time: int = 2880,
        solvent_model: str | None = None,
        solvent: str | None = None,
        scratch_dir: str | None = None,
    ):
        os.makedirs(pyscf_file_directory, exist_ok=True)
        job_scheduler_used = job_scheduler_used.lower()
        submit_jobs = ""
        # Resubmit previous calculations only if unsuccessful
        if self.ResultsDF is not None:
            df = self.ResultsDF
            # freq6 = pd.to_numeric(df["Vibrational Frequency 6 (cm-1)"], errors="coerce")
            mask = df["Error Code"].notna()
            molObj_list = [self.MoleculesDict[i] for i in df.loc[mask, "Identifier"]]
        else:
            molObj_list = list(self.MoleculesDict.values())

        for molObj in molObj_list:
            pyscf_str = molObj.WritePySCFInput(
                method=method,
                basisset=basisset,
                ecp=ecp,
                restricted=restricted,
                calculation_type=calculation_type,
                get_gradients=get_gradients,
                get_fock_matrix=get_fock_matrix,
                max_memory=max_memory,  # in MB
                grid_density=grid_density,
                prune_grids=prune_grids,
                optimisation_convergence_settings=optimisation_convergence_settings,
                CPU_count=CPU_count,
                solvent=solvent,
                solvent_model=solvent_model,
            )
            with open(pyscf_file_directory / f"{molObj.Identifier}.py", "w") as f:
                f.write(pyscf_str)
                f.close()
            if job_scheduler_used == "slurm":
                slurm_str = molObj.WriteSLURMStringForPySCF(
                    job_name=molObj.Identifier,
                    CPU_count=CPU_count,
                    max_memory=max_memory,
                    max_time=max_time,
                    scratch_dir=scratch_dir,
                )
                with open(pyscf_file_directory / f"{molObj.Identifier}.sh", "w") as f:
                    f.write(slurm_str)
                    f.close()
                submit_jobs += f"sbatch {molObj.Identifier}.sh\n"
        if submit_jobs != "":
            with open(pyscf_file_directory / f"submit_jobs.sh", "w") as f:
                f.write(submit_jobs)
                f.close()

    def WriteORCAInput(
        self,
        orca_file_directory: str,
        method: str = "hf",
        basisset: str = "def2-svp",
        local_basissets: dict | None = None,
        ORCA_commands: str = "opt freq",
        orca_exe_path: str | None = None,
        CPU_count: int = 4,
        max_memory: int = 1000,  # MB
        max_time: None | int = 2880,  # minuets
        job_scheduler_used: None | str = "SLURM",
        MPI_used: None | str = "OpenMPI",
        file_types_to_save: list[str] = [".out", ".xyz"],
    ):
        if job_scheduler_used is not None:
            job_scheduler_used = job_scheduler_used.lower()
        os.makedirs(orca_file_directory, exist_ok=True)
        submit_jobs = ""
        # Resubmit previous calculations only if unsuccessful
        if self.ResultsDF is not None:
            df = self.ResultsDF
            freq6 = pd.to_numeric(df["Vibrational Frequency 6 (cm-1)"], errors="coerce")
            mask = df["Error Code"].notna() | (freq6 < 0) | freq6.isna()
            molObj_list = [self.MoleculesDict[i] for i in df.loc[mask, "Identifier"]]
        else:
            molObj_list = list(self.MoleculesDict.values())
        # Sort local basissets
        new_local_basissets = None
        num_basisset_funcs = None
        if local_basissets is not None:
            new_local_basissets = {}
            for atomic_symbols in local_basissets:
                local_basisset = local_basissets[atomic_symbols]
                atomic_symbols = [
                    i for i in atomic_symbols.replace(" ", "").split(",") if i != ""
                ]
                for atomic_symbol in atomic_symbols:
                    new_local_basissets[atomic_symbol] = local_basisset
        # Write jobs
        for molObj in molObj_list:

            # Sort local basissets
            if new_local_basissets is not None:
                local_basissets = {
                    atomic_symbol: (
                        new_local_basissets[atomic_symbol]
                        if atomic_symbol in new_local_basissets
                        else basisset
                    )
                    for atomic_symbol in molObj.GetAtomicSymbolsList()
                }
                if len(local_basissets) == 0:
                    local_basissets = None

            orca_inp, queue_sh = molObj.WriteORCAInput(
                method=method,
                basisset=basisset,
                local_basissets=local_basissets,
                ORCA_commands=ORCA_commands,
                CPU_count=CPU_count,
                max_memory=max_memory,
                max_time=max_time,
                job_scheduler_used=job_scheduler_used,
                MPI_used=MPI_used,
                file_types_to_save=file_types_to_save,
            )
            with open(orca_file_directory / f"{molObj.Identifier}.inp", "w") as f:
                f.write(orca_inp)
                f.close()
            if job_scheduler_used == "slurm":
                submit_jobs += f"sbatch {molObj.Identifier}.sh\n"
                with open(orca_file_directory / f"{molObj.Identifier}.sh", "w") as f:
                    f.write(queue_sh)
                    f.close()
            else:
                if orca_exe_path is None:
                    raise ValueError(
                        "orca_exe_path must be provided if job_scheduler_used is None"
                    )
                submit_jobs += f"{orca_exe_path}/orca {molObj.Identifier}.inp > {molObj.Identifier}.out\n"
        with open(orca_file_directory / "submit_jobs.sh", "w") as f:
            f.write(submit_jobs)
            f.close()

    def WritePsi4Input(
        self,
        psi4_file_directory: str,
        method: str = "wb97m-d3bj",
        basisset: str = "def2-tzvppd",
        local_basissets: dict | None = None,
        ecp: dict | None = None,
        optimise_geometry: bool = False,
        get_frequency: bool = False,
        get_gradient: bool = False,
        restricted: bool = False,
        set_options: dict | None = None,
        CPU_count: int = 4,
        max_memory: int | None = None,
        max_time: None | int = 2880,
        job_scheduler_used: None | str = "slurm",
        slurm_partition: None | str = "high-mem",
        file_types_to_save: list[str] = [".out", ".json", ".fock"],
        psi4_command: str | None = None,
        scratch_dir: str | None = None,
        remove_negative_frequencies: bool = True,
        resource_estimation: bool = False,
        output_dir: str | None = None,
    ):
        os.makedirs(psi4_file_directory, exist_ok=True)
        if job_scheduler_used is not None:
            job_scheduler_used = job_scheduler_used.lower()
        submit_jobs = ""

        # Resubmit previous calculations only if unsuccessful
        if self.ResultsDF is not None:
            molObj_list = [
                self.MoleculesDict[identifier]
                for identifier in self.ResultsDF[
                    self.ResultsDF["Error Code"].isna() == False
                ].index
            ]
            molObj_list += [
                self.MoleculesDict[identifier]
                for identifier in self.ResultsDF[
                    self.ResultsDF["Vibrational Frequency 6 (cm-1)"] < 0
                ].index
            ]
        else:
            molObj_list = self.MoleculesDict.values()

        # Sort local basissets
        new_local_basissets = None
        num_basisset_funcs = None
        if local_basissets is not None:
            new_local_basissets = {}
            for atomic_symbols in local_basissets:
                local_basisset = local_basissets[atomic_symbols]
                atomic_symbols = [
                    i for i in atomic_symbols.replace(" ", "").split(",") if i != ""
                ]
                for atomic_symbol in atomic_symbols:
                    new_local_basissets[atomic_symbol] = local_basisset

        OG_restricted = restricted
        OG_set_options = set_options
        rec_str = "Identifier,RAM (MB),Number of Primitives,\n"
        for molObj in molObj_list:

            # Sort local basissets
            if new_local_basissets is not None:
                local_basissets = {
                    atomic_symbol: (
                        new_local_basissets[atomic_symbol]
                        if atomic_symbol in new_local_basissets
                        else basisset
                    )
                    for atomic_symbol in molObj.GetAtomicSymbolsList()
                }
                if len(local_basissets) == 0:
                    local_basissets = None

            # Esitmate RAM required by calculating the number of primitives
            if local_basissets is None:
                num_basisset_funcs = molObj.GetNumberOfBasisSetFunctions(basisset)
            else:
                num_basisset_funcs = molObj.GetNumberOfBasisSetFunctions(
                    local_basissets
                )
            # Change to unrestricted temporarily if multiplicity is greater than one
            if restricted == True and molObj.Multiplicity > 1:
                restricted = False
            # Check that memory does not exceed max memory
            # If memory exceeds the max then calculate integrals using disk
            memory = _GeneralHelper_CalculateRAM(
                package="Psi4",
                method=method,
                number_of_primitives=num_basisset_funcs,
            )
            if max_memory is not None:
                if memory > max_memory:
                    memory = max_memory
                    if set_options is not None:
                        set_options = set_options | {
                            "scf_type": "disk_df",
                            "scf_subtype": "out_of_core",
                            "dft_block_max_points": 128,
                        }
                    else:
                        set_options = {
                            "scf_type": "disk_df",
                            "scf_subtype": "out_of_core",
                            "dft_block_max_points": 128,
                        }
            psi4_inp, queue_sh = molObj.WritePsi4Input(
                method=method,
                basisset=basisset,
                local_basisset=local_basissets,
                ecp=ecp,
                optimise_geometry=optimise_geometry,
                get_frequency=get_frequency,
                get_gradient=get_gradient,
                restricted=restricted,
                set_options=set_options,
                CPU_count=CPU_count,
                max_memory=memory,
                max_time=max_time,
                job_scheduler_used=job_scheduler_used,
                slurm_partition=slurm_partition,
                file_types_to_save=file_types_to_save,
                psi4_command=psi4_command,
                scratch_dir=scratch_dir,
                output_dir=output_dir,
            )
            if resource_estimation == True:
                rec_str += f"{molObj.Identifier},{memory},{num_basisset_funcs},\n"
            if OG_restricted != restricted:
                restricted = OG_restricted
            if OG_set_options != set_options:
                set_options = OG_set_options

            with open(f"{psi4_file_directory}/{molObj.Identifier}.py", "w") as f:
                f.write(psi4_inp)
                f.close()
            if job_scheduler_used == "slurm":
                submit_jobs += f"sbatch {molObj.Identifier}.sh\n"
                with open(psi4_file_directory / f"{molObj.Identifier}.sh", "w") as f:
                    f.write(queue_sh)
                    f.close()
            elif job_scheduler_used is None:
                submit_jobs += f"python {molObj.Identifier}.py\n"
        with open(f"{psi4_file_directory}/submit_jobs.sh", "w") as f:
            f.write(submit_jobs)
            f.close()
        with open(f"{psi4_file_directory}_resrc_est.csv", "w") as f:
            f.write(rec_str)
            f.close()

    def WriteCRESTInput(
        self,
        crest_file_directory: str,
        activate_CREST: str,
        CPU_count: int = 4,
        max_memory: int = 1000,
        method: str = "gfn2",
        runtype: str = "imtd-gc",
        energy_window: float = 6,
        rmsd_threshold: float = 0.125,
        reference_topo: bool = False,
        job_scheduler_used: None | str = "slurm",
        HPC_partition: str | None = None,
        scratch_dir: str | None = None,
        max_time: int = 2880,
        restrict_metal_ligand_bonds: bool = False,
        MD_length_ps: float = 100.0,
        tstep: float = 1.0,
        dump: float = 100.0,
        temp: float = 300.0,
        shake: int = 0,
        hmass: float = 1.0,
        activate_peregrine: str = "conda deactivate\nconda activate chem-env",
    ):
        os.makedirs(crest_file_directory, exist_ok=True)
        submit_jobs = ""
        for molObj in self.MoleculesDict.values():
            molObj.WriteCRESTInput(
                crest_file_directory=crest_file_directory,
                activate_CREST=activate_CREST,
                CPU_count=CPU_count,
                max_memory=max_memory,
                method=method,
                runtype=runtype,
                energy_window=energy_window,
                rmsd_threshold=rmsd_threshold,
                reference_topo=reference_topo,
                job_scheduler_used=job_scheduler_used,
                HPC_partition=HPC_partition,
                scratch_dir=scratch_dir,
                max_time=max_time,
                restrict_metal_ligand_bonds=restrict_metal_ligand_bonds,
                MD_length_ps=MD_length_ps,
                tstep=tstep,
                dump=dump,
                temp=temp,
                shake=shake,
                hmass=hmass,
                activate_peregrine=activate_peregrine,
            )
            if job_scheduler_used == "slurm":
                submit_jobs += (
                    f"cd {molObj.Identifier}\nsbatch {molObj.Identifier}.sh\ncd ../\n"
                )
        with open(crest_file_directory / "submit_jobs.sh", "w") as f:
            f.write(submit_jobs)
            f.close()

    def WriteXTBInput(
        self,
        xtb_input_file_directory: str,
        xtb_binary_path: str | None = None,
        solvent_model: str | None = None,
        solvent: str | None = None,
        opt_tol: str | None = None,
        opt_cycles: int | None = None,
        xtb_method: str = "gxtb",
        fixed_atoms: list[int] | None = None,
        constrain_bonds: list[list[int, int, float]] | None = None,
        force_constant: float = 10.0,
        time_limit: float = 10000,
        optimise_geometry: bool = True,
        get_gradients: bool = False,
        use_temp_folder: bool = True,
        scratch_dir: str | None = None,
        chemenv_setup: str | None = None,
        HPC_partition: str | None = None,
        jobs_per_array: None | int = 10,
    ):
        os.makedirs(xtb_input_file_directory, exist_ok=True)

        submit_jobs_str = ""
        if jobs_per_array is not None:
            array_count = 0
            array_batch_count = 0
            array_job_file = None
            array_time_limit = int(round((time_limit * jobs_per_array) / 60, 0)) + 2
            array_time_limit = _GeneralHelper_MinutesToHHMMSS(array_time_limit)
        for molObj in self.MoleculesDict.values():
            xtb_py_str, xtb_sh_str = molObj.WriteXTBInput(
                xtb_binary_path=xtb_binary_path,
                solvent_model=solvent_model,
                solvent=solvent,
                opt_tol=opt_tol,
                opt_cycles=opt_cycles,
                xtb_method=xtb_method,
                fixed_atoms=fixed_atoms,
                constrain_bonds=constrain_bonds,
                force_constant=force_constant,
                time_limit=time_limit,
                optimise_geometry=optimise_geometry,
                get_gradients=get_gradients,
                use_temp_folder=use_temp_folder,
                scratch_dir=scratch_dir,
                chemenv_setup=chemenv_setup,
                HPC_partition=HPC_partition,
            )
            with open(xtb_input_file_directory / f"{molObj.Identifier}.py", "w") as f:
                f.write(xtb_py_str)
                f.close()
            with open(xtb_input_file_directory / f"{molObj.Identifier}.mol", "w") as f:
                f.write(molObj.WriteMolString())
                f.close()
            if jobs_per_array is None:
                with open(
                    xtb_input_file_directory / f"{molObj.Identifier}.sh", "w"
                ) as f:
                    f.write(xtb_sh_str)
                    f.close()
                submit_jobs_str += f"sbatch {molObj.Identifier}.sh\n"
            elif array_count == 0:
                array_job_file = xtb_sh_str
                array_job_file = array_job_file.replace(
                    _GeneralHelper_MinutesToHHMMSS(int(round(time_limit / 60, 0)) + 2),
                    array_time_limit,
                )
                # TODO: Change time limit
                array_count += 1
            elif array_count < jobs_per_array - 1:
                xtb_sh_str = xtb_sh_str.split("INPUT_DIR=$(pwd)")[1]
                array_job_file += f"\n{xtb_sh_str}"
                array_count += 1
            else:
                xtb_sh_str = xtb_sh_str.split("INPUT_DIR=$(pwd)")[1]
                array_job_file += f"\n{xtb_sh_str}"
                array_count = 0
                with open(
                    xtb_input_file_directory / f"array_batch_{array_batch_count}.sh",
                    "w",
                ) as f:
                    f.write(array_job_file)
                    f.close()
                array_job_file = ""
                array_batch_count += 1
                submit_jobs_str += f"sbatch array_batch_{array_batch_count}.sh\n"
        if array_count > 0:
            with open(
                xtb_input_file_directory / f"array_batch_{array_batch_count}.sh",
                "w",
            ) as f:
                f.write(array_job_file)
                f.close()
            submit_jobs_str += f"sbatch array_batch_{array_batch_count}.sh\n"
        with open(xtb_input_file_directory / "submit_jobs.sh", "w") as f:
            f.write(submit_jobs_str)
            f.close()

    # === Read comp chem output calculations ===

    @classmethod
    def ReadORCAOutput(
        cls,
        orca_file_directory: str,
        output_mol_file_directory: str,
        template_moleculeset: "MoleculeSet | None" = None,
    ) -> "MoleculeSet":

        dir_list = os.listdir(orca_file_directory)
        # Remove unnessicary files
        # Track files to .out files to read
        files_to_remove = []
        out_files = []
        remove_patterns = [r"slurm\-", r"atom(\d+)\.out", r"\.sh"]
        out_pattern = r"\.out"
        for file in dir_list:
            # Look for files to remove
            for pattern in remove_patterns:
                if re.search(pattern, file) is not None:
                    files_to_remove.append(file)
                elif "slurm-" in file:
                    files_to_remove.append(file)
            # Look for .out files to keep
            if (
                re.search(remove_patterns[1], file) is None
                and re.search(out_pattern, file) is not None
            ):
                out_files.append(file)
        for file in files_to_remove:
            try:
                os.remove(orca_file_directory / file)
            except FileNotFoundError:
                pass

        # Read ORCA output files
        instance = MoleculeSet()
        for out_file in sorted(out_files):
            if len(out_file.split(".")) != 2 and out_file.split(".")[-1] != "out":
                continue
            Identifier = str(out_file).split(".")[0]
            if template_moleculeset is None:
                template_molObj = None
            else:
                template_molObj = template_moleculeset.MoleculesDict[Identifier]
            molObj = Molecule.ReadORCA6Output(
                orca_file_directory / out_file,
                template_molObj=template_molObj,
            )
            instance.MoleculesDict[molObj.Identifier] = molObj
        # Construct Results DataFrame
        instance.ResultsDF = pd.DataFrame(
            {
                "Identifier": [identifier for identifier in instance.MoleculesDict],
                "Method": [
                    molObj.calculation_method
                    for molObj in instance.MoleculesDict.values()
                ],
                "Dispersion": [
                    molObj.dispersion for molObj in instance.MoleculesDict.values()
                ],
                "Basis set": [
                    molObj.basisset for molObj in instance.MoleculesDict.values()
                ],
                "Number of primitive basis functions": [
                    molObj.num_prim_basis_functions
                    for molObj in instance.MoleculesDict.values()
                ],
                "RAM used per CPU core (MB)": [
                    molObj.RAM_used for molObj in instance.MoleculesDict.values()
                ],
                "Number of CPU cores used": [
                    molObj.num_CPU_used for molObj in instance.MoleculesDict.values()
                ],
                "Charge": [
                    molObj.FormalCharge for molObj in instance.MoleculesDict.values()
                ],
                "Multiplicity": [
                    molObj.Multiplicity for molObj in instance.MoleculesDict.values()
                ],
                "Error Code": [
                    molObj.error_code for molObj in instance.MoleculesDict.values()
                ],
                "wallclock time taken (seconds)": [
                    molObj.wallclock_time_sec
                    for molObj in instance.MoleculesDict.values()
                ],
                "Electronic Energy (Eh)": [
                    molObj.electronic_energy
                    for molObj in instance.MoleculesDict.values()
                ],
                "Gibbs Free Energy (Eh)": [
                    molObj.gibbs_free_energy
                    for molObj in instance.MoleculesDict.values()
                ],
                "Enthalpy (Eh)": [
                    molObj.enthalpy for molObj in instance.MoleculesDict.values()
                ],
                "Entropy (Eh)": [
                    molObj.entropy for molObj in instance.MoleculesDict.values()
                ],
                "Spin Contaimination (<S**2>)": [
                    molObj.spin_contamination
                    for molObj in instance.MoleculesDict.values()
                ],
                "Vibrational Frequency 6 (cm-1)": [
                    (
                        None
                        if molObj.vibrational_frequencies is None
                        else (
                            molObj.vibrational_frequencies[5][1]
                            if len(molObj.vibrational_frequencies) == 6
                            else molObj.vibrational_frequencies[6][1]
                        )
                    )
                    for molObj in instance.MoleculesDict.values()
                ],
            }
        )
        instance.ResultsDF.to_csv(str(output_mol_file_directory) + ".csv")
        # Save molObj files as V3000 .mol files
        instance.WriteMolFileDirectory(output_mol_file_directory)
        return instance

    @classmethod
    def ReadPsi4Output(
        cls,
        psi4_file_directory: str,
        output_mol_file_directory: str,
        template_moleculeset: "MoleculeSet | None" = None,
    ) -> "MoleculeSet":
        dir_list = os.listdir(psi4_file_directory)
        out_list = [i for i in dir_list if i.split(".")[-1] == "out"]
        json_list = [i for i in dir_list if i.split(".")[-1] == "json"]
        id_list = [i.split(".")[0] for i in dir_list if i.split(".")[-1] == "py"]
        id_dict = {}
        for identifier in id_list:
            if (
                f"{identifier}.out" in out_list
                and f"{identifier}.meta.json" in json_list
            ):
                id_dict[identifier] = [f"{identifier}.out", f"{identifier}.meta.json"]
            elif (
                f"{identifier}.out" in out_list
                and f"{identifier}.meta.json" not in json_list
            ):
                id_dict[identifier] = [f"{identifier}.out", None]
            elif (
                f"{identifier}.out" not in out_list
                and f"{identifier}.meta.json" not in json_list
            ):
                id_dict[identifier] = [None, None]
        # Read Psi4 .out and .meta.json files
        instance = MoleculeSet()
        for identifier in id_dict:
            out_file_name = id_dict[identifier][0]
            json_file_name = id_dict[identifier][1]

            if template_moleculeset is None:
                template_molObj = None
            else:
                template_molObj = template_moleculeset.MoleculesDict[identifier]

            if out_file_name is not None and json_file_name is not None:
                molObj = Molecule.ReadPsi4Output(
                    psi4_file_directory,
                    out_file_name=out_file_name,
                    json_file_name=json_file_name,
                    template_molObj=template_molObj,
                )
            elif out_file_name is None and json_file_name is None:
                molObj = template_molObj
                molObj.DeleteCalculatedAttributes()
                molObj.error_code = "Did not run"
            if type(molObj) is dict:
                instance.MoleculesDict = instance.MoleculesDict | molObj
            else:
                instance.MoleculesDict[molObj.Identifier] = molObj
        # Read .py files in calse
        # Construct Results DataFrame
        instance.ResultsDF = pd.DataFrame(
            {
                "Identifier": [identifier for identifier in instance.MoleculesDict],
                "Method": [
                    molObj.calculation_method
                    for molObj in instance.MoleculesDict.values()
                ],
                "Dispersion": [
                    molObj.dispersion for molObj in instance.MoleculesDict.values()
                ],
                "Basis set": [
                    molObj.basisset for molObj in instance.MoleculesDict.values()
                ],
                "Number of primitive basis functions": [
                    molObj.num_prim_basis_functions
                    for molObj in instance.MoleculesDict.values()
                ],
                "RAM used (MB)": [
                    molObj.RAM_used for molObj in instance.MoleculesDict.values()
                ],
                "Number of CPU cores used": [
                    molObj.num_CPU_used for molObj in instance.MoleculesDict.values()
                ],
                "Charge": [
                    molObj.FormalCharge for molObj in instance.MoleculesDict.values()
                ],
                "Multiplicity": [
                    molObj.Multiplicity for molObj in instance.MoleculesDict.values()
                ],
                "Error Code": [
                    molObj.error_code for molObj in instance.MoleculesDict.values()
                ],
                "wallclock time taken (seconds)": [
                    molObj.wallclock_time_sec
                    for molObj in instance.MoleculesDict.values()
                ],
                "Number of Optimisation Steps": [
                    molObj.number_of_optimisation_steps
                    for molObj in instance.MoleculesDict.values()
                ],
                "Electronic Energy (Eh)": [
                    molObj.electronic_energy
                    for molObj in instance.MoleculesDict.values()
                ],
                "Gibbs Free Energy (Eh)": [
                    molObj.gibbs_free_energy
                    for molObj in instance.MoleculesDict.values()
                ],
                "Enthalpy (Eh)": [
                    molObj.enthalpy for molObj in instance.MoleculesDict.values()
                ],
                "Entropy (Eh)": [
                    molObj.entropy for molObj in instance.MoleculesDict.values()
                ],
                "Spin Contaimination (<S**2>)": [
                    molObj.spin_contamination
                    for molObj in instance.MoleculesDict.values()
                ],
                "Vibrational Frequency 6 (cm-1)": [
                    (
                        molObj.vibrational_frequencies[0]
                        if molObj.vibrational_frequencies is not None
                        else None
                    )
                    for molObj in instance.MoleculesDict.values()
                ],
            }
        )
        # Reassign rather than inplace=True: pandas 3.1 deprecates the inplace
        # keyword (PDEP-8) and will remove it, which would break this call.
        instance.ResultsDF = instance.ResultsDF.set_index("Identifier")
        instance.ResultsDF.to_csv(str(output_mol_file_directory) + ".csv")
        # Save molObj files as V3000 .mol files
        instance.WriteMolFileDirectory(output_mol_file_directory)
        return instance

    @classmethod
    def ReadPySCFOutput(
        cls,
        pyscf_file_directory: str,
        output_mol_file_directory: str,
        template_moleculeset: "MoleculeSet | None" = None,
    ) -> "MoleculeSet":
        instance = MoleculeSet()
        instance.ResultsDF = pd.DataFrame()
        identifiers = [
            i.split(".")[0]
            for i in os.listdir(pyscf_file_directory)
            if i.split(".")[-1] == "py"
        ]
        for identifier in identifiers:
            try:
                template_molObj = template_moleculeset.MoleculesDict[identifier]
                molObj = Molecule.ReadPySCFOutput(
                    pyscf_output_filepath=pyscf_file_directory,
                    log_file_name=f"{identifier}.log",
                    json_file_name=f"{identifier}.meta.json",
                    template_molObj=template_molObj,
                )
                instance.MoleculesDict[molObj.Identifier] = molObj
            except ValueError as exc:
                print(exc)
                molObj = deepcopy(template_molObj)
                molObj.DeleteCalculatedAttributes()
                molObj.error_code = exc
                continue
        instance.WriteMolFileDirectory(output_mol_file_directory)
        instance.ResultsDF = pd.DataFrame(
            {
                "Identifier": [identifier for identifier in instance.MoleculesDict],
                "Method": [
                    molObj.calculation_method
                    for molObj in instance.MoleculesDict.values()
                ],
                "Dispersion": [
                    molObj.dispersion for molObj in instance.MoleculesDict.values()
                ],
                "Basis set": [
                    molObj.basisset for molObj in instance.MoleculesDict.values()
                ],
                "Number of primitive basis functions": [
                    molObj.num_prim_basis_functions
                    for molObj in instance.MoleculesDict.values()
                ],
                "RAM used per CPU core (MB)": [
                    molObj.RAM_used for molObj in instance.MoleculesDict.values()
                ],
                "Number of CPU cores used": [
                    molObj.num_CPU_used for molObj in instance.MoleculesDict.values()
                ],
                "Charge": [
                    molObj.FormalCharge for molObj in instance.MoleculesDict.values()
                ],
                "Multiplicity": [
                    molObj.Multiplicity for molObj in instance.MoleculesDict.values()
                ],
                "Error Code": [
                    molObj.error_code for molObj in instance.MoleculesDict.values()
                ],
                "wallclock time taken (seconds)": [
                    molObj.wallclock_time_sec
                    for molObj in instance.MoleculesDict.values()
                ],
                "Electronic Energy (Eh)": [
                    molObj.electronic_energy
                    for molObj in instance.MoleculesDict.values()
                ],
                "Gibbs Free Energy (Eh)": [
                    molObj.gibbs_free_energy
                    for molObj in instance.MoleculesDict.values()
                ],
                "Enthalpy (Eh)": [
                    molObj.enthalpy for molObj in instance.MoleculesDict.values()
                ],
                "Entropy (Eh)": [
                    molObj.entropy for molObj in instance.MoleculesDict.values()
                ],
                "Spin Contaimination (<S**2>)": [
                    molObj.spin_contamination
                    for molObj in instance.MoleculesDict.values()
                ],
                "Vibrational Frequency 6 (cm-1)": [
                    (
                        None
                        if molObj.vibrational_frequencies is None
                        else (
                            molObj.vibrational_frequencies[5][1]
                            if len(molObj.vibrational_frequencies) == 6
                            else molObj.vibrational_frequencies[6][1]
                        )
                    )
                    for molObj in instance.MoleculesDict.values()
                ],
            }
        )
        instance.ResultsDF.to_csv(str(output_mol_file_directory) + ".csv")
        return instance

    @classmethod
    def ReadCRESTOutput(
        cls,
        crest_file_directory: str,
        output_mol_file_directory: str,
        template_moleculeset: "MoleculeSet | None" = None,
    ):
        instance = MoleculeSet()
        instance.ResultsDF = pd.DataFrame()
        dir_list = [
            i for i in os.listdir(crest_file_directory) if len(i.split(".")) == 1
        ]
        for identifier in dir_list:
            file_list = os.listdir(crest_file_directory / identifier)
            if (
                "crest_conformers.xyz" in file_list
                and os.path.getsize(
                    f"{crest_file_directory}/{identifier}/crest_conformers.xyz"
                )
                != 0
            ):
                for molObj in Molecule.ReadCRESTOutput(
                    xyz_file=f"{crest_file_directory}/{identifier}/crest_conformers.xyz",
                    template_molObj=template_moleculeset.MoleculesDict[identifier],
                ):
                    instance.MoleculesDict[molObj.Identifier] = molObj
                # Read CREST.out file to check how long calculation took
                with open(
                    f"{crest_file_directory}/{identifier}/{identifier}.out", "r"
                ) as f:
                    out_file = f.read()
                    f.close()
                if " CREST terminated normally." in out_file:
                    time = (
                        out_file.split(" * wall-time:")[1].split("sec\n")[0].split(",")
                    )
                    instance.ResultsDF.loc[
                        identifier, "wallclock time taken (seconds)"
                    ] = (
                        (float(time[0].replace("d", "")) * 24 * 60 * 60)
                        + (float(time[1].replace("h", "")) * 60 * 60)
                        + (float(time[2].replace("min", "")) * 60)
                        + (float(time[3]))
                    )
            else:
                # Read CREST.out file to find cause of failure
                with open(
                    f"{crest_file_directory}/{identifier}/{identifier}.out", "r"
                ) as f:
                    out_file = f.read()
                    f.close()
                if "Automatic MD restart failed" in out_file:
                    instance.ResultsDF.loc[identifier, "Error Code"] = (
                        "MTD could not converge"
                    )
                else:
                    instance.ResultsDF.loc[identifier, "Error Code"] = "Unknown error"
        instance.WriteMolFileDirectory(output_mol_file_directory)
        instance.ResultsDF.to_csv(f"{output_mol_file_directory}.csv")
        return instance

    @classmethod
    def ReadCRESTOutput_v2(
        cls,
        crest_file_directory: str,
        output_mol_file_directory: str | None = None,
        output_mol_file_directory_zipped: str | None = None,
        template_moleculeset: "MoleculeSet | None" = None,
    ) -> "MoleculeSet":
        instance = MoleculeSet()
        dir_list = [
            i for i in os.listdir(crest_file_directory) if len(i.split(".")) == 1
        ]
        for dir in dir_list:
            crest_contents = os.listdir(crest_file_directory / dir)
            # Processing MD simulation samples
            if "sampled_conformers" in crest_contents:
                sampled_confs = MoleculeSet.ReadXYZFileDirectory(
                    xyz_directory_path=f"{crest_file_directory}/{dir}/sampled_conformers",
                    template_Molecule=template_moleculeset.MoleculesDict[dir],
                )
                instance.AddMolecule(sampled_confs)
            # Processing CREST conformer search
        if template_moleculeset is not None:
            instance.AddMolecule(template_moleculeset)
        if output_mol_file_directory is not None:
            instance.WriteMolFileDirectory(output_mol_file_directory)
        elif output_mol_file_directory_zipped is not None:
            instance.WriteMolFileDirectory(output_mol_file_directory_zipped)
            shutil.make_archive(
                output_mol_file_directory_zipped,
                "zip",
                output_mol_file_directory_zipped,
            )
            shutil.rmtree(output_mol_file_directory_zipped)
        else:
            raise ValueError("Need to specify output file directory for CREST results")
        return instance

    # === Execute a workflow of some kind ===

    def OptimiseGeometry_xTB_bin(
        self,
        xtb_binary_path: str | None = None,
        solvent_model: str | None = None,
        solvent: str | None = None,
        opt_tol: str | None = None,
        opt_cycles: int | None = None,
        xtb_method: str = "gxtb",
        fixed_atoms: list[int] | None = None,
        time_limit: float = 100,
        optimise_geometry: bool = True,
        get_gradients: bool = False,
        CPU_count: int | None = None,
    ):
        if xtb_binary_path is None:
            xtb_binary_path = _xTBHelper_FindBinary()

        os.environ.setdefault("OMP_NUM_THREADS", "1")
        items = [
            (
                molObj.Identifier,
                molObj,
                xtb_binary_path,
                solvent_model,
                solvent,
                opt_tol,
                opt_cycles,
                xtb_method,
                fixed_atoms,
                time_limit,
                optimise_geometry,
                get_gradients,
            )
            for molObj in list(self.MoleculesDict.values())
        ]
        if CPU_count is not None:
            max_workers = CPU_count
        else:
            max_workers = max(1, int(os.cpu_count() - 2))

        results = {}
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_xTBBinHelper_OptimiseOne, item): item[0]
                for item in items
            }
            for future in as_completed(futures):
                Identifier = futures[future]
                Identifier, updated_molObj, tb = future.result()
                if tb:
                    print(f"{Identifier} failed:\n{tb}")
                else:
                    results[Identifier] = updated_molObj
        self.MoleculesDict.update(results)

    def OptimiseGeometry_MACE(self, n_workers=None):
        n_workers = n_workers or os.cpu_count() - 2
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            n_workers, mp_context=ctx, initializer=_MACEHelper_InitWorker
        ) as pool:
            for key, molObj in pool.map(
                _MACEHelper_OptimiseOne, self.MoleculesDict.items()
            ):
                self.MoleculesDict[key] = molObj

    def MACE(self, solvent_correction: str | None = None):
        for molObj in self.MoleculesDict.values():
            molObj.SinglePoint_MACE(solvent_correction=solvent_correction)

    def SolvateAndOptimiseMetalCentre(
        self,
        BondLengthDict: dict,
        metal_atomic_symbol: str,
        max_coor_num: int,
        ExcludeAtomSMARTS: dict[str, list[int]] | None = None,
        solvent_smiles: str = "O",
        solvent_bonding_atom_smarts: str = "[OH2:1]",
        solvent_bonding_atom_smarts_idx: int = 1,
        solvent_metal_bond_length: float = 1,
        metal_coor_num: int = 8,
        cycles: int = 2,
        xtb_method: str = "gxtb",
        mol_file_directory: str | None = None,
        n_workers: int | None = None,
        xtb_binary_path: str | None = None,
    ):
        if mol_file_directory is not None:
            os.makedirs(mol_file_directory, exist_ok=True)

        kwargs = dict(
            BondLengthDict=BondLengthDict,
            metal_atomic_symbol=metal_atomic_symbol,
            max_coor_num=max_coor_num,
            ExcludeAtomSMARTS=ExcludeAtomSMARTS,
            solvent_smiles=solvent_smiles,
            solvent_bonding_atom_smarts=solvent_bonding_atom_smarts,
            solvent_bonding_atom_smarts_idx=solvent_bonding_atom_smarts_idx,
            solvent_metal_bond_length=solvent_metal_bond_length,
            metal_coor_num=metal_coor_num,
            cycles=cycles,
            xtb_method=xtb_method,
            xtb_binary_path=xtb_binary_path,
        )

        if n_workers is None:
            n_workers = max(
                1, (os.cpu_count() - 2 or 1) - 1
            )  # leave one core free for the system

        failed = {}
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {
                pool.submit(_solvate_worker, key, molObj, kwargs): key
                for key, molObj in self.MoleculesDict.items()
            }
            for fut in as_completed(futures):
                key = futures[fut]
                try:
                    _, molObj = fut.result()
                except Exception as e:
                    failed[key] = e
                    print(f"[{key}] failed: {e!r}")
                    continue

                self.MoleculesDict[key] = molObj

                if mol_file_directory is not None:
                    path = os.path.join(mol_file_directory, f"{molObj.Identifier}.mol")
                    with open(path, "w") as f:
                        f.write(molObj.WriteMolString())

        return failed

    def GetSmallestMolecule(self) -> Molecule:
        return min(
            [[molObj.MolecularMass, molObj] for molObj in self.MoleculesDict.values()],
            key=lambda x: x[0],
        )[1]

    def GetSmallestXMolecules(self, X: int) -> "MoleculeSet":
        small_molObjs = sorted(
            [[molObj.MolecularMass, molObj] for molObj in self.MoleculesDict.values()],
            key=lambda x: x[0],
        )[:X]
        instance = MoleculeSet()
        instance.MoleculesDict = {item[1].Identifier: item[1] for item in small_molObjs}
        return instance

    def CalculateRMSD(self, other: "MoleculeSet") -> pd.DataFrame:
        """
        Calculate the RMSD between two MoleculeSets.

        Args:
            other (MoleculeSet): Another MoleculeSet to compare with.

        Returns:
            float: The RMSD value between the two MoleculeSets.
        """
        if set(self.MoleculesDict.keys()) != set(other.MoleculesDict.keys()):
            raise ValueError(
                "MoleculeSets must have the same identifiers for RMSD calculation."
            )
        rmsd_values = []
        identifiers = sorted(self.MoleculesDict.keys())
        for identifier in identifiers:
            mol1 = self.MoleculesDict[identifier]
            mol2 = other.MoleculesDict[identifier]
            rmsd_values.append(mol1.CalculateRMSD(mol2))
        RMSD_df = pd.DataFrame(
            data={
                "Identifier": identifiers,
                "RMSD (A)": rmsd_values,
            }
        )
        # No inplace=True here either (deprecated in pandas 3.1, PDEP-8).
        return RMSD_df.set_index("Identifier")

    def AssignBonds(self):
        self.WriteXYZFileDirectory(f"{str(Path(__file__).parent)}/temp_XYZ_files")
        for molObj in self.MoleculesDict.values():
            identifier = molObj.Identifier
            formal_charge = molObj.FormalCharge
            multiplicity = molObj.Multiplicity
            with open(
                Path(__file__).parent / "temp_XYZ_files" / f"{identifier}.xyz", "r"
            ) as f:
                xyz_string = f.read()
                f.close()
            new_molObj = Molecule.ReadXYZFile(
                xyz_string=f"{str(Path(__file__).parent)}/temp_XYZ_files/{identifier}.xyz",
                identifier=identifier,
                charge=formal_charge,
                multiplicity=multiplicity,
            )
            self.MoleculesDict[identifier] = new_molObj

    def ReturnInvalidMolecules(self):
        invalid_molecules = []
        # Remove Complexes with np.nan values
        for molObj in self.MoleculesDict.values():
            for atomObj in molObj.AtomsList:
                if True == bool(np.isnan(atomObj.Coordinates[0])):
                    invalid_molecules.append(molObj)
                    break
        return invalid_molecules

    def RMSDClusterAndSelect(self) -> "MoleculeSet":
        RMSD_matrix = np.zeros((len(self.MoleculesDict), len(self.MoleculesDict)))
        molecules_list = list(self.MoleculesDict.values())
        for idx1, molObj1 in enumerate(molecules_list):
            for idx2, molObj2 in enumerate(molecules_list[idx1 + 1 :]):
                RMSD = molObj1.CalculateRMSD(molObj2)
                RMSD_matrix[idx1][idx2 + idx1 + 1] = RMSD
                RMSD_matrix[idx2 + idx1 + 1][idx1] = RMSD
        res = kmedoids.fasterpam(RMSD_matrix, 5)
        kmedoids_molObj_set = MoleculeSet()
        for idx in res.medoids:
            molObj = molecules_list[idx]
            kmedoids_molObj_set.MoleculesDict[molObj.Identifier] = molObj
        return kmedoids_molObj_set

    def RattleAtomCoordinates(
        self,
        sigma: float,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        max_displacement: float = 3.0,
        max_workers: int | None = None,
        chunksize: int | None = None,
    ):
        # Written by Claude Opus 5.5, function is untested
        keys = list(self.MoleculesDict.keys())
        n_total = len(keys)
        if n_total == 0:
            return

        # One independent random stream per molecule; same seed gives the same result for any max_workers
        if rng is not None:
            root_seq = np.random.SeedSequence(int(rng.integers(2**63)))
        else:
            root_seq = np.random.SeedSequence(seed)
        child_seqs = root_seq.spawn(n_total)

        if max_workers is None:
            try:
                max_workers = len(os.sched_getaffinity(0))
            except AttributeError:  # not available on macOS
                max_workers = max(1, os.cpu_count() - 2)

        args = [
            (
                key,
                np.array(
                    [a.Coordinates for a in self.MoleculesDict[key].AtomsList],
                    dtype=float,
                ),
                sigma,
                max_displacement,
                child_seq,
            )
            for key, child_seq in zip(keys, child_seqs)
        ]

        if max_workers == 1 or n_total < 2 * max_workers:
            results = map(_GeneralHelper_RattleCoordinates, args)
            for key, new_coords in results:
                for atomObj, xyz in zip(self.MoleculesDict[key].AtomsList, new_coords):
                    atomObj.Coordinates = xyz
            return

        chunksize = chunksize or max(1, n_total // (max_workers * 4))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for key, new_coords in executor.map(
                _GeneralHelper_RattleCoordinates, args, chunksize=chunksize
            ):
                for atomObj, xyz in zip(self.MoleculesDict[key].AtomsList, new_coords):
                    atomObj.Coordinates = xyz

    def CalculateSOAPDescriptors(
        self,
        RadiusCutOff: float = 5.0,
        NumRadialBasisFunctions: int = 8,
        MaxDegreeSphericalHarm: int = 6,
        AtomicSymbols: list[str] | None = None,
        IndivdualAtomsOnly: str | list[str] | None = None,
        periodic: bool = False,
        soap_guard_radius: None | float = 100.0,
        filter_failed_calc_soap_des: bool = True,
    ):
        idx = 0
        if AtomicSymbols is None:
            # DScribe rejects species=None. Use every element in the set (not
            # per molecule, as Molecule.GetSOAPDescriptors would) because one
            # shared SOAP object must give all molecules equal-length vectors.
            AtomicSymbols = sorted(
                {
                    atomObj.AtomicSymbol
                    for molObj in self.MoleculesDict.values()
                    for atomObj in molObj.AtomsList
                }
            )
        soap = SOAP(
            species=AtomicSymbols,
            r_cut=RadiusCutOff,
            n_max=NumRadialBasisFunctions,
            l_max=MaxDegreeSphericalHarm,
            periodic=periodic,
        )
        molObjs_to_remove = []
        for molObj in self.MoleculesDict.values():
            idx += 1
            if (
                soap_guard_radius is not None
                and molObj.GetMoleculeRadius() > soap_guard_radius
            ):
                molObjs_to_remove.append(molObj)
                continue
            molObj.GetSOAPDescriptors(
                RadiusCutOff=RadiusCutOff,
                NumRadialBasisFunctions=NumRadialBasisFunctions,
                MaxDegreeSphericalHarm=MaxDegreeSphericalHarm,
                AtomicSymbols=AtomicSymbols,
                IndivdualAtomsOnly=IndivdualAtomsOnly,
                periodic=periodic,
                soap=soap,
            )
        if filter_failed_calc_soap_des == True:
            self.RemoveMolecule(molObjs_to_remove)

    def BatchMolecules(
        self,
        molecule_directory: str,
        molecule_projection: pd.DataFrame,
    ):
        pass
