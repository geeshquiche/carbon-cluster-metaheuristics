# Python script for only PSO algorithm for Carbon Cluster management.


import numpy as np
import os
from tqdm import tqdm
from pyscf import gto,scf

# import the pymatgen.core Molecule object
import pymatgen.core as pmg
from pymatgen.core.structure import Molecule




def objective_function(pmg_molecule): 

    '''

    Segment ideally should take in a molecule that is stored in the pmg 'Molecule' object and convert it to the moldecule format that is used in PySCF (called gto.Mole)

    '''
    ##DFT part

    # Convert pymatgen molecule to PySCF molecule format
    atom_coords = pmg_molecule.cart_coords
    atom_symbols = pmg_molecule.species

    # Create atom strings for PySCF
    atoms = [f"{symbol} {coords[0]} {coords[1]} {coords[2]}" for symbol, coords in zip(atom_symbols, atom_coords)]

    # Join the atom strings into the format PySCF expects (";".join(atoms))
    mol_str = "; ".join(atoms)

    # Define the molecule in PySCF
    mol = gto.Mole()
    mol.atom = mol_str

    # Set basis set
    mol.basis = 'cc-pVDZ'  # Choose a basis set:  
    #From what i can tell online cc-pVDZ seems like a good choice for accurate calcualtions for geometric energy property calculations
    mol.verbose = 0  # Amount of verbal detail in the output???
    mol.build()  # Build the molecule

    #Calculate DFT (Kohn - Sham DFT)
    dft = scf.RKS(mol)
    dft.xc = 'PBE' #sets the "exchange correlation functional apparently"
    energy = dft.kernel() # Perform the calcualtion itself

    return(energy)

    ##DFT part





