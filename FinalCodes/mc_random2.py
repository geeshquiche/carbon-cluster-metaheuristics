"""
Metropolis Monte Carlo for carbon-cluster structure search (canonical MC).

This is the Monte Carlo optimiser used in the thesis (Chapter 4). It:
  1. samples an initial n-atom carbon cluster (circle sampling + minimum-distance
     proximity check),
  2. at each step proposes a small random displacement of the atoms, scores the
     trial geometry with a B3LYP DFT total-energy calculation (PySCF), and
     accepts/rejects it with the Metropolis criterion  P = exp(-dE / T)  so that
     uphill (higher-energy) moves are sometimes accepted to escape local minima,
  3. records the energy history and writes the best geometry to an .xyz file.

Run:  python mc_random2.py
Requires: numpy, pyscf, pymatgen, ase, rdkit, tqdm.

NOTE (kept as-is from the original research code): this file contains a few
functions defined more than once (e.g. two `metropolis_monte_carlo` variants and
repeated helpers) from iterative development -- in Python the LAST definition is
the one that runs. Left unchanged to preserve the exact behaviour used to
produce the thesis results; see the README for which entry point was used.
"""

import numpy as np
from pyscf import gto, scf, dft
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Geometry import Point3D

import numpy as np
from pyscf import gto, scf, dft

import numpy as np
from pymatgen.core import Molecule
from pymatgen.io.ase import AseAtomsAdaptor
from ase.visualize import view
from pymatgen.core import Molecule

def write_xyz_file(data, energy, filename):
  """
  This function writes a list of atomic data to a .xyz file with four columns.

  Args:
      data: A list of tuples, where each tuple represents an atom (element, x, y, z).
      filename: The name of the output .xyz file (string).
  """
  with open(filename, 'w') as f:
    # Write the number of atoms
    f.write(str(len(data)) + '\n')

    # Optional comment line (uncomment if desired)
    f.write('SCF energy: {} \n'.format(energy))

    # Write each atom data with four columns
    for element, x, y, z in data:
      f.write(f"{element} {x:.10f} {y:.10f} {z:.10f}\n")

def generate_random_points_in_circle(center, radius, num_points, min_distance):
  """
  This function generates a specified number of random points within a circle,
  ensuring a minimum distance between points.

  Args:
      center: A tuple representing the center coordinates (x, y) of the circle.
      radius: The radius of the circle.
      num_points: The number of random points to generate.
      min_distance: The minimum allowed distance between generated points.

  Returns:
      A numpy array of shape (num_points, 2) containing the random points.
  """

  # Initialize an empty list to store valid points
  valid_points = []

  # Loop until the desired number of valid points is generated
  while len(valid_points) < num_points:
    # Generate random angles and distances as before
    theta = np.random.rand(num_points) * 2 * np.pi
    r = np.random.rand(num_points) * radius

    # Convert polar coordinates to cartesian coordinates
    x = r * np.cos(theta) + center[0]
    y = r * np.sin(theta) + center[1]
    candidate_points = np.array([x, y]).T  # Combine coordinates

    # Check if any candidate point is too close to existing valid points
    valid = True
    for valid_point in valid_points:
      # Calculate distances between candidate points and existing points
      distances = np.linalg.norm(candidate_points - valid_point, axis=1)
      if np.min(distances) < min_distance:
        valid = False
        break  # Exit inner loop if a close point is found

    # If all candidate points are valid, add them to the list
    if valid:
      valid_points.extend(candidate_points.tolist())

  # Return the generated points after ensuring minimum distance
  return np.array(valid_points)

def transform_data(data):
  """
  This function transforms a list of NumPy arrays into a list of tuples with an added third column.

  Args:
      data: A list of NumPy arrays, where each array represents a row of data.

  Returns:
      A list of tuples, where each tuple has the same elements as the corresponding NumPy array
      with an additional third element of value 0.
  """
  return [(row[0], float(row[1]), float(row[2]), 0) for row in data]

def generate_atomic_coordinates(center, radius, num_points, element, min_distance):
  """
  This function generates atomic coordinates within a circle and adds an element symbol.

  Args:
      center: A tuple representing the center coordinates (x, y) of the circle.
      radius: The radius of the circle.
      num_points: The number of random points to generate.
      element: The element symbol (e.g., 'H', 'C', 'O')

  Returns:
      A numpy array of shape (num_points, 4) containing atomic coordinates and element.
  """
  coordinates = generate_random_points_in_circle(center, radius, num_points, min_distance)

  # Fix for dimension mismatch: Repeat element symbol for each coordinate
  element_repeated = np.repeat(element, num_points)

  # Now the dimensions for concatenation match
  atomic_coordinates = np.column_stack((element_repeated, coordinates))

  return atomic_coordinates

def run_b3lyp_calculation(atomic_coordinates):
  """
  This function performs a B3LYP calculation using PySCF with the provided coordinates.

  Args:
      atomic_coordinates: A numpy array of shape (num_atoms, 4) containing atomic coordinates and element.

  Prints the coordinates before the calculation.
  """
  # Convert coordinates to PySCF format

  mol = gto.Mole()
  mol.atom=list(transform_data(atomic_coordinates))
  mol.unit = 'B'
  mol.basis = {'C': "sto-3g"}
  mol.build()
  
  # Perform B3LYP calculation (uncomment to run the calculation)
  mf_hf = dft.RKS(mol)
  mf_hf.xc="b3lyp"
  mf_hf = mf_hf.newton()

  return mf_hf.kernel()


def ProximityCheck(coordinates, min_distance=1):
    # Assume coordinates is a numpy array where the first column is the element symbol
    # and the next columns are x, y, z coordinates.
    num_atoms = coordinates.shape[0]
    for i in range(num_atoms):
        for j in range(i + 1, num_atoms):  # Only need to check each pair once
            point_array = coordinates[i, 1:].astype(float)  # Convert coordinates to float
            other_point_array = coordinates[j, 1:].astype(float)
            distance = np.linalg.norm(point_array - other_point_array)
            if distance < min_distance:
                return False
    return True

def metropolis_monte_carlo(atomic_coordinates, num_steps, temperature, get_energy, dx, min_distance=1):
    best_coordinates = atomic_coordinates.copy()  # Copy for tracking best state
    best_energy = get_energy(best_coordinates)  # Initial energy

    for _ in range(num_steps):
        # Generate displacements only for x, y (2D), not z
        displacements = np.random.uniform(low=-dx, high=dx, size=(atomic_coordinates.shape[0], 2))

        # Apply displacements to a copy of the best_coordinates excluding the element symbols
        # Here, assuming we're working in 2D, so no z-coordinate adjustments
        trial_coordinates_numeric = best_coordinates[:, 1:].astype(float) + displacements
        # Ensure to handle the case when there's a z-coordinate or not
        if trial_coordinates_numeric.shape[1] == 2:  # If only x and y
            trial_coordinates = np.hstack((best_coordinates[:, :1], trial_coordinates_numeric))
        else:  # If there's also z, which seems not to be the case based on your context
            trial_coordinates = np.hstack((best_coordinates[:, :1], trial_coordinates_numeric, np.zeros((trial_coordinates_numeric.shape[0], 1))))

        if ProximityCheck(trial_coordinates, min_distance):
            trial_coordinates_for_energy = np.column_stack((trial_coordinates[:, 0], trial_coordinates_numeric))

            trial_energy = get_energy(trial_coordinates_for_energy)

            delta_energy = trial_energy - best_energy
            acceptance_prob = np.exp(-delta_energy / temperature)

            if np.random.rand() < acceptance_prob:
                best_coordinates = trial_coordinates_for_energy.copy()
                best_energy = trial_energy

    return best_coordinates, best_energy

'''



def metropolis_monte_carlo(atomic_coordinates, num_steps, temperature, get_energy, dx):
  """
  This function performs a Metropolis Monte Carlo simulation for energy minimization.

  Args:
      atomic_coordinates: A numpy array of shape (num_atoms, 4) containing atomic coordinates and element.
      num_steps: The number of Monte Carlo steps.
      temperature: The temperature parameter for the simulation (controls acceptance rate).
      get_energy: A function that takes atomic coordinates and returns the energy.
      dx: Parameter to define the length of the perturbation. It ranges from (-0.5,0.5)

  Returns:
      A tuple containing the optimized atomic coordinates and the corresponding energy.
  """
  best_coordinates = atomic_coordinates.copy()  # Copy for tracking best state
  best_energy = get_energy(best_coordinates)  # Initial energy

  for _ in range(num_steps):
    displacements = np.random.uniform(low=-dx, high=dx, size=3)  # Adjust shape
    new_atom=list(transform_data(atomic_coordinates))
    trial_coordinates=add_to_indices(new_atom, displacements)

    # Calculate the energy of the trial configuration
    trial_energy = get_energy(trial_coordinates)

    # Metropolis acceptance criterion
    delta_energy = trial_energy - best_energy
    acceptance_prob = np.exp(-delta_energy / temperature)

    # Accept or reject the trial configuration
    if np.random.rand() < acceptance_prob:
      best_coordinates = trial_coordinates.copy()
      best_energy = trial_energy

  return best_coordinates, best_energy

'''

def add_to_indices(data, value):
  """
  This function adds a value to indices 1, 2, and 3 of each tuple in a list.

  Args:
      data: A list containing tuples.
      value: The value to be added to the specified indices.

  Returns:
      A new list containing modified tuples.
  """
  dx,dy,dz=value
  return [(element[0], element[1] + dx, element[2] + dy, element[3]) for element in data]

def convert_to_pymatgen_molecule(optimized_coordinates_with_z):
    elements = [atom[0] for atom in optimized_coordinates_with_z]  # Element symbols
    positions = [atom[1:] for atom in optimized_coordinates_with_z]  # x, y, z coordinates as floats
    molecule = Molecule(elements, positions)
    return molecule

  


# Assume all necessary functions are defined above this point
# (e.g., generate_atomic_coordinates, run_b3lyp_calculation, metropolis_monte_carlo, write_xyz_file)

# Set up your simulation parameters and generate initial atomic coordinates
center = (0, 0)
radius = 5
num_points = 3
element = 'C'
min_distance = 1  #the van der waal's radius of carbon is 1.7

atomic_coordinates = generate_atomic_coordinates(center, radius, num_points, element, min_distance)
energy = run_b3lyp_calculation(atomic_coordinates)

# Monte Carlo Optimization
num_steps = 100
temperature = 0.75

# Perform Monte Carlo optimization
optimized_coordinates, optimized_energy = metropolis_monte_carlo(atomic_coordinates, num_steps, temperature, run_b3lyp_calculation, 0.15)

# Ensure all coordinates include a z-component, even if it's zero
# This replaces the need for separate checks and manipulations for z-coordinates
if optimized_coordinates.shape[1] == 3:  # Only x, y provided
    z_column = np.zeros((optimized_coordinates.shape[0], 1))
    optimized_coordinates_with_z = np.hstack((optimized_coordinates, z_column))
else:
    optimized_coordinates_with_z = optimized_coordinates

# Convert the 3D optimized coordinates into a pymatgen Molecule for further use
molecule = convert_to_pymatgen_molecule(optimized_coordinates_with_z)

print (optimized_coordinates_with_z)


def get_optimized_molecule():
    # Your existing script logic here
    # End with returning the ASE atoms object:
    return AseAtomsAdaptor.get_atoms(molecule)

# Convert pymatgen Molecule to ASE Atoms for visualization
ase_atoms = AseAtomsAdaptor.get_atoms(molecule)
view(ase_atoms, viewer="x3d")

# Visualization in a Jupyter notebook


def print_distance_matrix(molecule):
    """
    Prints the distance matrix for all atoms in a pymatgen Molecule object.

    Args:
        molecule (Molecule): A pymatgen Molecule object.
    """
    num_atoms = molecule.num_sites
    print("Distance Matrix:")
    distance_matrix = [[0.0 for _ in range(num_atoms)] for _ in range(num_atoms)]
    
    for i in range(num_atoms):
        for j in range(i + 1, num_atoms):
            distance = molecule.get_distance(i, j)
            distance_matrix[i][j] = distance
            distance_matrix[j][i] = distance  # Symmetric matrix

    # Print the distance matrix
    for row in distance_matrix:
        print(["{:.3f}".format(x) for x in row])

# Example atom data
        
'''


atom_data = [
    ['C', '-0.2596117465580024', '-0.6321971477275684', '0.0'],
    ['C', '1.8105222759373385', '-1.803783734484827', '0.0'],
    ['C', '0.30262834905988484', '2.065412376395163', '0.0']
    ]
'''

def create_molecule(atom_data):
    """
    Create a Molecule object from a list of atom data, where each atom's data includes
    the element symbol and coordinates as strings.

    Args:
        atom_data (list of lists): Nested list with each sublist containing an element
                                   symbol followed by its x, y, z coordinates as strings.

    Returns:
        Molecule: A pymatgen Molecule object with properly typed coordinates.
    """
    species = [atom[0] for atom in atom_data]  # Extract atom types
    # Convert string coordinates to floats and create the Molecule
    coords = [[float(x) for x in atom[1:]] for atom in atom_data]
    return Molecule(species, coords)

# Create molecule and print distance matrix
#molecule = create_molecule(atom_data)
#print_distance_matrix(molecule)


#view(ase_atoms, viewer="x3d")

# Formatting and writing the optimized coordinates to an XYZ file
# This is now directly based on optimized_coordinates_with_z to ensure consistency





#reformatted_coordinates = [(atom[0],) + tuple(atom[1:]) for atom in optimized_coordinates_with_z]
#write_xyz_file(reformatted_coordinates, optimized_energy, "result.xyz")




'''

#def ProximityCheck(trialcoords, min_distance = 1):
  valid = True
  for valid_point in trialcoords:
    # Calculate distances between candidate points and existing points
    distances = np.linalg.norm(trialcoords - valid_point, axis=1)
    if np.min(distances) < min_distance:
      valid = False
      break  # Exit inner loop if a close point is found
  return valid


def ProximityCheck(coordinates, min_distance=1):
  for i, point in enumerate(coordinates):
      # Convert only the numeric parts (x, y, z coordinates) to a NumPy array
      point_array = np.array(point[1:], dtype=float)
      for j, other_point in enumerate(coordinates):
          if i != j:
              # Similarly, convert only the numeric parts of other_point
              other_point_array = np.array(other_point[1:], dtype=float)
              distance = np.linalg.norm(point_array - other_point_array)
              if distance < min_distance:
                  return False
  return True
'''

'''

def convert_to_pymatgen_molecule(optimized_coordinates):
    """
    Convert optimized atomic coordinates to a pymatgen Molecule object.
    
    Args:
        optimized_coordinates (list of tuples): Optimized coordinates with each tuple
        containing an element symbol followed by its x, y, z coordinates.

    Returns:
        pymatgen.core.structure.Molecule: A pymatgen Molecule object.
    """
    elements = [atom[0] for atom in optimized_coordinates]  # Extract element symbols.
    positions = [[float(coord) for coord in atom[1:]] for atom in optimized_coordinates]  # Ensure coordinates are floats.

    # Create and return the Molecule object.
    molecule = Molecule(elements, positions)
    return molecule

'''

'''
Proxim = False      #variable to see if the new trial coordinates are too close or well spaces enough from other atoms in the molecule.

while (Proxim == False):
  displacements = np.random.uniform(low=-dx, high=dx, size=3)  # Adjust shape
  new_atom=list(transform_data(atomic_coordinates))
  trial_coordinates=add_to_indices(new_atom, displacements)
  Proxim = ProximityCheck(trial_coordinates)

'''