import random
import numpy as np
from pyscf import gto, scf, dft

import numpy as np

def sum_displacements(A, B):
    """
    This function sums matrix A with matrix B, adding 
    A to the second and third columns of B.

    Args:
        A: A numpy array representing matrix A.
        B: A numpy array representing matrix B.

    Returns:
        A numpy array representing the sum of A and B.
    """
    # Check if matrices have compatible shapes
    if A.shape[0] != B.shape[0]:
        raise ValueError("Matrices must have the same number of rows.")

    # Convert B to a float array for numeric operations if not already
    B_numeric = np.array(B[:, 1:], dtype=np.float64)

    # Add A to the numeric part of B
    C_numeric = A + B_numeric

    # Combine the original first column (atomic symbols) with the new numeric data
    C = np.column_stack((B[:, 0], C_numeric))

    return C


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
  mol.basis = {'C': "def2-svp"}
  mol.build()
  
  # Perform B3LYP calculation (uncomment to run the calculation)
  mf_hf = dft.RKS(mol)
  mf_hf.xc="b3lyp"
  mf_hf = mf_hf.newton()

  return mf_hf.kernel()


def metropolis_monte_carlo(atomic_coordinates, num_steps, temperature, get_energy, dx):
    best_coordinates = atomic_coordinates.copy()  # Copy for tracking best state
    best_energy = run_b3lyp_calculation(best_coordinates)  # Initial energy
    energy_history = [best_energy]  # List to store energy values at each step

    print("MC initial energy:", best_energy)

    for step in range(num_steps):
        print("Iteration_{}:".format(step + 1))
        # Create displacements for X and Y. 
        displacements = np.random.uniform(low=-dx, high=dx, size=atomic_coordinates.shape[:2])
        new_coordinates = sum_displacements(displacements[:, :2], best_coordinates.copy())
        
        # Calculate the energy of the trial configuration
        trial_energy = run_b3lyp_calculation(new_coordinates)
        energy_history.append(trial_energy)  # Store energy

        # Metropolis acceptance criterion
        delta_energy = trial_energy - best_energy
        acceptance_prob = np.exp(-delta_energy / temperature)

        # Accept or reject the trial configuration
        if np.random.rand() < acceptance_prob:
            best_coordinates = new_coordinates.copy()
            best_energy = trial_energy

        # Write to XYZ file periodically or at the end
        if (step + 1) % 10 == 0 or step == num_steps - 1:
            write_xyz_file(transform_data(best_coordinates), best_energy, f"mol_{step + 1}.xyz")

    print(f"After {num_steps} iterations the MC search has finished")
    # At the end of the metropolis_monte_carlo function:
    write_xyz_file(transform_data(best_coordinates), best_energy, "final.xyz")

    return energy_history  # Return the energy history for further use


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
      
def generate_points(radius, num_points, min_neighbor_distance):
  """
  Generates a set of uniformly distributed points within a circle, ensuring
  a minimum distance between each point.

  Args:
      radius: The radius of the circle.
      num_points: The desired number of points.
      min_neighbor_distance: The minimum distance between points.

  Returns:
      A list of tuples representing the (x, y) coordinates of the points.
  """
  points = []
  while len(points) < num_points:
    x = random.uniform(-radius, radius)
    y = random.uniform(-radius, radius)
    is_valid = True
    # Check for existing neighbors within minimum distance
    for existing_x, existing_y in points:
      if (x - existing_x)**2 + (y - existing_y)**2 < min_neighbor_distance**2:
        is_valid = False
        break
    if is_valid:
      points.append((x, y))

  return np.array(points)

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

def generate_atomic_coordinates(radius, num_points, min_neighbor_distance, element):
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
  coordinates = generate_points(radius, num_points, min_neighbor_distance)

  # Fix for dimension mismatch: Repeat element symbol for each coordinate
  element_repeated = np.repeat(element, num_points)

  # Now the dimensions for concatenation match
  atomic_coordinates = np.column_stack((element_repeated, coordinates))

  return atomic_coordinates
  



def metropolis_monte_carlo(atomic_coordinates, num_steps, temperature, get_energy, dx):
    best_coordinates = atomic_coordinates.copy()  # Copy for tracking best state
    best_energy = run_b3lyp_calculation(best_coordinates)  # Initial energy
    energy_history = [best_energy]  # List to store energy values at each step

    print("MC initial energy:", best_energy)

    for step in range(num_steps):
        print("Iteration_{}:".format(step + 1))
        # Create displacements for X and Y. 
        displacements = np.random.uniform(low=-dx, high=dx, size=atomic_coordinates.shape[:2])
        new_coordinates = sum_displacements(displacements[:, :2], best_coordinates.copy())
        
        # Calculate the energy of the trial configuration
        trial_energy = run_b3lyp_calculation(new_coordinates)
        energy_history.append(trial_energy)  # Store energy

        # Metropolis acceptance criterion
        delta_energy = trial_energy - best_energy
        acceptance_prob = np.exp(-delta_energy / temperature)

        # Accept or reject the trial configuration
        if np.random.rand() < acceptance_prob:
            best_coordinates = new_coordinates.copy()
            best_energy = trial_energy

        # Write to XYZ file periodically or at the end
        if (step + 1) % 10 == 0 or step == num_steps - 1:
            write_xyz_file(transform_data(best_coordinates), best_energy, f"mol_{step + 1}.xyz")

    print(f"After {num_steps} iterations the MC search has finished")
    # At the end of the metropolis_monte_carlo function:
    write_xyz_file(transform_data(best_coordinates), best_energy, "final.xyz")

    return energy_history  # Return the energy history for further use

def do_mc(points, its, temp):
    radius = 5.0
    num_points = points
    min_neighbor_distance = 1.2
    element = "C"

    atomic_coordinates = generate_atomic_coordinates(radius, num_points, min_neighbor_distance, element)
    energy = run_b3lyp_calculation(atomic_coordinates)
    write_xyz_file(transform_data(atomic_coordinates), energy, "initial.xyz")

    # Monte Carlo Optimization
    num_steps = its  # Number of Monte Carlo steps
    temperature = temp  # Temperature parameter (adjust for acceptance rate)

    # Perform Monte Carlo optimization
    energy_history = metropolis_monte_carlo(atomic_coordinates, num_steps, temperature, run_b3lyp_calculation, 0.5)
    return energy_history  # Return the energy history for plotting

