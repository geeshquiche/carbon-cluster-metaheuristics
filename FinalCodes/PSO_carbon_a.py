"""
Particle Swarm Optimisation for carbon-cluster structure search (canonical PSO).

This is the full PSO used in the thesis (Chapter 5). It:
  1. samples an initial n-atom carbon cluster inside a circle (with a minimum
     inter-atomic distance so starting geometries are chemically sensible),
  2. scores each candidate geometry by its total energy from a B3LYP DFT
     calculation (PySCF) -- lower energy = fitter particle,
  3. evolves a swarm of candidate geometries with the standard PSO velocity
     update (inertia weight w, cognitive c1, social c2) for `number_gen`
     generations, tracking the global-best (lowest-energy) structure,
  4. plots the global-best energy vs iteration and the final cluster geometry.

Run:  python PSO_carbon_a.py   (see the __main__ block for parameters)
Requires: numpy, pyscf, pymatgen, ase, rdkit, matplotlib, tqdm.
Note: the DFT step (PySCF/B3LYP) is the compute bottleneck; this is intended
to run on an HPC/workstation, not a laptop.
"""

import numpy as np
from pyscf import gto, scf, dft
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Geometry import Point3D
import matplotlib.pyplot as plt
from pyscf import gto, scf, dft
from pymatgen.core import Molecule
from pymatgen.io.ase import AseAtomsAdaptor
from ase.visualize import view
from pymatgen.core import Molecule
import os
from tqdm import tqdm

def objective_function(cluster):

    """Objective function to be minimized: Calculate the energy of a carbon cluster."""


    '''
    mol = gto.M(atom=[('C', tuple(x)) for x in cluster], basis='sto-3g', unit='B')
    mol.build()
    mf = dft.RKS(mol)
    mf.xc = 'b3lyp'
    energy = mf.kernel()
    return energy
    
    '''
    
    return(abs(run_b3lyp_calculation(cluster)))



def check_proximity(X, min_distance):
    """Check if any pair of atoms in each cluster X are closer than the minimum distance."""
    for cluster in X:
        for i in range(len(cluster)):
            for j in range(i + 1, len(cluster)):
                dist = np.linalg.norm(cluster[i] - cluster[j])
                #print("Distance between atoms in cluster ", dist)
                if dist < min_distance:
                    return False  # Return False as soon as any close pair is found
    return True  # Return True only if all clusters have been checked and are okay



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

def transform_data(data):
  """
  This function transforms a list of NumPy arrays into a list of tuples with an added third column.

  Args:
      data: A list of NumPy arrays, where each array represents a row of data.

  Returns:
      A list of tuples, where each tuple has the same elements as the corresponding NumPy array
      with an additional third element of value 0.
  """
  #return [(row[0], float(row[1]), float(row[2]), 0) for row in data]
  return [('C', float(row[0]), float(row[1]), 0) for row in data]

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
      print("Original distances between points",distances)
      if np.min(distances) < min_distance:
        valid = False
        break  # Exit inner loop if a close point is found

    # If all candidate points are valid, add them to the list
    if valid:
      valid_points.extend(candidate_points.tolist())

  # Return the generated points after ensuring minimum distance
  return np.array(valid_points)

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

  return atomic_coordinates,coordinates

def rand_vel(array, low, high):
    """
    Replace each element of a numpy array with a random value between 'low' and 'high'.

    Args:
        array (np.array): The original numpy array, which can be 2D or 3D.
        low (float): The lower bound for generating random numbers.
        high (float): The upper bound for generating random numbers.

    Returns:
        np.array: A new array with each element replaced by a random number.
    """

    # Generate a new array of the same shape with random values between 'low' and 'high'
    random_array = np.random.uniform(low, high, array.shape)
    
    return random_array


def plot_carbon_cluster(coordinates, title):
    """
    Plots a carbon cluster with carbon atoms positioned at the given coordinates, displayed as grey circles.
    Draws dotted lines between each atom and its two closest neighbors, and annotates these lines with the distance between each pair of atoms.

    Args:
        coordinates (list of tuples): List of (x, y) coordinates for each carbon atom.
        title (str): Title for the plot.
    """
    plt.figure(figsize=(6, 6))
    x_coords, y_coords = zip(*coordinates)  # Unpack list of tuples into separate x and y coordinate lists

    # Draw circles for each atom
    for x, y in coordinates:
        circle = plt.Circle((x, y), 1, color='grey', ec='grey', linewidth=1.5, fill=True)
        plt.gca().add_patch(circle)

    # Calculate distances and find the two closest neighbors for each atom
    num_atoms = len(coordinates)
    for i in range(num_atoms):
        distances = []
        for j in range(num_atoms):
            if i != j:
                distance = np.sqrt((x_coords[i] - x_coords[j])**2 + (y_coords[i] - y_coords[j])**2)
                distances.append((distance, j))
        
        # Sort distances and take the two smallest
        distances.sort()
        closest_neighbors = [index for _, index in distances[:2]]

        # Draw lines and annotate distances for the two closest neighbors
        for neighbor_index in closest_neighbors:
            plt.plot([x_coords[i], x_coords[neighbor_index]], [y_coords[i], y_coords[neighbor_index]], 'r--')
            mid_x = (x_coords[i] + x_coords[neighbor_index]) / 2
            mid_y = (y_coords[i] + y_coords[neighbor_index]) / 2
            distance = np.sqrt((x_coords[i] - x_coords[neighbor_index])**2 + (y_coords[i] - y_coords[neighbor_index])**2)
            plt.text(mid_x, mid_y, f'{distance:.2f}', color='black', fontsize=12, ha='center')

    # Set graph aesthetics
    plt.title(title, fontsize=18, fontweight='bold')
    plt.xlabel('X Coordinate (Å)', fontsize=16, fontweight='bold')
    plt.ylabel('Y Coordinate (Å)', fontsize=16, fontweight='bold')
    plt.xlim(min(x_coords) - 2, max(x_coords) + 2)
    plt.ylim(min(y_coords) - 2, max(y_coords) + 2)
    plt.axhline(0, color='black', linewidth=1.5)
    plt.axvline(0, color='black', linewidth=1.5)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.grid(False)
    plt.savefig(title + '.pdf', format='pdf', bbox_inches='tight')
    plt.show()



def update_particles(n_particles, c1, c2, w, number_gen, X,min_distance):
    """Update particle positions and velocities."""
    gbest_hist = []
    gbest_obj_hist = []

    V = rand_vel(low = 0, high=3, array=X) * 0.1  # Initial velocities from randomise function

    pbest = X.copy()
    pbest_obj = np.array([objective_function(x) for x in X])

    gbest = X[pbest_obj.argmin()]

    plot_carbon_cluster(gbest,'PSO Initial Best Cluster')
    gbest_obj = pbest_obj.min()


    for iteration in tqdm(range(number_gen), desc="PSO iter: "):
        r1, r2 = np.random.rand(2)
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        X_new = X + V

        print("iteration " + str(iteration))

        proximity = check_proximity(X_new,min_distance)

        print("Proximity check for this iteration gives "+ str(proximity))

        if check_proximity(X_new,min_distance):
            X = X_new

            #print(f"Before objective function: X_new = {X_new}")
            obj_values = np.array([objective_function(x) for x in X])

            better_idx = obj_values < pbest_obj
            pbest[better_idx] = X[better_idx]
            pbest_obj[better_idx] = obj_values[better_idx]

            if pbest_obj.min() < gbest_obj:
                gbest_index = pbest_obj.argmin()
                gbest = pbest[gbest_index]
                gbest_obj = pbest_obj[gbest_index]
                gbest_coords = X[gbest_index]  # Store the coordinates of the best configuration

                # Always update the last g_best found
                gbest_last_coords = gbest.copy()

                print(f"New global best found with objective value: {gbest_obj}")
                print(f"Coordinates of the new global best: {gbest_coords}")

                gbest_hist.append(gbest.copy())

        gbest_obj_hist.append(gbest_obj)

    gbest_first_coords = gbest_hist[0]
    plot_carbon_cluster(gbest,'PSO Final Best Cluster')
    PlotBests(gbest_obj_hist)
    return gbest_hist,X,gbest_coords


def PlotBests(bests):

    iterations = list(range(1, len(bests) + 1))
    plt.plot(iterations, bests, marker='o', linestyle='-', label='Global Best')
    plt.figure(figsize=(10, 5))
    #plt.plot(iterations, bests, marker='o', linestyle='-')
    plt.title(f'PSO Global Bests vs Iteration Numbers for {num_points} Particles',fontweight='bold',fontsize = 18)
    plt.xlabel('Iteration Number',fontweight='bold',fontsize = 16)
    plt.ylabel(r'Energy ($E_h$)',fontweight='bold',fontsize = 16)
    plt.grid(True)
    plt.legend()
    # Save the plot to a PDF file
    plt.savefig(f'PSO_{num_points}.pdf', format='pdf', dpi=300)
    plt.show()
    plt.close()  # Close the figure to free up memory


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

if __name__ == "__main__":

    #Pso initiation situation persuasion

    n_dimensions = 2
    n_particles = 15
    c1 = c2 = 2
    w = 0.8
    number_gen = 100
    x_min, x_max = 0, 10
    y_min, y_max = 0, 10
    z_min, z_max = 0, 10
    bounds = np.array([[x_min, x_max], [y_min, y_max], [z_min, z_max]])

    # Set up your simulation parameters and generate initial atomic coordinates
    center = (0, 0)
    radius = 7
    num_points = 3
    element = 'C'
    min_distance = 1 

    X  = np.zeros((n_particles, num_points, n_dimensions))

    for i in range(n_particles):
        
        atomic_coordinates , x = generate_atomic_coordinates(center, radius, num_points, element, min_distance)
        #energy = run_b3lyp_calculation(atomic_coordinates)
        X[i] = x

    for i in range(n_particles):
        print(f"starting coordinate of particle {i} is {X[i]}")
        print(f"This cluster starts with the following energy value: {objective_function(X[i])}")
    
    #bounds = np.array([[0, 10], [0, 10], [0, 10]])  # Assuming a cubic space for the particles

    gbest_hist,X, gbest_coord = update_particles(n_particles, c1, c2, w, number_gen, X,min_distance)

    for i in range(n_particles):
        print(f"final coordinate of particle {i} is {X[i]}")
        print(f"This cluster had the following energy value: {objective_function(X[i])}")

    mol = create_molecule((transform_data(gbest_coord)))
    ase_atoms = AseAtomsAdaptor.get_atoms(mol)
    
    #print_distance_matrix(mol)

    view(ase_atoms, viewer="x3d")   


def get_best_mol():
   
   return ase_atoms

'''
def generate_initial_positions(n_particles, bounds):
    """Generate initial positions for each particle within given bounds."""
    while True:
        X = np.random.uniform(low=bounds[:, 0], high=bounds[:, 1], size=(n_particles, 3))
        if check_proximity(X ):
            return X
'''