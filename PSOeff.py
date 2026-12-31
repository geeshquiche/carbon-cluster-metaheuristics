#Used as effectively the PSO section of the Python code:
#Will be interfaced with a velcoity update scheme and with a DFT calculation scheme for the Fitness function

import numpy as np
import os
from tqdm import tqdm
from pyscf import gto,scf
import matplotlib.pyplot as plt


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




def plot_contour(x_min, x_max, y_min, y_max, coordinates, idx): 
    x, y = np.meshgrid(np.linspace(x_min, x_max, 1000), np.linspace(y_min, y_max, 1000))
    z = objective_function(x, y)

    fig, ax = plt.subplots()
    ax.contourf(x, y, z, cmap='viridis')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Objective Function')
    fig.colorbar(ax.collections[0], label='Objective Value')

    ax.scatter(coordinates[0], coordinates[1], color='red', marker='o', label=''.join(["Coordinate_",str(idx)]))
    ax.legend()
    
    return fig, ax


def MCVel(V, X, dx, score, n=10):
    """Monte-Carlo velocity selection (early draft, corrected Dec 2026).

    For each particle (column of X and V), try the PSO velocity and n random
    perturbations of it, and keep the one whose new position X + v has the
    lowest score. `score(P)` must return one value per column of P.

    The original draft compared the energy of a position with the "energy" of
    a velocity, always used V instead of each candidate, never added its random
    candidates, returned a position, and could not run (it indexed an empty
    list). The rest of this script is still an unfinished draft: its objective
    function expects a pymatgen Molecule, so the PSO loop below does not run as
    written. The working hybrid is FinalCodes/psoMC_code.py.
    """
    BestVel = V.copy()
    best_score = score(X + BestVel)

    for _ in range(n):
        vel = V + np.random.uniform(low=-dx, high=dx, size=V.shape)
        s = score(X + vel)
        better = s < best_score
        BestVel[:, better] = vel[:, better]
        best_score[better] = s[better]

    return BestVel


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


def update_particles(n_particles, c1, c2, w, number_gen):
    """Update particle positions and velocities

    Args:
        n_particles: Number of particles for the swarm
        c1: First coeffient of the PSO velocity
        c2: Second coefficient for the PSO velocity
        w:  Inertia variable
        number_gen: Number of generations

    Returns:
        gbest: List of all the gbest values throughout the generations

    """
    import json
    
    gbest_hist=[]

    V = np.random.randn(2, n_particles) * 0.1
    X = np.random.rand(2, n_particles) * 10

    pbest = X.copy()
    pbest_obj = np.zeros(n_particles)
    
    for i in range(n_particles):
        pbest_obj[i] = objective_function(X[0, i], X[1, i])

    gbest = pbest[:, pbest_obj.argmin()].copy()
    gbest_obj = pbest_obj.min()

    # Optimization loop
    for iteration in tqdm(range(int(number_gen)),desc="PSO iter: "):

        ##  USE MC METHOD FOR THE VELOCITY CALCULATIONS INSTEAD OF THE PREVIOUS VELOCITY EQUATION -------------------------

        # Update particle velocities (calculate equation velocity anyway but use MC method)
        r1, r2 = np.random.rand(2)
        Vtemp = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest.reshape(-1, 1) - X)

        dx = np.max(0.2 * (abs(Vtemp[0]) + abs(Vtemp[1])))
        V = MCVel(Vtemp, X, dx, lambda P: objective_function(P[0], P[1]))

        ## THE REST OF THIS REMAINS THE SAME ------------------------

        # Update particle positions
        X = X + V

        # Calculate objective function values for current positions
        obj = objective_function(X[0], X[1])

        # Update personal best positions and objective values
        pbest[:, (pbest_obj >= obj)] = X[:, (pbest_obj >= obj)]
        pbest_obj = np.array([pbest_obj, obj]).min(axis=0)

        # Update global best position and objective value
        gbest = pbest[:, pbest_obj.argmin()].copy()
        gbest_obj = pbest_obj.min()

        # Save X and V variables to a JSON file for subsequent plotting
        with open(''.join(["particle_",str(iteration),".json"]), 'w') as f:
            json.dump({'X': X.tolist(), 'V': V.tolist()}, f)

        #Print positions and velocities
        #print("Iteration:", iteration + 1)
        #print("Particle Positions:")

        #for i in range(n_particles):
        #    print("Particle", i + 1, ":", X[:, i])

        #print("\nParticle Velocities:")
        #for i in range(n_particles):
        #    print("Particle", i + 1, ":", V[:, i])

        #print("\nGlobal Best Position:", gbest)
        gbest_hist.append(gbest)
      
        print("Global Best Objective Value:", gbest_obj)
        print("\n")

    return gbest_hist



def SetUpFunction():

    #DFT calculator

    return 



def s_m_files(filename, extension):
    """This function moves all files with the specified extension from the current directory 
       to a temporary directory with the same name as the filename.

    Args:
       filename: The name of the file that will be used to create the temporary directory
       extension: The file extension of the files to be moved

    Returns:
       None
    """
    import os
    import shutil

    # Get the current directory
    current_dir = os.getcwd()

    # Create a temporary directory
    temp_dir = os.path.join(current_dir, str(filename))
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    # Find all .json files in the current directory
    for filename in tqdm(os.listdir(current_dir),desc="Moving files: "):
        if filename.endswith(''.join([".",str(extension)])):
          # Move the .json file to the temporary directory
            shutil.move(os.path.join(current_dir, filename), os.path.join(temp_dir, filename))

    print('All {} files have been moved to the temporary directory: {}'.format(extension, temp_dir))

    

def pso_simulation(n_particles, c1, c2, w, number_gen, x_min, y_min, x_max, y_max, image_name="contour_plot", animation_name="PSO"):
    """ Particle Swarm Optimisation evolution """

    import matplotlib.pyplot as plt
    from matplotlib import cm
    
    coordinates = update_particles(n_particles, c1, c2, w, number_gen)

    for idx, coord in enumerate(coordinates):
      fig, ax = plot_contour(float(x_min), float(x_max), float(y_min), float(y_max), coord, idx)
      fig.savefig(''.join([str(image_name),str(idx),'.png']))
      plt.close(fig)

    gif_filename = ''.join([str(animation_name),'.gif'])
    png_files = [''.join([str(image_name),str(idx),'.png']) for idx in range(0,len(coordinates))]
    create_gif(png_files, gif_filename)

    s_m_files("temp_json","json")
    s_m_files("temp_png", "png")
    
if __name__ == "__main__":

    # Simulation parameters
    n_particles = 15
    c1 = c2 = 0.1
    w = 0.8
    number_gen=15
    
    x_min, x_max = 0, 10
    y_min, y_max = 0, 10

    pso_simulation(n_particles, c1, c2, w, number_gen, x_min, y_min, x_max, y_max, image_name="contour_plot", animation_name="PSO")


# a function that takes in a molecule and adds a random perturbation
