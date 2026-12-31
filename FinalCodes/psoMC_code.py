"""
MCPSO: the novel Monte-Carlo / Particle-Swarm hybrid (thesis Chapter 6).

This is the project's main contribution. Standard PSO has little randomness --
the r1, r2 coefficients only reweight the pull toward personal/global best. MCPSO
injects Monte Carlo sampling into the velocity update: for each particle it
samples several candidate velocities (`MCVelocity`) and keeps the one whose
resulting position scores best, adding exploration that helps escape local
minima. It is validated here on the Ackley function and animated as a .gif of the
global best converging to the origin (thesis Fig. 6.2).

Key pieces:
  objective_function(x, y) -- 2-D Ackley benchmark (thesis Eq. 6.1)
  MCVelocity(...)          -- Monte-Carlo velocity selection (the hybrid's core)
  update_particles(...)    -- the MCPSO main loop
  pso_simulation(...)      -- runs it and renders the convergence gif

Run:  python psoMC_code.py   (see the __main__ block for parameters)
Requires: numpy, matplotlib, pillow, tqdm.
"""

import numpy as np
import os
from tqdm import tqdm

def objective_function(x, y):
    """Objective function to be minimized"""

    #Ackley function
    term1 = -20 * np.exp(-0.2 * np.sqrt(0.5 * (x**2 + y**2)))
    term2 = -np.exp(0.5 * (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y)))
    return term1 + term2 + 20 + np.e

    
#code purposes is to use the objective function values across the many minima functions
    
def plot_contour(x_min, x_max, y_min, y_max, coordinates, idx):
    """Plot the objective function as a contour plot.

    Args:
        x_min: Minimum value of the x-axis
        x_max: Maximum value of the x-axis
        y_min: Minimum value of the y-axis
        y_max: Maximum value of the y-axis
        coordinates: List of coordinates of the current best solution
        idx: Index of the current best solution

    Returns:
        fig, ax: The figure and axis of the contour plot
    """
    import matplotlib.pyplot as plt
    from matplotlib import cm
    
    x, y = np.meshgrid(np.linspace(x_min, x_max, 1000), np.linspace(y_min, y_max, 1000))
    z = objective_function(x, y)

    fig, ax = plt.subplots()
    ax.contourf(x, y, z, cmap='viridis')
    ax.set_xlabel('X',fontsize=16, fontweight='bold')
    ax.set_ylabel('Y',fontsize=16, fontweight='bold')
    ax.set_title('MCPSO global best',fontsize=18, fontweight='bold')
    fig.colorbar(ax.collections[0], label='Objective Value')

    ax.scatter(coordinates[0], coordinates[1], color='red', marker='o', label=''.join(["Coordinate_",str(idx)]))
    ax.legend()
    
    plt.savefig(f'MCPSO_Ackley{idx}.pdf', format='pdf', dpi=300)
    return fig, ax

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

        # Gives the proposed starting formula for the velocity as an original velocity
        r1, r2 = np.random.rand(2)
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest.reshape(-1, 1) - X)

        # Replaces the velocity with a MC method determined velocity
        dx = 0.2*(abs(V[0])+abs(V[1]))
        V = MCVelocity(X,V,w,c1,c2,gbest,pbest,dx)

        # Update particle positions
        X = X + V

        # Calculate objective function values for current positions
        obj = objective_function(X[0], X[1])

        # Update personal best positions and objective values
        pbest[:, (pbest_obj >= obj)] = X[:, (pbest_obj >= obj)]
        pbest_obj = np.array([pbest_obj, obj]).min(axis=0)

        # Update global best position and objective value
        # .copy() so gbest_hist keeps each iteration's best (added Dec 2026;
        # without it the stored entries were views into pbest and changed later)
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

def MCVelocity(X, V, w, c1, c2, gbest, pbest, dx, n=10):
    """Monte-Carlo velocity selection, chosen separately for each particle.

    X and V have shape (2, n_particles): row 0 is x, row 1 is y. The standard
    PSO velocity V is the first candidate; n random perturbations of it are
    the others. Each particle keeps whichever of its own candidates gives the
    lowest objective value at X + velocity, so no particle ends up worse off
    than with its plain PSO velocity.

    w, c1, c2, gbest and pbest are unused; they are kept so existing calls
    still work.

    Fixed Dec 2026. The original version looped over the rows of X + vel
    (x and y) instead of the particles, so it scored the wrong points, and it
    used np.any to accept or reject one velocity set for the whole swarm.
    """
    n_particles = X.shape[1]

    # Start from the standard PSO velocity and its score for every particle
    BestVel = V.copy()
    best_obj = objective_function(X[0] + BestVel[0], X[1] + BestVel[1])

    # Use the maximum absolute dx value as a uniform step size
    dx_uniform = np.max(np.abs(dx))

    for i in range(n):
        displacements = np.random.uniform(low=-dx_uniform, high=dx_uniform, size=(2, n_particles))
        new_vel = V + displacements

        P = X + new_vel
        obj_new = objective_function(P[0], P[1])

        # Keep the candidate only for the particles it improves
        better = obj_new < best_obj
        BestVel[:, better] = new_vel[:, better]
        best_obj[better] = obj_new[better]

    return BestVel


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

def create_gif(png_files, gif_filename):
    """Creates a GIF animation from a list of PNG files.

    Args:
        png_files: List of PNG file paths.
        gif_filename: Path to save the GIF animation.
    """
    from PIL import Image, ImageDraw

    img, *imgs  = [Image.open(fn) for fn in png_files]
    img.save(gif_filename, format='GIF', append_images=imgs,
             save_all=True, loop=0)
    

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
    
    x_min, x_max = -5, 5
    y_min, y_max = -5, 5

    pso_simulation(n_particles, c1, c2, w, number_gen, x_min, y_min, x_max, y_max, image_name="contour_plot", animation_name="PSO")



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
    
    
