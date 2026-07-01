import numpy as np
from pyscf import gto, dft
from tqdm import tqdm
import matplotlib.pyplot as plt
from IPython.display import FileLink, display

def generate_random_points_in_circle(center, radius, num_points, min_distance):
    """Generate points within a circle ensuring a minimum distance between them."""
    valid_points = []
    while len(valid_points) < num_points:
        theta = np.random.rand(num_points) * 2 * np.pi
        r = np.random.rand(num_points) * radius
        candidate_points = np.column_stack((r * np.cos(theta) + center[0], r * np.sin(theta) + center[1]))

        for point in candidate_points:
            if all(np.linalg.norm(point - np.array(vp)) >= min_distance for vp in valid_points):
                valid_points.append(point)

        if len(valid_points) >= num_points:
            break

    return np.array(valid_points)[:num_points]

def run_b3lyp_calculation(cluster):
    """Run a B3LYP calculation with PySCF, ensuring cluster is 3D."""
    # Ensuring cluster has a third dimension (z-coordinate)
    if cluster.shape[1] == 2:
        cluster = np.hstack([cluster, np.zeros((cluster.shape[0], 1))])  # Add z=0 for all points
    mol = gto.M(atom=[('C', *coord) for coord in cluster], basis='sto-3g', unit='Bohr')
    mol.build()
    mf = dft.RKS(mol)
    mf.xc = 'b3lyp'
    return mf.kernel()

def objective_function(cluster):
    """Calculate and return the energy of a carbon cluster."""
    return run_b3lyp_calculation(cluster)

def plot_gbest_history(gbest_history, title):
    """Plots the history of gbest values and saves the plot to a PDF."""
    plt.figure(figsize=(10, 5))
    for i, gbest in enumerate(gbest_history):
        for coord in gbest:
            plt.scatter(*coord[:2], label=f'Iteration {i}' if i in [0, len(gbest_history) - 1] else "")
    plt.title(f'Evolution of g_best: {title}', fontsize=18, fontweight='bold')
    plt.xlabel('X Coordinate', fontsize=16, fontweight='bold')
    plt.ylabel('Y Coordinate', fontsize=16, fontweight='bold')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'GBest_Evolution_{title}.pdf', format='pdf', dpi=300)
    plt.close()  # Close the figure to free up memory

def update_particles(n_particles, c1, c2, w, number_gen, X, min_distance):
    """Update particle positions and velocities, returns history of gbest coordinates."""
    V = np.random.uniform(low=-0.1, high=0.1, size=X.shape)  # Initial velocities
    pbest = X.copy()
    pbest_obj = np.array([objective_function(x) for x in X])
    gbest = X[np.argmin(pbest_obj)]
    gbest_obj = pbest_obj.min()

    gbest_history = [gbest.copy()]

    for iteration in tqdm(range(number_gen), desc="PSO Iteration"):
        r1, r2 = np.random.rand(2, n_particles, X.shape[-1])
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        X_new = X + V

        if np.all([np.linalg.norm(X_new[i] - X_new[j]) >= min_distance for i in range(len(X_new)) for j in range(i + 1, len(X_new))]):
            X = X_new
            obj_values = np.array([objective_function(x) for x in X])

            better_idx = obj_values < pbest_obj
            pbest[better_idx] = X[better_idx]
            pbest_obj[better_idx] = obj_values[better_idx]

            if obj_values.min() < gbest_obj:
                gbest = X[np.argmin(obj_values)]
                gbest_obj = obj_values.min()
                gbest_history.append(gbest.copy())

    return gbest_history, gbest

def main_simulation(points, its):
    """Main function to setup and run the PSO simulation."""
    n_particles = 20
    num_points = points  # Use the points argument to define the number of atoms
    center = (0, 0)
    radius = 7
    min_distance = 1
    X = np.array([generate_random_points_in_circle(center, radius, num_points, min_distance) for _ in range(n_particles)])

    c1 = c2 = 2.0
    w = 0.8
    number_gen = its
    title = f"PSO_Carbon_Cluster_{points}"

    gbest_history, gbest_final = update_particles(n_particles, c1, c2, w, number_gen, X, min_distance)
    plot_gbest_history(gbest_history, title)

    print("Final g_best:", gbest_final)

if __name__ == "__main__":
    main_simulation(points=3, its=100)
    main_simulation(points=5, its=100)
    main_simulation(points=7, its=100)

