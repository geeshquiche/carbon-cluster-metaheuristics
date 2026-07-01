import random
import numpy as np
from pyscf import gto, scf, dft

def generate_points(radius, num_points, min_neighbor_distance):
    points = []
    while len(points) < num_points:
        x, y = random.uniform(-radius, radius), random.uniform(-radius, radius)
        if all((x - px) ** 2 + (y - py) ** 2 >= min_neighbor_distance ** 2 for px, py in points):
            points.append((x, y))
    return np.array(points)

def transform_data(data):
    return [(row[0], float(row[1]), float(row[2]), 0) for row in data]

def write_xyz_file(data, energy, filename):
    with open(filename, 'w') as f:
        f.write(str(len(data)) + '\n')
        f.write('SCF energy: {} \n'.format(energy))
        for element, x, y, z in data:
            f.write(f"{element} {x:.10f} {y:.10f} {z:.10f}\n")

def run_b3lyp_calculation(atomic_coordinates):
    mol = gto.Mole()
    mol.atom = list(transform_data(atomic_coordinates))
    mol.unit = 'B'
    mol.basis = {'C': "def2-svp"}
    mol.build()
    mf_hf = dft.RKS(mol)
    mf_hf.xc = "b3lyp"
    return mf_hf.kernel()

def metropolis_monte_carlo(atomic_coordinates, num_steps, temperature, dx):
    best_coordinates = atomic_coordinates.copy()
    best_energy = run_b3lyp_calculation(best_coordinates)

    for step in range(num_steps):
        displacements = np.random.uniform(-dx, dx, size=atomic_coordinates.shape[:2])
        new_coordinates = best_coordinates[:, 1:] + displacements
        new_coordinates = np.column_stack((best_coordinates[:, 0], new_coordinates))

        trial_energy = run_b3lyp_calculation(new_coordinates)
        if np.random.rand() < np.exp(-(trial_energy - best_energy) / temperature):
            best_coordinates, best_energy = new_coordinates, trial_energy

    return best_coordinates, best_energy

def generate_atomic_coordinates(radius, num_points, min_neighbor_distance, element):
    coordinates = generate_points(radius, num_points, min_neighbor_distance)
    element_repeated = np.repeat(element, num_points)
    atomic_coordinates = np.column_stack((element_repeated, coordinates, np.zeros(num_points)))
    return atomic_coordinates

def do_mc(points, temp, its):
    radius = 5.0
    num_points = points
    min_neighbor_distance = 1.2
    element = "C"
    num_steps = its
    temperature = temp
    dx = 0.5

    initial_coordinates = generate_atomic_coordinates(radius, num_points, min_neighbor_distance, element)
    initial_energy = run_b3lyp_calculation(initial_coordinates)
    write_xyz_file(transform_data(initial_coordinates), initial_energy, "initial.xyz")

    final_coordinates, final_energy = metropolis_monte_carlo(initial_coordinates, num_steps, temperature, dx)
    write_xyz_file(transform_data(final_coordinates), final_energy, "final.xyz")

    print("INITIAL COORDINATES:",initial_coordinates, "INITIAL ENERGY",initial_energy)
    print("FINAL COORDINATES:",initial_coordinates,"FINAL ENERGY", final_energy )


