# Optimising Carbon-Cluster Structures with Metaheuristic Algorithms

Code for my MSci final-year project (King's College London, Department of Physics,
2024): **finding the lowest-energy geometries of small carbon clusters using
Monte Carlo (MC) and Particle Swarm Optimisation (PSO), scored by Density
Functional Theory (DFT)** — and a novel **MCPSO hybrid** that injects Monte Carlo
sampling into the PSO velocity update.

> Author: Vageesh Zorawar Singh · Supervisor: Dr. Alejandro Santana-Bonilla ·
> Co-supervisor: Prof. Chris Lorenz.

---

## Research question

Carbon clusters can adopt many shapes; which arrangement is the energetic global
minimum? There is no analytic answer, so the search must be **stochastic**. This
project treats it as a **global-optimisation problem over atomic coordinates**,
where a candidate geometry's "fitness" is its total energy from a **B3LYP DFT**
calculation (via PySCF). Two metaheuristics are compared, then combined:

- **Monte Carlo (Metropolis):** perturb one structure at a time; accept downhill
  moves always and uphill moves with probability `exp(-ΔE/T)`, so it can escape
  local minima. Simple, but explores poorly in high dimensions.
- **Particle Swarm Optimisation (PSO):** a swarm of candidate geometries that
  move using personal-best and global-best information, tuned by an inertia-weight
  schedule (linear / exponential / chaotic). Explores high-dimensional spaces
  better, but its only randomness is in two scalar coefficients.
- **MCPSO hybrid (this project's contribution):** replace the PSO velocity update
  with a Monte-Carlo step that samples several candidate velocities and keeps the
  best — adding the exploratory randomness PSO lacks.

## Key results (see the thesis for full discussion)

- **MC** on 3-atom clusters: higher "temperature" `T` explored the energy
  landscape more effectively; the initial sampled geometry mattered as much as
  `T`. Clusters trended toward isosceles triangles.
- **PSO** on 3- and 4-atom clusters: the **linearly decreasing inertia** schedule
  reached the lowest energy (−113.97 Eₕ for C₃); the 4-atom cluster converged to a
  rhomboidal shape consistent with prior literature.
- **MCPSO** converged to the global minimum of the **Ackley benchmark**,
  demonstrating the hybrid works before applying it to the costly DFT landscape.
- **Main limitation:** each fitness evaluation is a full DFT calculation, so
  compute cost — not algorithm design — was the binding constraint.

## Repository guide

The **`FinalCodes/`** folder holds the versions used to produce the thesis
results. Files at the top level are earlier development scripts kept for history.
Each script is standalone (no cross-imports) and carries a header docstring.

| File | What it is |
|---|---|
| `FinalCodes/PSO_carbon_a.py` | **Canonical PSO** for carbon clusters (sampling → DFT fitness → swarm evolution → plots). |
| `FinalCodes/mc_random2.py` | **Canonical Metropolis MC** for carbon clusters (proposal → DFT → accept/reject → `.xyz` output). |
| `FinalCodes/MC-Ackley.py` | Monte Carlo validated on the **Ackley** benchmark (cheap, no DFT). |
| `FinalCodes/psoMC_code.py` | **MCPSO hybrid** (the contribution), validated on Ackley; renders the convergence gif. |
| `random_coord.py` | Radial **cluster-sampling** utility (initial-geometry generator). |
| `FinalCodes/Ale/` | PSO/MC scripts for the three inertia-weight schemes (linear / exponential / chaotic) plus their output plots and `.xyz` geometries. |
| `FinalCodes/*.xyz`, `*.pdf`, `*.gif` | **Outputs**: optimised geometries, result plots, and the MCPSO convergence animation. |
| `FinalCodes/PSOCC.py` | A compact PSO variant (earlier, kept for reference). |
| `PSOeff.py`, `PSOsoloCC.py` | Early development scripts (PSO + MC-velocity experiments); superseded by `FinalCodes/`. |

## Running it

The carbon-cluster scripts call **PySCF** for B3LYP DFT on every fitness
evaluation, so they are meant for a workstation/HPC, not a laptop. The **Ackley**
scripts (`MC-Ackley.py`, `psoMC_code.py`) run anywhere and are the quickest way to
see the algorithms working.

```bash
# a conda environment is recommended (pyscf and rdkit install most easily via conda)
pip install -r requirements.txt

python FinalCodes/psoMC_code.py    # MCPSO on Ackley -> convergence gif (no DFT, fast)
python FinalCodes/PSO_carbon_a.py  # full PSO on a carbon cluster (needs DFT; slow)
```

Parameters (swarm size, `c1`/`c2`, inertia `w`, iterations, temperature) are set
in each script's `__main__` block.

## Dependencies

`numpy`, `scipy`, `matplotlib`, `tqdm`, `pillow`, and for the DFT/chemistry parts
`pyscf`, `pymatgen`, `ase`, `rdkit`. See `requirements.txt`.

## A note on how this code was written

This is research code I wrote for my MSci thesis in 2024. The algorithms, method,
and analysis are my own; I later used AI tools to help clean up, document, and
tidy the repository for release. Some scripts keep rough edges from the original
iterative development, left intact so the repo reflects the actual work.

## Acknowledgements

This project was supervised by **Dr. Alejandro Santana-Bonilla**, whose guidance
and expertise were central to the work — with thanks. Some of the code here was
developed collaboratively during the original MSci project, including
back-and-forth code exchange with the supervisor and work alongside a project
partner.

## The thesis

The full write-up (`ProjectPSO.pdf`, if included) contains the theory (PSO, MC,
DFT / Kohn–Sham, exchange–correlation functionals), methodology, all figures, and
the complete discussion. © the author; the KCL crest and one externally-sourced
figure (the Ackley surface, cited in the thesis bibliography) belong to their
respective owners.
