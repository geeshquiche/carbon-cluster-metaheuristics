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
- **MCPSO** converged to the global minimum of the **Ackley benchmark** in the
  thesis run. That result came from code with a bug in its velocity selection;
  see [Correction (December 2026)](#correction-december-2026) below.
- **Main limitation:** each fitness evaluation is a full DFT calculation, so
  compute cost — not algorithm design — was the binding constraint.

## Correction (December 2026)

The code was edited after the thesis was submitted, in December 2026, to fix
problems found when going back over it. It was not right first time, and the
changes are listed here rather than hidden:

- `FinalCodes/psoMC_code.py`, `MCVelocity`: the main bug, described below.
- `FinalCodes/psoMC_code.py`, `update_particles`: the global best was stored as
  a view into the personal-best array, so earlier entries of the history used
  for the convergence frames changed as the swarm improved. It now stores a
  copy. The search itself was not affected.
- `PSOeff.py`, `MCVel` (an early, unused draft): it compared the energy of a
  position with the "energy" of a velocity, always used the PSO velocity
  instead of each candidate, never added its random candidates, returned a
  position, and could not run. The routine is now corrected, but the rest of
  that script is still an unfinished draft (its objective function expects a
  molecule), so it does not run as written.
- New: `tests/`, `experiments/` and `figures_mcvelocity_fix/`.

**What was wrong.** In `FinalCodes/psoMC_code.py`, `MCVelocity` was meant to
pick, for each particle, the best of 11 candidate velocities (the PSO velocity
plus 10 random perturbations). Positions and velocities have shape
`(2, n_particles)`, but the scoring loop iterated over the two rows (all x
values, then all y values) rather than the particles. Each candidate was
therefore scored on two meaningless points, and `np.any` then accepted or
rejected one candidate for the whole swarm. In a test on random swarms the
original version gave about 47% of particles a worse position than their
plain PSO velocity would have. The random perturbations also took their
shape from the global `n_particles` instead of `X.shape[1]`.

**The fix.** Each particle is now scored at its own position, and the best
candidate is kept separately for each particle, starting from a copy of the
PSO velocity. `tests/test_mcvelocity.py` checks that no particle's chosen
velocity scores worse than its PSO velocity.

**The thesis.** `ProjectPSO.pdf` and every figure in `FinalCodes/` (including
`PSO.gif` and the `MCPSO_Ackley*.pdf` frames) were produced with the original
code and are left unchanged as the record of the submitted work. The hybrid
was only ever run on the Ackley benchmark, not on the DFT carbon-cluster
landscape, so the PSO and Monte Carlo carbon-cluster results are not affected.

**What a fair comparison shows.** `experiments/compare_pso_mcpso.py` runs plain
PSO and the fixed hybrid over 500 seeds on 2-D Ackley with 15 particles, giving
both the same number of objective-function evaluations (2,715; each hybrid
generation costs 12 evaluations per particle, so PSO runs 12 times as many
generations). Results and figures are in `figures_mcvelocity_fix/`.

- *Thesis settings* (w = 0.8, c1 = c2 = 0.1): plain PSO reached the minimum
  (below 0.01) in 48% of runs but in the other half finished above 1;
  median final value 0.80. The fixed hybrid rarely got that close (2% below
  0.01) but was more consistent: median 0.08, and 94% of runs below 1.
- *Standard settings* (w = 0.7, c1 = c2 = 1.4): plain PSO reached the minimum
  in 99% of runs. The fixed hybrid finished worse than PSO on the same seed in
  99% of runs (median 0.010 against about 1e-10).

So, at equal cost, the hybrid helped only where PSO's own settings were weak,
and a standard PSO configuration did better than either. This is one 2-D
benchmark with one swarm size, so it says nothing general about the method.

## Repository guide

The **`FinalCodes/`** folder holds the versions used to produce the thesis
results. Files at the top level are earlier development scripts kept for history.
Each script is standalone (no cross-imports) and carries a header docstring.

| File | What it is |
|---|---|
| `FinalCodes/PSO_carbon_a.py` | **Canonical PSO** for carbon clusters (sampling → DFT fitness → swarm evolution → plots). |
| `FinalCodes/mc_random2.py` | **Canonical Metropolis MC** for carbon clusters (proposal → DFT → accept/reject → `.xyz` output). |
| `FinalCodes/MC-Ackley.py` | Monte Carlo validated on the **Ackley** benchmark (cheap, no DFT). |
| `FinalCodes/psoMC_code.py` | **MCPSO hybrid** (the contribution), run on Ackley; renders the convergence gif. `MCVelocity` fixed Dec 2026 (see Correction). |
| `tests/test_mcvelocity.py`, `experiments/compare_pso_mcpso.py` | Test of the fixed `MCVelocity`, and the PSO vs MCPSO comparison at equal cost (outputs in `figures_mcvelocity_fix/`). |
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
