"""Plain PSO vs the MCPSO hybrid on the 2-D Ackley function, at equal cost.

Added Dec 2026 alongside the MCVelocity fix. It compares three methods over many
seeds, each given the same number of objective-function evaluations:

  PSO            plain PSO, the same update rule as FinalCodes/psoMC_code.py
  MCPSO (fixed)  the hybrid with the corrected per-particle MCVelocity
  MCPSO (orig.)  the hybrid with the original MCVelocity, as used for the thesis

Evaluations are counted by wrapping the objective function, so the budget
includes every candidate velocity the hybrid tries. Each fixed-hybrid
generation costs 12 evaluations per particle (1 PSO velocity + 10 MC
candidates, then 1 for the new position), so plain PSO gets 12 times as many
generations. The original MCVelocity scored only two points per candidate, so
it is run with the thesis's 15 generations and compared with PSO at its own,
smaller evaluation count.

summary.csv: final best value per method (median, quartiles, mean, share of
runs below 0.01 and 0.1). paired.csv: MCPSO minus PSO on the same seeds (same
initial swarm) at equal evaluations; negative differences favour MCPSO.

Run from the repository root:
    python experiments/compare_pso_mcpso.py
Writes figures and a summary table to figures_mcvelocity_fix/.
"""

import csv
import os
import subprocess
import sys
import types

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "FinalCodes"))
import psoMC_code as fixed  # noqa: E402

OUT = os.path.join(ROOT, "figures_mcvelocity_fix")

N_SEEDS = 500
N_PARTICLES = 15
HYBRID_GENERATIONS = 15          # thesis setting (psoMC_code.py __main__)
MC_CANDIDATES = 10               # n inside MCVelocity
TOLS = (1e-2, 1e-1)              # report the share of runs ending below these Ackley values

SETTINGS = {
    "thesis": dict(w=0.8, c1=0.1, c2=0.1),
    "standard": dict(w=0.7, c1=1.4, c2=1.4),
}


def load_original_module():
    """Load the pre-fix psoMC_code.py from the first commit, for reference runs."""
    src = subprocess.run(
        ["git", "-C", ROOT, "show", "02d2242:FinalCodes/psoMC_code.py"],
        capture_output=True, text=True, check=True,
    ).stdout
    mod = types.ModuleType("psoMC_code_original")
    exec(compile(src, "psoMC_code_original", "exec"), mod.__dict__)
    mod.n_particles = N_PARTICLES   # the original reads this global
    return mod


class Counter:
    """Counts evaluated points; replaces the module's objective_function."""

    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, x, y):
        self.n += np.size(x)
        return self.f(x, y)


def run(seed, w, c1, c2, generations, mc_module=None):
    """One run. mc_module=None gives plain PSO; otherwise its MCVelocity is used.

    Mirrors update_particles() in psoMC_code.py (same initialisation, scalar
    r1, r2, unbounded positions), but stores copies of gbest and returns
    (evaluations, best value) after every generation.
    """
    f = fixed.objective_function
    counter = Counter(f)
    if mc_module is not None:
        mc_module.objective_function = counter

    np.random.seed(seed)
    V = np.random.randn(2, N_PARTICLES) * 0.1
    X = np.random.rand(2, N_PARTICLES) * 10

    pbest = X.copy()
    pbest_obj = counter(X[0], X[1])
    gbest = pbest[:, pbest_obj.argmin()].copy()
    trace = [(counter.n, pbest_obj.min())]

    for _ in range(generations):
        r1, r2 = np.random.rand(2)
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest.reshape(-1, 1) - X)
        if mc_module is not None:
            dx = 0.2 * (abs(V[0]) + abs(V[1]))
            V = mc_module.MCVelocity(X, V, w, c1, c2, gbest, pbest, dx)
        X = X + V
        obj = counter(X[0], X[1])
        improved = obj <= pbest_obj
        pbest[:, improved] = X[:, improved]
        pbest_obj = np.minimum(pbest_obj, obj)
        gbest = pbest[:, pbest_obj.argmin()].copy()
        trace.append((counter.n, pbest_obj.min()))

    if mc_module is not None:
        mc_module.objective_function = f
    return np.array(trace)


def best_at(trace, budget):
    """Best value found within the first `budget` evaluations."""
    return trace[trace[:, 0] <= budget, 1].min()


def main():
    from scipy.stats import wilcoxon
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT, exist_ok=True)
    original = load_original_module()

    evals_per_gen = (MC_CANDIDATES + 2) * N_PARTICLES
    budget = N_PARTICLES + HYBRID_GENERATIONS * evals_per_gen
    pso_generations = (budget - N_PARTICLES) // N_PARTICLES

    rows, paired, all_finals = [], [], {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (name, p) in zip(axes, SETTINGS.items()):
        traces = {"PSO": [], "MCPSO (fixed)": [], "MCPSO (original)": []}
        for s in range(N_SEEDS):
            traces["PSO"].append(run(s, **p, generations=pso_generations))
            traces["MCPSO (fixed)"].append(run(s, **p, generations=HYBRID_GENERATIONS, mc_module=fixed))
            traces["MCPSO (original)"].append(run(s, **p, generations=HYBRID_GENERATIONS, mc_module=original))

        # The original MCVelocity scored only 2 points per candidate (the x and
        # y rows), so its 15 generations used fewer evaluations. It is compared
        # with PSO at its own, smaller budget.
        used = {k: int(v[0][-1, 0]) for k, v in traces.items()}
        assert used["PSO"] == used["MCPSO (fixed)"] == budget, used
        finals = {k: np.array([best_at(t, used[k]) for t in v]) for k, v in traces.items()}
        all_finals[name] = (finals, used)
        for k, v in finals.items():
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            rows.append(dict(setting=name, method=k, seeds=N_SEEDS, evaluations=used[k],
                             median=med, q1=q1, q3=q3, mean=v.mean(),
                             **{f"share_below_{t:g}": np.mean(v < t) for t in TOLS}))

        # paired comparison on the same seeds (same initial swarm), at equal budget
        for k in ("MCPSO (fixed)", "MCPSO (original)"):
            pso_same = np.array([best_at(t, used[k]) for t in traces["PSO"]])
            d = finals[k] - pso_same
            p_val = wilcoxon(finals[k], pso_same).pvalue if np.any(d != 0) else 1.0
            paired.append(dict(setting=name, comparison=f"{k} minus PSO", seeds=N_SEEDS,
                               evaluations=used[k], median_difference=np.median(d),
                               mean_difference=d.mean(), share_mcpso_better=np.mean(d < 0),
                               share_pso_better=np.mean(d > 0), wilcoxon_p=p_val))

        # median best-so-far against evaluations, with interquartile band
        grid = np.linspace(N_PARTICLES, budget, 200)
        for k, style in zip(traces, ["-", "--", ":"]):
            g_k = grid[grid <= used[k]]
            curves = np.array([[best_at(t, g) for g in g_k] for t in traces[k]])
            q1, med, q3 = np.percentile(curves, [25, 50, 75], axis=0)
            ax.plot(g_k, med, style, label=k)
            ax.fill_between(g_k, q1, q3, alpha=0.2)
        ax.set_yscale("log")
        ax.set_xlabel("Objective-function evaluations")
        ax.set_title(f"{name}: w={p['w']}, c1=c2={p['c1']}")
    axes[0].set_ylabel("Best Ackley value so far (median, IQR)")
    axes[0].legend()
    fig.suptitle(f"PSO vs MCPSO on Ackley, {N_PARTICLES} particles, {N_SEEDS} seeds, equal evaluations")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pso_vs_mcpso_convergence.png"), dpi=200)
    fig.savefig(os.path.join(OUT, "pso_vs_mcpso_convergence.pdf"))

    # distribution of the final best value: PSO at thesis settings is bimodal,
    # which the median curve above hides
    fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (name, (finals, used)) in zip(axes2, all_finals.items()):
        for k, style in zip(finals, ["-", "--", ":"]):
            v = np.sort(np.maximum(finals[k], 1e-12))
            ax.step(v, np.arange(1, len(v) + 1) / len(v), style, where="post",
                    label=f"{k} ({used[k]} evals)")
        ax.set_xscale("log")
        ax.set_xlabel("Final best Ackley value (values below 1e-12 shown at 1e-12)")
        p = SETTINGS[name]
        ax.set_title(f"{name}: w={p['w']}, c1=c2={p['c1']}")
    axes2[0].set_ylabel("Share of runs at or below this value")
    axes2[0].legend(loc="lower right")
    fig2.suptitle(f"Final results over {N_SEEDS} seeds (cumulative distribution)")
    fig2.tight_layout()
    fig2.savefig(os.path.join(OUT, "pso_vs_mcpso_final_values.png"), dpi=200)
    fig2.savefig(os.path.join(OUT, "pso_vs_mcpso_final_values.pdf"))

    for fname, table in (("summary.csv", rows), ("paired.csv", paired)):
        with open(os.path.join(OUT, fname), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(table[0]))
            wr.writeheader()
            wr.writerows(table)
        for r in table:
            print({k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
