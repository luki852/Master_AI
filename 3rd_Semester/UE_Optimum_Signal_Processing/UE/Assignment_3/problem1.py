"""Grid search and likelihood plots for Exercise 1."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    output = Path(__file__).resolve().parent
    rng = np.random.default_rng(42)
    grid = np.linspace(0.01, 40, 4000)
    x = rng.normal(0, 3, 100)
    mle = np.mean(x**2)
    log_likelihood = -x.size / 2 * (np.log(2 * np.pi * grid) + mle / grid)
    j = np.argmax(log_likelihood)
    likelihood = np.exp(log_likelihood)
    print(f"1(c): MLE={mle:.9f}, grid={grid[j]:.2f}, L={likelihood[j]:.9e}")

    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    ax.plot(grid, likelihood, label="Likelihood")
    ax.plot(grid[j], likelihood[j], "o", label=f"Grid maximum at {grid[j]:.2f}")
    ax.set(xlim=(0, 25), xlabel=r"Candidate variance $v$", ylabel=r"$p(\mathbf{x};v)$")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(output / "likelihood_1c.png", dpi=160)
    plt.close(fig)

    samples = rng.normal(0, 3, (10, 10))
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for run, row in enumerate(samples, 1):
        mle = np.mean(row**2)
        likelihood = np.exp(-row.size / 2 * (np.log(2 * np.pi * grid) + mle / grid))
        j = np.argmax(likelihood)
        print(f"1(d), Lauf {run:2}: MLE={mle:.6f}, grid={grid[j]:.2f}")
        line, = ax.plot(grid, likelihood, label=f"Run {run}")
        ax.plot(grid[j], likelihood[j], "o", color=line.get_color(), markersize=4)
    ax.axvline(9, color="black", linestyle="--", linewidth=1, label=r"$\sigma^2=9$")
    ax.set(xlim=(0, 40), xlabel=r"Candidate variance $v$", ylabel=r"$p(\mathbf{x};v)$")
    ax.set_yscale("log")
    ax.set_ylim(1e-14, 8e-10)
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.savefig(output / "likelihood_1d.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
