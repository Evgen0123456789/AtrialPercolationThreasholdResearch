"""
Analytic verification runner for the atrial wall-thickness PDE.

Run from repository root:
    python -m tests.analytic_verification --output tests/analytic_results --trials 3

Each trial writes:
    <form>_trial_N.npz       - fields for the Z-slice viewer
    histogram_<form>_N.png   - error distributions

The runner uses the repository's Grid and PDE solvers, but constructs exact
Dirichlet data on the outer computational-box faces. The outermost grid layer
is excluded from stencil updates, preventing out-of-bounds Numba accesses.
"""
from __future__ import annotations

import argparse
import gc
import os
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tests.analitics_solutions import Grid
from WallThicknessTools.LaplasSolver import solve_laplace_interior
from WallThicknessTools.PairedDEMethod import compute_wall_thickness_interior


def world_from_indices(grid: Grid, indices: np.ndarray) -> np.ndarray:
    """Map (i,j,k) voxel indices to the same world coordinates as Grid._world_coords."""
    local = indices.astype(np.float64) * np.asarray(grid.spacing, dtype=np.float64)
    return local @ grid.direction + np.asarray(grid.origin, dtype=np.float64)


def wedge_frame(n1: np.ndarray, n2: np.ndarray):
    """
    Return edge axis, boundary-1 ray, boundary-2 ray and the *interior*
    wedge angle for the half-spaces n1.x <= 0 and n2.x <= 0.

    For this convention, angle_between(n1,n2) is the supplementary angle:
        beta = pi - angle_between(n1,n2).
    """
    n1 = np.asarray(n1, dtype=np.float64)
    n2 = np.asarray(n2, dtype=np.float64)
    n1 /= np.linalg.norm(n1)
    n2 /= np.linalg.norm(n2)
    gamma = np.arccos(np.clip(np.dot(n1, n2), -1.0, 1.0))
    edge = np.cross(n1, n2)
    edge_norm = np.linalg.norm(edge)
    if edge_norm < 1e-10:
        raise ValueError("Degenerate dihedral angle: normals are parallel.")
    edge /= edge_norm

    # These rays lie on d1=0 and d2=0, respectively, and point into the
    # intersection d1>=0, d2>=0.
    ray1 = -np.cross(edge, n1)
    ray1 /= np.linalg.norm(ray1)
    ray2 = np.cross(edge, n2)
    ray2 /= np.linalg.norm(ray2)

    # Positive rotation from ray1 to ray2 is measured about -edge.
    orient_axis = -edge
    beta = np.pi - gamma
    return edge, orient_axis, ray1, ray2, beta


def analytic_values(grid: Grid, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (analytic_potential, analytic_thickness) at arbitrary world points.
    Potential is 100 on boundary1 and 300 on boundary2.
    Thickness is nonzero only where points belong to the analytical wall.
    """
    form = grid.form
    if form == "thick_sphere":
        radius = np.linalg.norm(world, axis=-1)
        r_safe = np.maximum(radius, 1e-9)
        potential = 100.0 + 200.0 * (
            1.0 / r_safe - 1.0 / grid.R1
        ) / (1.0 / grid.r2 - 1.0 / grid.R1)
        thickness = np.full(radius.shape, grid.R1 - grid.r2, dtype=np.float64)
        return potential, thickness

    if form == "cylinder":
        axis = np.asarray(grid.axis, dtype=np.float64)
        axis /= np.linalg.norm(axis)
        axial = np.sum(world * axis, axis=-1, keepdims=True)
        radial_vec = world - axial * axis
        radius = np.linalg.norm(radial_vec, axis=-1)
        r_safe = np.maximum(radius, 1e-9)
        potential = 100.0 + 200.0 * (
            np.log(grid.R1 / r_safe) / np.log(grid.R1 / grid.r2)
        )
        thickness = np.full(radius.shape, grid.R1 - grid.r2, dtype=np.float64)
        return potential, thickness

    if form == "thick_plane":
        normal = np.asarray(grid.normal, dtype=np.float64)
        normal /= np.linalg.norm(normal)
        signed = world @ normal
        potential = 200.0 - 100.0 * signed / grid.D
        thickness = np.full(signed.shape, 2.0 * grid.D, dtype=np.float64)
        return potential, thickness

    if form == "dihedral_angle":
        n1 = np.asarray(grid.n1, dtype=np.float64)
        n2 = np.asarray(grid.n2, dtype=np.float64)
        n1 /= np.linalg.norm(n1)
        n2 /= np.linalg.norm(n2)
        edge, orient_axis, ray1, _ray2, beta = wedge_frame(n1, n2)

        radial = world - np.sum(world * edge, axis=-1, keepdims=True) * edge
        theta = np.arctan2(
            np.sum(np.cross(ray1, radial) * orient_axis, axis=-1),
            np.sum(radial * ray1, axis=-1),
        )
        theta = np.mod(theta, 2.0 * np.pi)
        potential = 100.0 + 200.0 * theta / beta
        radius = np.linalg.norm(radial, axis=-1)
        thickness = radius * beta
        return potential, thickness

    raise ValueError(f"Unknown geometry: {form}")


def outer_shell_indices(shape: tuple[int, int, int]) -> np.ndarray:
    """Indices on the six outer faces; unique corners/edges are removed."""
    nx, ny, nz = shape
    mask = np.zeros(shape, dtype=bool)
    mask[0, :, :] = True
    mask[-1, :, :] = True
    mask[:, 0, :] = True
    mask[:, -1, :] = True
    mask[:, :, 0] = True
    mask[:, :, -1] = True
    return np.argwhere(mask)


def build_trial_grid(form: str, shape: tuple[int, int, int], trial: int) -> Grid:
    spacing = (0.5, 0.5, 0.5)
    origin = tuple(-0.5 * n * s for n, s in zip(shape, spacing))

    if form == "thick_sphere":
        r2 = np.random.uniform(15.0, 25.0)
        R1 = r2 + np.random.uniform(15.0, 25.0)
        return Grid(form=form, shape=shape, spacing=spacing, origin=origin, r2=r2, R1=R1)

    if form == "cylinder":
        r2 = np.random.uniform(15.0, 25.0)
        R1 = r2 + np.random.uniform(10.0, 20.0)
        axis = np.random.randn(3)
        return Grid(form=form, shape=shape, spacing=spacing, origin=origin,
                    r2=r2, R1=R1, axis=axis)

    if form == "thick_plane":
        D = np.random.uniform(15.0, 25.0)
        normal = np.random.randn(3)
        return Grid(form=form, shape=shape, spacing=spacing, origin=origin,
                    D=D, normal=normal)

    if form == "dihedral_angle":
        # alpha is the desired *interior opening angle* of the wedge.
        alpha = np.random.uniform(np.pi / 6.0, 5.0 * np.pi / 6.0)
        n1 = np.random.randn(3)
        n1 /= np.linalg.norm(n1)
        v = np.random.randn(3)
        v -= np.dot(v, n1) * n1
        v /= np.linalg.norm(v)

        # The intersection d1>=0,d2>=0 has opening alpha when the angle
        # between the normals is pi-alpha.
        n2 = -np.cos(alpha) * n1 + np.sin(alpha) * v
        return Grid(form=form, shape=shape, spacing=spacing, origin=origin,
                    alpha=alpha, n1=n1, n2=n2)

    raise ValueError(form)


def make_histogram(
    empirical: np.ndarray,
    theoretical: np.ndarray,
    valid: np.ndarray,
    out_path: Path,
    title: str,
) -> dict[str, float]:
    exp = empirical[valid].astype(np.float64)
    true = theoretical[valid].astype(np.float64)
    error = exp - true
    abs_error = np.abs(error)
    rel_error = abs_error / np.maximum(np.abs(true), 1e-12) * 100.0

    # Keep zero experimental values: they are genuine failures, not missing data.
    metrics = {
        "n": int(error.size),
        "bias_mm": float(np.mean(error)),
        "mae_mm": float(np.mean(abs_error)),
        "rmse_mm": float(np.sqrt(np.mean(error ** 2))),
        "median_abs_mm": float(np.median(abs_error)),
        "p95_abs_mm": float(np.percentile(abs_error, 95)),
        "mean_abs_rel_pct": float(np.mean(rel_error)),
        "median_abs_rel_pct": float(np.median(rel_error)),
        "p95_abs_rel_pct": float(np.percentile(rel_error, 95)),
        "zero_prediction_pct": float(np.mean(exp <= 0.0) * 100.0),
    }

    err_lim = max(float(np.percentile(abs_error, 99.5)), 1e-6)
    rel_lim = max(float(np.percentile(rel_error, 99.5)), 1e-6)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].hist(error, bins=100, range=(-err_lim, err_lim), density=True)
    axes[0].axvline(0.0, linewidth=1.2, linestyle="--")
    axes[0].set_title("Signed error (experimental − true)")
    axes[0].set_xlabel("Error, mm")
    axes[0].set_ylabel("Probability density")
    axes[0].text(
        0.02, 0.96,
        f"bias = {metrics['bias_mm']:.3f} mm\n"
        f"MAE = {metrics['mae_mm']:.3f} mm\n"
        f"RMSE = {metrics['rmse_mm']:.3f} mm",
        transform=axes[0].transAxes, va="top",
    )

    axes[1].hist(rel_error, bins=100, range=(0.0, rel_lim), density=True)
    axes[1].set_title("Absolute relative error")
    axes[1].set_xlabel("Absolute error, %")
    axes[1].set_ylabel("Probability density")
    axes[1].text(
        0.02, 0.96,
        f"median = {metrics['median_abs_rel_pct']:.2f}%\n"
        f"p95 = {metrics['p95_abs_rel_pct']:.2f}%\n"
        f"zero predictions = {metrics['zero_prediction_pct']:.2f}%",
        transform=axes[1].transAxes, va="top",
    )

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return metrics


def run_trial(form: str, shape: tuple[int, int, int], trial: int, output: Path):
    print(f"\n[{form}] trial {trial + 1}")
    grid = build_trial_grid(form, shape, trial)

    # Exact thickness on wall voxels only.
    wall_indices = np.argwhere(grid.wall_mask)
    wall_world = world_from_indices(grid, wall_indices)
    _, wall_true_thickness = analytic_values(grid, wall_world)
    theoretical = np.zeros(grid.shape, dtype=np.float32)
    theoretical[tuple(wall_indices.T)] = wall_true_thickness.astype(np.float32)

    # The outer faces of the finite computational box are Dirichlet boundaries
    # carrying the exact analytical potential. They are never stencil unknowns.
    shell_indices = outer_shell_indices(grid.shape)
    shell_world = world_from_indices(grid, shell_indices)
    shell_phi, _ = analytic_values(grid, shell_world)

    u_field = np.zeros(grid.shape, dtype=np.float64)
    u_field[grid.wall_mask] = 200.0
    u_field[grid.boundary1_mask] = 100.0
    u_field[grid.boundary2_mask] = 300.0

    shell_key = tuple(shell_indices.T)
    shell_values = shell_phi.astype(np.float64)
    shell_values[grid.boundary1_mask[shell_key]] = 100.0
    shell_values[grid.boundary2_mask[shell_key]] = 300.0
    u_field[shell_key] = shell_values

    safe = np.zeros(grid.shape, dtype=bool)
    safe[1:-1, 1:-1, 1:-1] = True

    interior_mask = grid.wall_mask & safe
    interior_indices = np.argwhere(interior_mask).astype(np.int32)
    surf1_indices = np.argwhere(grid.boundary1_mask & safe).astype(np.int32)
    surf2_indices = np.argwhere(grid.boundary2_mask & safe).astype(np.int32)

    if len(interior_indices) < 100:
        print("Skipping: too few interior nodes.")
        return None

    u_field, grad_field, laplace_stats = solve_laplace_interior(
        u_field,
        interior_indices,
        grid.spacing,
        max_iter=10000,
        tol=1e-5,
        verbose=True,
    )

    empirical, thickness_stats = compute_wall_thickness_interior(
        grad_field,
        interior_indices,
        surf1_indices,
        surf2_indices,
        grid.spacing,
    )

    # Do NOT discard empirical==0. A zero value is an error that must appear
    # in the histogram. Only exclude the outer computational shell.
    valid = grid.wall_mask & safe & (theoretical > 0) & np.isfinite(empirical)

    stem = f"{form}_trial_{trial + 1:02d}"
    npz_path = output / f"{stem}.npz"
    np.savez_compressed(
        npz_path,
        experimental=empirical.astype(np.float32),
        theoretical=theoretical,
        wall_mask=grid.wall_mask.astype(np.uint8),
        valid_mask=valid.astype(np.uint8),
        spacing=np.asarray(grid.spacing, dtype=np.float32),
        origin=np.asarray(grid.origin, dtype=np.float32),
        form=np.asarray(form),
        trial=np.asarray(trial + 1),
    )

    hist_path = output / f"histogram_{stem}.png"
    metrics = make_histogram(
        empirical, theoretical, valid, hist_path,
        f"{form} — trial {trial + 1}",
    )
    log = logging.getLogger(__name__)
    log.info("Histogram: %s", hist_path)
    log.info("Slice data: %s", npz_path)
    log.info("Metrics: %s", metrics)
    log.info("Laplace stats: %s", laplace_stats)
    log.info("Thickness stats: %s", thickness_stats)

    del grid, wall_indices, wall_world, theoretical, u_field, grad_field, empirical
    gc.collect()
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("tests/tests/analytic_results"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument(
        "--forms", nargs="+",
        default=["thick_sphere", "cylinder", "thick_plane", "dihedral_angle"],
        choices=["thick_sphere", "cylinder", "thick_plane", "dihedral_angle"],
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(
        filename=args.output / "run.log",
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    log = logging.getLogger(__name__)

    np.random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    shape = (args.size, args.size, args.size)
    summary = {}

    for form in args.forms:
        form_metrics = []
        for trial in range(args.trials):
            metrics = run_trial(form, shape, trial, args.output)
            if metrics is not None:
                form_metrics.append(metrics)
                log.info("%s trial %d: %s", form, trial + 1, metrics)
        if form_metrics:
            means = {k: float(np.mean([m[k] for m in form_metrics]))
                     for k in form_metrics[0] if k != "n"}
            summary[form] = {"n_trials": len(form_metrics), "mean": means}
            log.info("%s summary: %s", form, means)

    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

if __name__ == "__main__":
    main()
