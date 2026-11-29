"""Deterministic fast-sweeping solver for the coupled AWT trajectory PDEs.

Drop-in replacement for WallThicknessTools/PairedDEMethod.py.

Array axes and spacing must use the same order. In AWT_pipeline.py both are
(Z, Y, X): SimpleITK GetArrayFromImage() produces z,y,x arrays and the
pipeline reverses GetSpacing() before passing spacing here.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from numba import njit


@njit(cache=True)
def _gauss_seidel_sweep(
    distance: np.ndarray,
    tz: np.ndarray,
    ty: np.ndarray,
    tx: np.ndarray,
    active_mask: np.ndarray,
    update_indices: np.ndarray,
    order: np.ndarray,
    hz: float,
    hy: float,
    hx: float,
    eps: float,
) -> float:
    """One serial in-place upwind Gauss-Seidel sweep in a fixed index order."""
    nz, ny, nx = distance.shape
    max_change = 0.0

    for q in range(order.size):
        p = order[q]
        i = update_indices[p, 0]
        j = update_indices[p, 1]
        k = update_indices[p, 2]

        gz = tz[i, j, k]
        gy = ty[i, j, k]
        gx = tx[i, j, k]

        # Select the upwind neighbour independently along each array axis.
        denom = 0.0
        numer = 0.0

        if gz > eps:
            ni = i - 1
            if ni >= 0 and active_mask[ni, j, k]:
                w = gz / hz
                denom += w
                numer += w * distance[ni, j, k]
        elif gz < -eps:
            ni = i + 1
            if ni < nz and active_mask[ni, j, k]:
                w = -gz / hz
                denom += w
                numer += w * distance[ni, j, k]

        if gy > eps:
            nj = j - 1
            if nj >= 0 and active_mask[i, nj, k]:
                w = gy / hy
                denom += w
                numer += w * distance[i, nj, k]
        elif gy < -eps:
            nj = j + 1
            if nj < ny and active_mask[i, nj, k]:
                w = -gy / hy
                denom += w
                numer += w * distance[i, nj, k]

        if gx > eps:
            nk = k - 1
            if nk >= 0 and active_mask[i, j, nk]:
                w = gx / hx
                denom += w
                numer += w * distance[i, j, nk]
        elif gx < -eps:
            nk = k + 1
            if nk < nx and active_mask[i, j, nk]:
                w = -gx / hx
                denom += w
                numer += w * distance[i, j, nk]

        if denom > eps:
            new_value = (1.0 + numer) / denom
            old_value = distance[i, j, k]
            distance[i, j, k] = new_value
            change = abs(new_value - old_value)
            if change > max_change:
                max_change = change

    return max_change


def _as_indices(indices: np.ndarray, name: str, shape: Tuple[int, int, int]) -> np.ndarray:
    arr = np.asarray(indices)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.int32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3); got {arr.shape}")
    arr = arr.astype(np.int32, copy=False)
    if np.any(arr < 0) or np.any(arr >= np.asarray(shape, dtype=np.int32)):
        raise ValueError(f"{name} contains indices outside volume shape {shape}")
    return np.unique(arr, axis=0)


def _merge_indices(*arrays: np.ndarray) -> np.ndarray:
    nonempty = [a for a in arrays if a.size]
    if not nonempty:
        return np.empty((0, 3), dtype=np.int32)
    return np.unique(np.concatenate(nonempty, axis=0), axis=0).astype(np.int32, copy=False)


def _build_sweep_orders(indices: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Build the eight coordinate-orderings used by 3-D fast sweeping."""
    z = indices[:, 0]
    y = indices[:, 1]
    x = indices[:, 2]
    orders = []
    for sz in (1, -1):
        for sy in (1, -1):
            for sx in (1, -1):
                # lexsort's last key is primary: Z, then Y, then X.
                order = np.lexsort((sx * x, sy * y, sz * z)).astype(np.int32)
                orders.append(order)
    return tuple(orders)


def _solve_distance_in_place(
    grad_direction: Tuple[np.ndarray, np.ndarray, np.ndarray],
    active_indices: np.ndarray,
    update_indices: np.ndarray,
    shape: Tuple[int, int, int],
    spacing: Tuple[float, float, float],
    max_cycles: int,
    tol: float,
) -> Tuple[np.ndarray, int, float]:
    """Solve one trajectory PDE using deterministic 8-direction fast sweeping."""
    distance = np.zeros(shape, dtype=np.float64)
    if update_indices.size == 0:
        return distance, 0, 0.0

    gz, gy, gx = grad_direction
    magnitude = np.sqrt(gz * gz + gy * gy + gx * gx)
    tz = np.zeros(shape, dtype=np.float64)
    ty = np.zeros(shape, dtype=np.float64)
    tx = np.zeros(shape, dtype=np.float64)
    valid = magnitude > 1e-10
    tz[valid] = gz[valid] / magnitude[valid]
    ty[valid] = gy[valid] / magnitude[valid]
    tx[valid] = gx[valid] / magnitude[valid]

    active_mask = np.zeros(shape, dtype=np.bool_)
    if active_indices.size:
        active_mask[active_indices[:, 0], active_indices[:, 1], active_indices[:, 2]] = True

    orders = _build_sweep_orders(update_indices)
    hz, hy, hx = (float(v) for v in spacing)
    eps = 1e-12
    residual = np.inf

    for cycle in range(1, max_cycles + 1):
        residual = 0.0
        # Sequential in-place updates are intentional. Each pass has a
        # deterministic lexicographic order; all eight sweep directions are
        # applied so that no global coordinate direction is privileged.
        for order in orders:
            change = _gauss_seidel_sweep(
                distance, tz, ty, tx, active_mask, update_indices, order,
                hz, hy, hx, eps,
            )
            if change > residual:
                residual = change
        if residual <= tol:
            return distance, cycle, float(residual)

    return distance, max_cycles, float(residual)


def compute_wall_thickness_interior(
    grad: Tuple[np.ndarray, np.ndarray, np.ndarray],
    interior_indices: np.ndarray,
    episurface_indices: np.ndarray,
    endosurface_indices: np.ndarray,
    spacing: Tuple[float, float, float],
    max_cycles: int = 200,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, Dict[str, Tuple[float, str]]]:
    """Compute AWT = D_epi + D_endo on the wall's interior nodes.

    Boundary convention matches AWT_pipeline.py:
      * phi=100 on epicardial surface;
      * phi=300 on endocardial surface;
      * grad is ordered (dphi/dz, dphi/dy, dphi/dx);
      * spacing is ordered (hz, hy, hx).

    D_epi is zero on the epicardium and is propagated in +T direction.
    D_endo is zero on the endocardium and is propagated in -T direction.

    Updates remain in-place Gauss-Seidel, but are serial and swept in all
    eight coordinate orderings. `prange` must not be used for an in-place
    stencil because neighbour reads can race with writes.
    """
    if len(grad) != 3:
        raise ValueError("grad must be (gz, gy, gx)")

    gz, gy, gx = (np.asarray(v, dtype=np.float64) for v in grad)
    shape = gz.shape
    if gy.shape != shape or gx.shape != shape:
        raise ValueError("All three gradient components must have identical shapes")
    if len(shape) != 3:
        raise ValueError(f"Expected a 3-D field, got shape {shape}")
    if len(spacing) != 3 or any((not np.isfinite(s) or s <= 0) for s in spacing):
        raise ValueError("spacing must contain three positive finite values in Z,Y,X order")
    if max_cycles < 1 or tol <= 0:
        raise ValueError("max_cycles must be >= 1 and tol must be > 0")

    interior = _as_indices(interior_indices, "interior_indices", shape)
    epi = _as_indices(episurface_indices, "episurface_indices", shape)
    endo = _as_indices(endosurface_indices, "endosurface_indices", shape)
    active = _merge_indices(interior, epi, endo)

    if interior.size == 0:
        raise ValueError("interior_indices is empty: there are no wall nodes to evaluate")
    if epi.size == 0 or endo.size == 0:
        raise ValueError(
            "One or both surface index sets are empty. Check that the epi/endo "
            "surface masks overlap the computational grid in GridTools.py."
        )

    # Eq. (7): D_epi = 0 at epi; solve through the wall and up to endo.
    d_epi, epi_cycles, epi_residual = _solve_distance_in_place(
        (gz, gy, gx), active,
        _merge_indices(interior, endo), shape, spacing, max_cycles, tol,
    )

    # Eq. (8): -grad(D_endo) dot T = 1, i.e. solve with direction -T;
    # D_endo = 0 at endo; solve through the wall and up to epi.
    d_endo, endo_cycles, endo_residual = _solve_distance_in_place(
        (-gz, -gy, -gx), active,
        _merge_indices(interior, epi), shape, spacing, max_cycles, tol,
    )

    # Return thickness only on wall interior nodes. Surface helper nodes are
    # computational boundary nodes, not myocardial-wall voxels.
    awt = np.zeros(shape, dtype=np.float64)
    zi, yi, xi = interior[:, 0], interior[:, 1], interior[:, 2]
    awt[zi, yi, xi] = d_epi[zi, yi, xi] + d_endo[zi, yi, xi]

    values = awt[zi, yi, xi]
    finite = np.isfinite(values)
    positive = finite & (values > 0.0)
    valid_values = values[positive]
    n_total = int(values.size)
    n_valid = int(valid_values.size)
    zero_or_invalid_pct = 100.0 * (n_total - n_valid) / max(n_total, 1)

    if n_valid:
        stats: Dict[str, Tuple[float, str]] = {
            "[PDE] Mean thickness": (float(np.mean(valid_values)), "mm"),
            "[PDE] Median thickness": (float(np.median(valid_values)), "mm"),
            "[PDE] 25th percentile": (float(np.percentile(valid_values, 25)), "mm"),
            "[PDE] 75th percentile": (float(np.percentile(valid_values, 75)), "mm"),
            "[PDE] 95th percentile": (float(np.percentile(valid_values, 95)), "mm"),
            "[PDE] STD": (float(np.std(valid_values)), "mm"),
        }
    else:
        stats = {
            "[PDE] Mean thickness": (float("nan"), "mm"),
            "[PDE] Median thickness": (float("nan"), "mm"),
            "[PDE] 25th percentile": (float("nan"), "mm"),
            "[PDE] 75th percentile": (float("nan"), "mm"),
            "[PDE] 95th percentile": (float("nan"), "mm"),
            "[PDE] STD": (float("nan"), "mm"),
        }

    stats.update({
        "[PDE] Valid wall nodes": (float(n_valid), "voxels"),
        "[PDE] Zero/invalid wall nodes": (float(zero_or_invalid_pct), "%"),
        "[PDE] Epi sweeps": (float(epi_cycles), "cycles"),
        "[PDE] Epi final update": (float(epi_residual), "mm"),
        "[PDE] Epi converged": (float(epi_residual <= tol), "bool"),
        "[PDE] Endo sweeps": (float(endo_cycles), "cycles"),
        "[PDE] Endo final update": (float(endo_residual), "mm"),
        "[PDE] Endo converged": (float(endo_residual <= tol), "bool"),
    })

    return awt, stats
