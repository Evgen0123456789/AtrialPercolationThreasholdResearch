"""
Z-slice viewer for the analytic test outputs and paired NRRD volumes.

NPZ from analytic_verification.py:
    python -m tests.analytic_slice_viewer tests/analytic_results/cylinder_trial_01.npz

Two NRRD volumes (experimental and theoretical):
    python -m tests.analytic_slice_viewer --experimental-nrrd AWT_test.nrrd \
        --theoretical-nrrd AWT_reference.nrrd

Export a GIF instead of opening the interactive window:
    python -m tests.analytic_slice_viewer <file.npz> --gif sections.gif --fps 8

Colour convention:
    red   = theoretical / analytical
    green = experimental
    yellow = agreement
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def load_npz(path: Path):
    with np.load(path) as data:
        experimental = data["experimental"].astype(np.float32)
        theoretical = data["theoretical"].astype(np.float32)
        valid = data["valid_mask"].astype(bool)
        spacing = tuple(float(x) for x in data["spacing"])
        origin = tuple(float(x) for x in data["origin"])
        form = str(data["form"].item())
        trial = int(data["trial"].item())
    # Grid arrays are ordered (axis0, axis1, axis2); the third axis is sliced.
    return {
        "experimental": experimental,
        "theoretical": theoretical,
        "valid": valid,
        "slice_axis": 2,
        "spacing_h": spacing[1],
        "spacing_v": spacing[0],
        "horizontal_label": "Grid axis 1",
        "vertical_label": "Grid axis 0",
        "title": f"{form}, trial {trial}",
        "metadata": f"Grid origin={origin}, spacing={spacing}",
    }


def load_nrrd_pair(experimental_path: Path, theoretical_path: Path):
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise RuntimeError(
            "SimpleITK is required to read NRRD. Install it in the active environment."
        ) from exc

    exp_img = sitk.ReadImage(str(experimental_path))
    true_img = sitk.ReadImage(str(theoretical_path))

    same_geometry = (
        exp_img.GetSize() == true_img.GetSize()
        and np.allclose(exp_img.GetSpacing(), true_img.GetSpacing(), rtol=0, atol=1e-6)
        and np.allclose(exp_img.GetOrigin(), true_img.GetOrigin(), rtol=0, atol=1e-5)
        and np.allclose(exp_img.GetDirection(), true_img.GetDirection(), rtol=0, atol=1e-6)
    )
    if not same_geometry:
        raise ValueError(
            "The two NRRD volumes have different geometry "
            "(size/spacing/origin/direction). Resample one onto the other's grid first."
        )

    experimental = sitk.GetArrayFromImage(exp_img).astype(np.float32)  # z,y,x
    theoretical = sitk.GetArrayFromImage(true_img).astype(np.float32)  # z,y,x
    valid = np.isfinite(experimental) & np.isfinite(theoretical) & (theoretical > 0)

    spacing_x, spacing_y, spacing_z = exp_img.GetSpacing()
    return {
        "experimental": experimental,
        "theoretical": theoretical,
        "valid": valid,
        "slice_axis": 0,
        "spacing_h": float(spacing_x),
        "spacing_v": float(spacing_y),
        "horizontal_label": "X",
        "vertical_label": "Y",
        "title": f"{experimental_path.name} vs {theoretical_path.name}",
        "metadata": (
            f"NRRD origin={exp_img.GetOrigin()}, "
            f"spacing={exp_img.GetSpacing()}, direction={exp_img.GetDirection()}"
        ),
    }


def take_slice(volume: np.ndarray, axis: int, k: int) -> np.ndarray:
    return volume[:, :, k] if axis == 2 else volume[k, :, :]


def make_rgb(exp_slice, true_slice, valid_slice, vmax):
    rgb = np.zeros((*exp_slice.shape, 3), dtype=np.float32)
    rgb[..., 0] = np.clip(np.nan_to_num(true_slice, nan=0.0) / vmax, 0.0, 1.0)
    rgb[..., 1] = np.clip(np.nan_to_num(exp_slice, nan=0.0) / vmax, 0.0, 1.0)
    rgb[~valid_slice] = 0.0
    return rgb


def get_limits(experimental, theoretical, valid):
    exp_values = experimental[valid]
    true_values = theoretical[valid]
    vmax = max(
        float(np.percentile(exp_values, 99.5)) if exp_values.size else 1.0,
        float(np.percentile(true_values, 99.5)) if true_values.size else 1.0,
        1e-6,
    )
    error = experimental - theoretical
    error_values = np.abs(error[valid])
    err_lim = max(
        float(np.percentile(error_values, 99.5)) if error_values.size else 1.0,
        1e-6,
    )
    return vmax, err_lim, error


def export_gif(data, path: Path, fps: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    experimental = data["experimental"]
    theoretical = data["theoretical"]
    valid = data["valid"]
    axis = data["slice_axis"]
    nz = experimental.shape[axis]
    vmax, err_lim, error = get_limits(experimental, theoretical, valid)

    def sl(a, k):
        return take_slice(a, axis, k)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    exp0, true0, valid0, err0 = sl(experimental, 0), sl(theoretical, 0), sl(valid, 0), sl(error, 0)
    exp_artist = axes[0].imshow(np.ma.masked_where(~valid0, exp0), cmap="Greens",
                                vmin=0, vmax=vmax, origin="lower")
    true_artist = axes[1].imshow(np.ma.masked_where(~valid0, true0), cmap="Reds",
                                 vmin=0, vmax=vmax, origin="lower")
    overlay_artist = axes[2].imshow(make_rgb(exp0, true0, valid0, vmax), origin="lower")
    error_artist = axes[3].imshow(np.ma.masked_where(~valid0, err0), cmap="coolwarm",
                                  vmin=-err_lim, vmax=err_lim, origin="lower")

    axes[0].set_title("Experimental AWT (green)")
    axes[1].set_title("Analytic AWT (red)")
    axes[2].set_title("Overlay (yellow = agreement)")
    axes[3].set_title("Signed error, mm")
    for ax in axes:
        ax.set_xlabel(f"{data['horizontal_label']} (mm; Δ={data['spacing_h']:g})")
        ax.set_ylabel(f"{data['vertical_label']} (mm; Δ={data['spacing_v']:g})")
    fig.suptitle(data["title"])

    def update(k):
        exp_s, true_s, valid_s, err_s = (
            sl(experimental, k), sl(theoretical, k), sl(valid, k), sl(error, k)
        )
        exp_artist.set_data(np.ma.masked_where(~valid_s, exp_s))
        true_artist.set_data(np.ma.masked_where(~valid_s, true_s))
        overlay_artist.set_data(make_rgb(exp_s, true_s, valid_s, vmax))
        error_artist.set_data(np.ma.masked_where(~valid_s, err_s))
        fig.suptitle(f"{data['title']} — Z slice {k}/{nz - 1}")
        return exp_artist, true_artist, overlay_artist, error_artist

    animation = FuncAnimation(fig, update, frames=nz, interval=1000 / fps, blit=False)
    animation.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def interactive_viewer(data):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider

    experimental = data["experimental"]
    theoretical = data["theoretical"]
    valid = data["valid"]
    axis = data["slice_axis"]
    nz = experimental.shape[axis]
    vmax, err_lim, error = get_limits(experimental, theoretical, valid)
    initial = nz // 2

    def sl(a, k):
        return take_slice(a, axis, k)

    fig, axes = plt.subplots(1, 4, figsize=(17, 5))
    fig.subplots_adjust(bottom=0.20, wspace=0.28, top=0.83)
    exp0, true0, valid0, err0 = sl(experimental, initial), sl(theoretical, initial), sl(valid, initial), sl(error, initial)
    exp_artist = axes[0].imshow(np.ma.masked_where(~valid0, exp0), cmap="Greens",
                                vmin=0, vmax=vmax, origin="lower")
    true_artist = axes[1].imshow(np.ma.masked_where(~valid0, true0), cmap="Reds",
                                 vmin=0, vmax=vmax, origin="lower")
    overlay_artist = axes[2].imshow(make_rgb(exp0, true0, valid0, vmax), origin="lower")
    error_artist = axes[3].imshow(np.ma.masked_where(~valid0, err0), cmap="coolwarm",
                                  vmin=-err_lim, vmax=err_lim, origin="lower")

    axes[0].set_title("Experimental AWT\nGreen")
    axes[1].set_title("Analytic AWT\nRed")
    axes[2].set_title("Overlay\nYellow = agreement")
    axes[3].set_title("Experimental − analytic\nmm")
    for ax in axes:
        ax.set_xlabel(f"{data['horizontal_label']} (mm; Δ={data['spacing_h']:g})")
        ax.set_ylabel(f"{data['vertical_label']} (mm; Δ={data['spacing_v']:g})")
    fig.colorbar(exp_artist, ax=axes[0], fraction=0.046, pad=0.04, label="mm")
    fig.colorbar(true_artist, ax=axes[1], fraction=0.046, pad=0.04, label="mm")
    fig.colorbar(error_artist, ax=axes[3], fraction=0.046, pad=0.04, label="mm")
    fig.suptitle(data["title"] + f" — Z slice {initial}/{nz - 1}")

    slider_ax = fig.add_axes([0.18, 0.07, 0.64, 0.035])
    z_slider = Slider(slider_ax, "Z index", 0, nz - 1, valinit=initial, valstep=1)

    def update(_value):
        k = int(z_slider.val)
        exp_s, true_s, valid_s, err_s = (
            sl(experimental, k), sl(theoretical, k), sl(valid, k), sl(error, k)
        )
        exp_artist.set_data(np.ma.masked_where(~valid_s, exp_s))
        true_artist.set_data(np.ma.masked_where(~valid_s, true_s))
        overlay_artist.set_data(make_rgb(exp_s, true_s, valid_s, vmax))
        error_artist.set_data(np.ma.masked_where(~valid_s, err_s))
        fig.suptitle(data["title"] + f" — Z slice {k}/{nz - 1}")
        fig.canvas.draw_idle()

    z_slider.on_changed(update)
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("npz", nargs="?", type=Path)
    parser.add_argument("--experimental-nrrd", type=Path)
    parser.add_argument("--theoretical-nrrd", type=Path)
    parser.add_argument("--gif", type=Path, default=None)
    parser.add_argument("--fps", type=int, default=8)
    args = parser.parse_args()

    if args.npz is not None:
        if args.experimental_nrrd or args.theoretical_nrrd:
            parser.error("Use either an NPZ input or a pair of NRRD files, not both.")
        data = load_npz(args.npz)
    elif args.experimental_nrrd and args.theoretical_nrrd:
        data = load_nrrd_pair(args.experimental_nrrd, args.theoretical_nrrd)
    else:
        parser.error("Specify an NPZ file or both --experimental-nrrd and --theoretical-nrrd.")

    print(data["metadata"])
    if args.gif:
        export_gif(data, args.gif, fps=max(1, args.fps))
        print(f"GIF saved to {args.gif}")
    else:
        interactive_viewer(data)


if __name__ == "__main__":
    main()
