"""Offline Matplotlib visualization helpers (no cloud APIs or live map tiles)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from .dispatch import POLICY_LABELS, DispatchSession
from .scenarios import GRID_SIZE, STEP_MINUTES, TerrainLayers
from .simulation import BARRIER, BURNED_OUT, BURNING, FIRELINE, UNBURNED

# Distinct color palette for grid states (RGB in [0..1])
COLOR_BURNING = np.array([1.00, 0.27, 0.10])  # vivid glowing fire orange-red
COLOR_BURNED = np.array([0.19, 0.18, 0.22])   # deep ash charcoal
COLOR_BARRIER = np.array([0.23, 0.51, 0.96])  # cobalt river / road / rock
COLOR_FIRELINE = np.array([0.02, 0.87, 0.78]) # bright cyan-teal containment line

# Legend swatch hex strings (reused in UI)
LEGEND_COLORS = {
    "Unburned (light→dense fuel)": "#4d8b55",
    "Active Fire": "#ff451a",
    "Burned Out": "#302e38",
    "Natural Barrier (river/road/rock)": "#3b82f6",
    "Crew Fireline": "#05dec7",
    "Active Crew": "#fde047",
    "Crew in Cooldown": "#fb923c",
    "Unavailable Crew": "#94a3b8",
}


def _compose_rgb_grid(session: DispatchSession, show_risk_overlay: bool = False) -> np.ndarray:
    """Render the 64x64 grid into an RGB image tinted by vegetation fuel load."""
    state = session.state
    grid = state.grid
    veg = state.layers.vegetation

    # Vibrant sage-to-emerald forest base tint proportional to vegetation fuel load
    r_ch = 0.68 - 0.48 * veg
    g_ch = 0.84 - 0.28 * veg
    b_ch = 0.54 - 0.32 * veg
    rgb = np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.float32)

    # Subtle elevation hillshade brightness cue
    elev = state.layers.elevation
    e_norm = (elev - float(elev.min())) / max(float(elev.max() - elev.min()), 1.0)
    rgb *= (0.85 + 0.22 * e_norm)[..., None]
    rgb = np.clip(rgb, 0.0, 1.0)

    # Optional translucent risk overlay on UNBURNED frontier cells
    if show_risk_overlay and session.last_risk_map is not None:
        risk = session.last_risk_map
        r_max = float(risk.max())
        if r_max > 0.0:
            rn = np.clip(risk / r_max, 0.0, 1.0)
            mask = (grid == UNBURNED) & (rn > 0.08)
            amber = np.array([1.0, 0.78, 0.08], dtype=np.float32)
            alpha = (0.64 * rn[mask])[..., None]
            rgb[mask] = (1.0 - alpha) * rgb[mask] + alpha * amber

    rgb[grid == BARRIER] = COLOR_BARRIER
    rgb[grid == FIRELINE] = COLOR_FIRELINE
    rgb[grid == BURNED_OUT] = COLOR_BURNED
    rgb[grid == BURNING] = COLOR_BURNING
    return np.clip(rgb, 0.0, 1.0)


def _draw_wind_compass(ax: plt.Axes, wind_speed_ms: float, wind_dir_deg: float) -> None:
    """Draw a compact wind arrow badge in the upper-left corner."""
    cx, cy = 7.5, 8.0
    rad = np.deg2rad(wind_dir_deg)
    dr = -np.cos(rad)
    dc = np.sin(rad)
    ax.add_patch(
        mpatches.Circle((cx, cy), radius=5.6, facecolor="#111827", edgecolor="#ffffff", alpha=0.78, lw=0.9, zorder=8)
    )
    ax.annotate(
        "",
        xy=(cx + 3.8 * dc, cy + 3.8 * dr),
        xytext=(cx - 3.2 * dc, cy - 3.2 * dr),
        arrowprops=dict(arrowstyle="-|>", color="#38bdf8", lw=2.0, mutation_scale=11),
        zorder=9,
    )
    ax.text(
        cx,
        cy + 7.6,
        f"{wind_speed_ms:.1f} m/s → {wind_dir_deg:.0f}°",
        color="#111827",
        fontsize=7.3,
        fontweight="bold",
        ha="center",
        va="top",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cbd5e1", alpha=0.9),
        zorder=9,
    )


def _plot_session_on_ax(
    ax: plt.Axes,
    session: DispatchSession,
    title: str,
    show_risk_overlay: bool = False,
    show_targets: bool = True,
) -> None:
    rgb = _compose_rgb_grid(session, show_risk_overlay=show_risk_overlay)
    ax.imshow(rgb, origin="upper", interpolation="nearest", extent=[0, GRID_SIZE, GRID_SIZE, 0])

    # Subtle elevation contours
    elev = session.state.layers.elevation
    ax.contour(
        np.linspace(0.5, GRID_SIZE - 0.5, GRID_SIZE),
        np.linspace(0.5, GRID_SIZE - 0.5, GRID_SIZE),
        elev,
        levels=6,
        colors="#1f2937",
        alpha=0.22,
        linewidths=0.6,
    )

    # Crew positions & target vectors
    for crew in session.crews:
        r, c = crew.pos
        px, py = c + 0.5, r + 0.5
        if not crew.available:
            ax.scatter([px], [py], s=110, marker="X", c="#9ca3af", edgecolors="#111827", linewidths=1.0, zorder=10)
            ax.text(px + 1.0, py - 0.8, f"{crew.crew_id} (off)", fontsize=6.4, color="white",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="#374151", edgecolor="none", alpha=0.85), zorder=11)
            continue

        if show_targets and crew.assigned_target is not None:
            tr, tc = crew.assigned_target
            tx, ty = tc + 0.5, tr + 0.5
            ax.plot([px, tx], [py, ty], linestyle="--", linewidth=1.1, color="#fef08a", alpha=0.9, zorder=7)
            ax.scatter([tx], [ty], s=42, marker="x", c="#fef08a", linewidths=1.5, zorder=8)

        face = "#ff9f1c" if crew.status == "COOLDOWN" else "#f7e017"
        ax.scatter([px], [py], s=120, marker="o", c=face, edgecolors="#111827", linewidths=1.3, zorder=10)
        ax.text(
            px,
            py,
            crew.crew_id.replace("C", ""),
            fontsize=6.5,
            fontweight="bold",
            color="#111827",
            ha="center",
            va="center",
            zorder=11,
        )

    w = session.state.weather
    _draw_wind_compass(ax, w.wind_speed_ms, w.wind_dir_deg)

    m = session.metrics()
    cont_txt = f"Contained @ {m.minutes_to_containment} min" if m.contained else "Not contained"
    ax.set_title(
        f"{title}\nBurned: {m.hectares_burned:.0f} ha | Active: {m.active_fire_ha:.0f} ha | {cont_txt}",
        fontsize=9.6,
        fontweight="bold",
        color="#f8fafc",
        pad=7,
    )
    ax.set_xlabel("East–West (×100 m cells)", fontsize=8, color="#cbd5e1")
    ax.set_ylabel("North–South (×100 m cells)", fontsize=8, color="#cbd5e1")
    ax.tick_params(labelsize=7, colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_edgecolor("#475569")


def render_side_by_side(
    sess_a: DispatchSession,
    sess_b: DispatchSession,
    show_risk_overlay: bool = True,
    show_targets: bool = True,
) -> plt.Figure:
    """Render Policy A and Policy B side-by-side with shared legend."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.2), dpi=120, facecolor="#0f172a")
    for ax in axes:
        ax.set_facecolor("#0f172a")
    _plot_session_on_ax(
        axes[0],
        sess_a,
        POLICY_LABELS["nearest_front"],
        show_risk_overlay=False,
        show_targets=show_targets,
    )
    _plot_session_on_ax(
        axes[1],
        sess_b,
        POLICY_LABELS["risk_aware"],
        show_risk_overlay=show_risk_overlay,
        show_targets=show_targets,
    )

    step = max(sess_a.state.step, sess_b.state.step)
    fig.suptitle(
        f"SYNTHETIC SIMULATION (NOT an operational forecast) — t = {step * STEP_MINUTES} min (Step {step})",
        fontsize=10.5,
        fontweight="bold",
        color="#fca5a5",
        y=0.99,
    )

    handles = [
        mpatches.Patch(color="#4d8b55", label="Unburned (veg tint)"),
        mpatches.Patch(color="#ff451a", label="Active Fire"),
        mpatches.Patch(color="#302e38", label="Burned Out"),
        mpatches.Patch(color="#3b82f6", label="Natural Barrier"),
        mpatches.Patch(color="#05dec7", label="Crew Fireline"),
        mpatches.Patch(color="#ffc714", label="Frontier Risk (Policy B)"),
        plt.Line2D([0], [0], marker="o", color="w", label="Active Crew", markerfacecolor="#fde047",
                   markeredgecolor="#111827", markersize=8),
        plt.Line2D([0], [0], marker="o", color="w", label="Cooldown", markerfacecolor="#fb923c",
                   markeredgecolor="#111827", markersize=8),
        plt.Line2D([0], [0], marker="X", color="w", label="Unavailable", markerfacecolor="#94a3b8",
                   markeredgecolor="#111827", markersize=8),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        fontsize=7.6,
        frameon=True,
        facecolor="#1e293b",
        edgecolor="#475569",
        labelcolor="#f8fafc",
        bbox_to_anchor=(0.5, 0.005),
    )
    plt.tight_layout(rect=[0.0, 0.085, 1.0, 0.955])
    return fig


def render_terrain_layers(layers: TerrainLayers) -> plt.Figure:
    """Render separate synthetic input layers (elevation, slope, vegetation, moisture, barriers)."""
    fig, axes = plt.subplots(1, 5, figsize=(14.0, 2.9), dpi=110)
    specs = [
        ("Elevation (m)", layers.elevation, "terrain"),
        ("Slope (deg)", layers.slope_deg, "magma"),
        ("Vegetation [0–1]", layers.vegetation, "YlGn"),
        ("Moisture [0–1]", layers.moisture, "Blues"),
        ("Barriers (mask)", layers.barriers.astype(np.float32), "cool"),
    ]
    for ax, (title, arr, cmap) in zip(axes, specs):
        im = ax.imshow(arr, origin="upper", cmap=cmap)
        ax.set_title(title, fontsize=8.8, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=6.5)
    plt.tight_layout()
    return fig


def render_kaggle_example(npz_path: Path) -> plt.Figure:
    """Render saved real held-out Kaggle example (current, risk, next-day observed)."""
    data = np.load(npz_path)
    prev = data["prev_fire_mask"]
    tgt = data["target_mask"]
    risk = data["predicted_risk"]
    sample_id = str(data["sample_id"])
    thr = float(data["threshold"])

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), dpi=120)

    def _mask_rgb(mask: np.ndarray) -> np.ndarray:
        out = np.full((*mask.shape, 3), 0.16, dtype=np.float32)  # 0 = no fire
        out[mask < 0] = [0.58, 0.62, 0.68]  # -1 = unknown
        out[mask == 1] = [0.96, 0.28, 0.14]  # 1 = fire
        return out

    axes[0].imshow(_mask_rgb(prev), origin="upper")
    axes[0].set_title("Current Fire (PrevFireMask)", fontsize=9.5, fontweight="bold")
    axes[1].imshow(risk, origin="upper", cmap="inferno", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Predicted Spread Risk (thr={thr:.2f})", fontsize=9.5, fontweight="bold")
    axes[2].imshow(_mask_rgb(tgt), origin="upper")
    axes[2].set_title("Observed Next-Day (FireMask)", fontsize=9.5, fontweight="bold")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"Held-out Kaggle example: {sample_id} (~1 km/cell, daily; U.S. substitute data)", fontsize=10, fontweight="bold")
    handles = [
        mpatches.Patch(color="#292929", label="No fire (0)"),
        mpatches.Patch(color="#f54724", label="Fire (1)"),
        mpatches.Patch(color="#949ead", label="Unknown (-1, masked)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=True, bbox_to_anchor=(0.5, 0.01))
    plt.tight_layout(rect=[0.0, 0.08, 1.0, 0.93])
    return fig
