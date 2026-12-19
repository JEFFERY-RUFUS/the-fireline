"""Ooty Hacks Mission 01: THE FIRELINE — Offline Streamlit Demo App.

Runs 100% offline: no cloud APIs, no login, no database, no live map tiles.
Launch locally with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from dataclasses import replace

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.data_loader import (
    DEFAULT_RAW_DIR,
    KAGGLE_FEATURE_METADATA,
    MANUAL_DOWNLOAD_STEPS,
    get_loader,
)
from src.dispatch import POLICY_LABELS, DispatchSession
from src.scenarios import (
    CELL_AREA_HA,
    CELL_SIZE_M,
    GRID_SIZE,
    STEP_MINUTES,
    build_scenario,
    list_scenarios,
)
from src.simulation import BURNED_OUT, FIRELINE, UNBURNED
from src.train import run_training
from src.viz import (
    LEGEND_COLORS,
    render_kaggle_example,
    render_side_by_side,
    render_terrain_layers,
)

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
BENCHMARK_JSON = ARTIFACTS_DIR / "scenario_results.json"
KAGGLE_METRICS_JSON = ARTIFACTS_DIR / "kaggle_metrics.json"
KAGGLE_EXAMPLE_NPZ = ARTIFACTS_DIR / "kaggle_example.npz"

st.set_page_config(
    page_title="THE FIRELINE — Offline Wildfire Decision Support",
    page_icon="🔥",
    layout="wide",
)

CUSTOM_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at top right, #1e1b2e 0%, #0b1120 55%, #090d16 100%);
}
.fireline-hero {
    background: linear-gradient(120deg, #7f1d1d 0%, #c2410c 52%, #d97706 100%);
    padding: 18px 22px;
    border-radius: 12px;
    color: #ffffff;
    margin-bottom: 14px;
    box-shadow: 0 6px 20px rgba(234, 88, 12, 0.25);
    border: 1px solid rgba(255, 255, 255, 0.14);
}
.fireline-hero h1 {
    margin: 0;
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: 0.3px;
    color: #ffffff;
}
.fireline-hero p {
    margin: 4px 0 10px 0;
    font-size: 0.94rem;
    color: #ffedd5;
}
.fireline-pill {
    display: inline-block;
    background: rgba(15, 23, 42, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #ffffff;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 6px;
}
.kpi-card {
    background: linear-gradient(145deg, #1e293b 0%, #0f172a 100%);
    border-radius: 10px;
    padding: 12px 14px;
    border: 1px solid #334155;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.28);
}
.kpi-a { border-left: 5px solid #f97316; }
.kpi-b { border-left: 5px solid #14b8a6; }
.kpi-delta { border-left: 5px solid #38bdf8; }
.kpi-label {
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: #94a3b8;
    font-weight: 700;
}
.kpi-value {
    font-size: 1.35rem;
    font-weight: 800;
    color: #f8fafc;
    margin-top: 2px;
}
.kpi-sub {
    font-size: 0.80rem;
    color: #cbd5e1;
    margin-top: 2px;
}
/* Sleek segmented pill taskbar */
div[data-baseweb="tab-list"] {
    display: flex !important;
    width: 100% !important;
    background: #0b1120 !important;
    padding: 8px 10px !important;
    border-radius: 16px !important;
    border: 1.5px solid #334155 !important;
    gap: 10px !important;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.45) !important;
}
button[data-baseweb="tab"] {
    flex: 1 1 0 !important;
    justify-content: center !important;
    border-radius: 999px !important;
    padding: 10px 18px !important;
    color: #e2e8f0 !important;
    background: #1e293b !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    transition: all 0.2s ease !important;
    border: 1.5px solid #475569 !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
}
button[data-baseweb="tab"]:hover {
    background: #334155 !important;
    color: #ffffff !important;
    border-color: #fb923c !important;
    transform: translateY(-1px);
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(120deg, #ea580c 0%, #f59e0b 100%) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    border: 1.5px solid #fed7aa !important;
    box-shadow: 0 4px 14px rgba(234, 88, 12, 0.55) !important;
}
div[data-baseweb="tab-highlight"] {
    display: none !important;
}
div[data-baseweb="tab-border"] {
    display: none !important;
}
</style>
"""


def _init_or_reset_sessions(
    scenario_id: str,
    seed: int,
    max_steps: int,
    disabled_crew_ids: tuple[str, ...] = (),
    firebreak_cfg: tuple[bool, str, int, int, int] = (False, "Vertical", 32, 22, 16),
) -> None:
    scenario = build_scenario(scenario_id=scenario_id, seed=seed, max_steps=max_steps)
    if disabled_crew_ids:
        scenario.crews = [
            replace(c, available=(c.crew_id not in disabled_crew_ids))
            for c in scenario.crews
        ]
    st.session_state["scenario"] = scenario
    st.session_state["scenario_key"] = (scenario_id, seed, max_steps, disabled_crew_ids, firebreak_cfg)
    sess_a = DispatchSession(scenario=scenario, policy_id="nearest_front")
    sess_b = DispatchSession(scenario=scenario, policy_id="risk_aware")

    fb_enabled, fb_orient, fb_r, fb_c, fb_len = firebreak_cfg
    if fb_enabled:
        half = fb_len // 2
        for sess in (sess_a, sess_b):
            for offset in range(-half, half + 1):
                rr = fb_r + (offset if fb_orient == "Vertical" else 0)
                cc = fb_c + (offset if fb_orient == "Horizontal" else 0)
                if 0 <= rr < GRID_SIZE and 0 <= cc < GRID_SIZE and sess.state.grid[rr, cc] == UNBURNED:
                    sess.state.grid[rr, cc] = FIRELINE

    st.session_state["sess_a"] = sess_a
    st.session_state["sess_b"] = sess_b


def _build_aar_markdown(
    scenario_title: str,
    scenario_desc: str,
    step_now: int,
    max_steps: int,
    m_a: dict[str, object],
    m_b: dict[str, object],
) -> str:
    """Generate a concise offline After-Action Report (AAR) in Markdown."""
    delta_ha = float(m_b["hectares_burned"]) - float(m_a["hectares_burned"])
    delta_km = float(m_b["crew_distance_km"]) - float(m_a["crew_distance_km"])
    delta_res = int(m_b["resource_units_used"]) - int(m_a["resource_units_used"])
    return (
        f"# THE FIRELINE — Incident After-Action Brief\n\n"
        f"> **Disclaimer:** Synthetic 64×64 (100 m/cell, 10-min steps) simulation only. "
        f"Not an operational wildfire forecast and not measured in a real wildfire.\n\n"
        f"## Scenario\n"
        f"- **Title:** {scenario_title}\n"
        f"- **Description:** {scenario_desc}\n"
        f"- **Progress:** Step {step_now} / {max_steps} ({step_now * STEP_MINUTES} min)\n\n"
        f"## Policy Comparison (Identical Initial State, Weather & Seed)\n"
        f"| Metric | Policy A (Nearest Front) | Policy B (Risk-Aware) | Delta (B − A) |\n"
        f"|---|---:|---:|---:|\n"
        f"| Status | {_format_containment(m_a)} | {_format_containment(m_b)} | — |\n"
        f"| Burned Area (ha) | {m_a['hectares_burned']:.1f} | {m_b['hectares_burned']:.1f} | {delta_ha:+.1f} ha |\n"
        f"| Active Fire (ha) | {m_a['active_fire_ha']:.1f} | {m_b['active_fire_ha']:.1f} | {float(m_b['active_fire_ha']) - float(m_a['active_fire_ha']):+.1f} ha |\n"
        f"| Resource Units | {m_a['resource_units_used']} | {m_b['resource_units_used']} | {delta_res:+d} |\n"
        f"| Crew Distance (km) | {m_a['crew_distance_km']:.2f} | {m_b['crew_distance_km']:.2f} | {delta_km:+.2f} km |\n"
        f"| Fireline Built (cells) | {m_a['fireline_cells']} | {m_b['fireline_cells']} | {int(m_b['fireline_cells']) - int(m_a['fireline_cells']):+d} |\n"
    )


def _render_legend_bar() -> None:
    items = []
    for label, hex_color in LEGEND_COLORS.items():
        items.append(
            f"<span style='display:inline-flex;align-items:center;margin-right:14px;margin-bottom:4px;font-size:0.82rem;color:#f8fafc;'>"
            f"<span style='width:12px;height:12px;background:{hex_color};display:inline-block;"
            f"border:1px solid #ffffff;margin-right:6px;border-radius:3px;'></span>{label}</span>"
        )
    st.markdown(
        "<div style='padding:10px 14px;background:linear-gradient(90deg,#0f172a,#1e293b);border:1px solid #334155;border-radius:8px;margin-bottom:12px;'>"
        + "".join(items)
        + "</div>",
        unsafe_allow_html=True,
    )


def _format_containment(m: dict[str, object]) -> str:
    if m["contained"] and m["minutes_to_containment"] is not None:
        return f"Contained ({m['minutes_to_containment']} min)"
    return "Not contained"


def _render_sim_tab() -> None:
    st.warning(
        "**Synthetic Simulation Only — NOT an operational wildfire forecast.** "
        f"Grid: {GRID_SIZE}×{GRID_SIZE} cells, {int(CELL_SIZE_M)} m/cell ({CELL_AREA_HA:.0f} ha/cell), "
        f"{STEP_MINUTES}-min steps. Both policies run from the exact same starting state, weather schedule, "
        "crews, resource limits, and RNG seed."
    )

    scenario_opts = list_scenarios()
    id_to_title = {sid: title for sid, title in scenario_opts}
    ids = [sid for sid, _ in scenario_opts]

    with st.sidebar:
        st.header("Simulation Controls")
        scenario_id = st.selectbox(
            "Scenario",
            options=ids,
            format_func=lambda x: id_to_title[x],
            index=1,  # default to wind_shift to show dynamic reassignment immediately
        )
        default_steps = 18 if scenario_id == "extreme_uncontained" else 36
        max_steps = st.slider("Time horizon (10-min steps)", min_value=6, max_value=60, value=default_steps, step=2)
        seed = int(st.number_input("Random seed", min_value=0, max_value=99999, value=42, step=1))

        st.divider()
        show_risk = st.checkbox("Show Policy B frontier risk overlay", value=True)
        show_targets = st.checkbox("Show crew target vectors", value=True)

        st.divider()
        st.subheader("Commander What-If Overrides")
        base_sc = build_scenario(scenario_id=scenario_id, seed=seed, max_steps=max_steps)
        default_disabled = [c.crew_id for c in base_sc.crews if not c.available]
        disabled_list = st.multiselect(
            "Take crews offline (what-if)",
            options=[c.crew_id for c in base_sc.crews],
            default=default_disabled,
            help="Simulate crew unavailability identically across both Policy A and Policy B.",
        )
        fb_enabled = st.checkbox("Pre-cut emergency firebreak", value=False)
        fb_orient = "Vertical"
        fb_r, fb_c, fb_len = 32, 30, 14
        if fb_enabled:
            fb_orient = st.radio("Orientation", ["Vertical", "Horizontal"], horizontal=True)
            fb_r = st.slider("Center Row", 5, GRID_SIZE - 6, 32)
            fb_c = st.slider("Center Col", 5, GRID_SIZE - 6, 30)
            fb_len = st.slider("Length (cells)", 6, 28, 14, step=2)

        disabled_crew_ids = tuple(sorted(disabled_list))
        firebreak_cfg = (fb_enabled, fb_orient, fb_r, fb_c, fb_len)

        st.divider()
        st.caption(f"Horizon: {max_steps * STEP_MINUTES} min ({max_steps * STEP_MINUTES / 60:.1f} h)")
        st.caption("All assets run locally with zero external APIs or map tiles.")

    key = (scenario_id, seed, max_steps, disabled_crew_ids, firebreak_cfg)
    if "scenario_key" not in st.session_state or st.session_state["scenario_key"] != key:
        _init_or_reset_sessions(scenario_id, seed, max_steps, disabled_crew_ids, firebreak_cfg)

    scenario = st.session_state["scenario"]
    sess_a: DispatchSession = st.session_state["sess_a"]
    sess_b: DispatchSession = st.session_state["sess_b"]

    st.caption(f"**Scenario:** {scenario.description}")

    # Run / Step / Reset buttons
    c1, c2, c3, c4 = st.columns([1, 1, 1, 4])
    if c1.button("▶ Run", use_container_width=True, type="primary"):
        sess_a.run_to_end()
        sess_b.run_to_end()
    if c2.button("⏭ Step", use_container_width=True):
        sess_a.step()
        sess_b.step()
    if c3.button("↺ Reset", use_container_width=True):
        _init_or_reset_sessions(scenario_id, seed, max_steps, disabled_crew_ids, firebreak_cfg)
        scenario = st.session_state["scenario"]
        sess_a = st.session_state["sess_a"]
        sess_b = st.session_state["sess_b"]

    step_now = max(sess_a.state.step, sess_b.state.step)
    w_now = scenario.weather_at(max(0, step_now - 1))
    c4.info(
        f"**Step {step_now} / {scenario.max_steps}**  |  "
        f"**t = {step_now * STEP_MINUTES} min**  |  "
        f"**Wind:** {w_now.wind_speed_ms:.1f} m/s toward {w_now.wind_dir_deg:.0f}°  |  "
        f"**Temp:** {w_now.temp_c:.0f} °C  |  **RH:** {w_now.rel_humidity * 100:.0f}%"
    )

    _render_legend_bar()

    # Side-by-side maps
    fig = render_side_by_side(sess_a, sess_b, show_risk_overlay=show_risk, show_targets=show_targets)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # Metrics comparison table
    m_a = sess_a.metrics().to_dict()
    m_b = sess_b.metrics().to_dict()

    delta_ha = float(m_b["hectares_burned"]) - float(m_a["hectares_burned"])
    delta_res = int(m_b["resource_units_used"]) - int(m_a["resource_units_used"])
    delta_km = float(m_b["crew_distance_km"]) - float(m_a["crew_distance_km"])
    delta_color = "#059669" if delta_ha < 0 else ("#dc2626" if delta_ha > 0 else "#334155")

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f"<div class='kpi-card kpi-a'>"
        f"<div class='kpi-label'>Policy A: Nearest Front</div>"
        f"<div class='kpi-value'>{m_a['hectares_burned']:.0f} ha burned</div>"
        f"<div class='kpi-sub'>{_format_containment(m_a)} · {m_a['resource_units_used']} units</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    k2.markdown(
        f"<div class='kpi-card kpi-b'>"
        f"<div class='kpi-label'>Policy B: Risk-Aware</div>"
        f"<div class='kpi-value'>{m_b['hectares_burned']:.0f} ha burned</div>"
        f"<div class='kpi-sub'>{_format_containment(m_b)} · {m_b['fireline_cells']} fireline cells</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    k3.markdown(
        f"<div class='kpi-card kpi-delta'>"
        f"<div class='kpi-label'>Burned Delta (B − A)</div>"
        f"<div class='kpi-value' style='color:{delta_color};'>{delta_ha:+.0f} ha</div>"
        f"<div class='kpi-sub'>Negative = Policy B saved area</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    k4.markdown(
        f"<div class='kpi-card kpi-delta'>"
        f"<div class='kpi-label'>Crew Effort Delta (B − A)</div>"
        f"<div class='kpi-value'>{delta_km:+.2f} km</div>"
        f"<div class='kpi-sub'>Resource units: {delta_res:+d}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Live Policy Comparison")
    if m_a["contained"] and m_b["contained"] and m_a["minutes_to_containment"] is not None and m_b["minutes_to_containment"] is not None:
        delta_t_str = f"{int(m_b['minutes_to_containment']) - int(m_a['minutes_to_containment']):+d} min"
    else:
        delta_t_str = "N/A (uncontained)"

    comp_df = pd.DataFrame(
        [
            {"Metric": "Status / Containment", "Policy A (Nearest Front)": _format_containment(m_a), "Policy B (Risk-Aware)": _format_containment(m_b), "Delta (B − A)": delta_t_str},
            {"Metric": "Hectares burned (ha)", "Policy A (Nearest Front)": f"{m_a['hectares_burned']:.1f}", "Policy B (Risk-Aware)": f"{m_b['hectares_burned']:.1f}", "Delta (B − A)": f"{delta_ha:+.1f} ha"},
            {"Metric": "Active fire remaining (ha)", "Policy A (Nearest Front)": f"{m_a['active_fire_ha']:.1f}", "Policy B (Risk-Aware)": f"{m_b['active_fire_ha']:.1f}", "Delta (B − A)": f"{float(m_b['active_fire_ha']) - float(m_a['active_fire_ha']):+.1f} ha"},
            {"Metric": "Peak active fire (ha)", "Policy A (Nearest Front)": f"{m_a['peak_active_ha']:.1f}", "Policy B (Risk-Aware)": f"{m_b['peak_active_ha']:.1f}", "Delta (B − A)": f"{float(m_b['peak_active_ha']) - float(m_a['peak_active_ha']):+.1f} ha"},
            {"Metric": "Resource units used", "Policy A (Nearest Front)": str(m_a["resource_units_used"]), "Policy B (Risk-Aware)": str(m_b["resource_units_used"]), "Delta (B − A)": f"{delta_res:+d}"},
            {"Metric": "Crew distance traveled (km)", "Policy A (Nearest Front)": f"{m_a['crew_distance_km']:.2f}", "Policy B (Risk-Aware)": f"{m_b['crew_distance_km']:.2f}", "Delta (B − A)": f"{delta_km:+.2f} km"},
            {"Metric": "Fireline constructed (cells)", "Policy A (Nearest Front)": str(m_a["fireline_cells"]), "Policy B (Risk-Aware)": str(m_b["fireline_cells"]), "Delta (B − A)": f"{int(m_b['fireline_cells']) - int(m_a['fireline_cells']):+d}"},
            {"Metric": "Available / Total crews", "Policy A (Nearest Front)": f"{m_a['available_crews']}/{m_a['total_crews']}", "Policy B (Risk-Aware)": f"{m_b['available_crews']}/{m_b['total_crews']}", "Delta (B − A)": "0 (identical)"},
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    aar_md = _build_aar_markdown(
        scenario_title=scenario.title,
        scenario_desc=scenario.description,
        step_now=step_now,
        max_steps=scenario.max_steps,
        m_a=m_a,
        m_b=m_b,
    )
    st.download_button(
        label="📥 Download Incident After-Action Report (.md)",
        data=aar_md,
        file_name=f"fireline_aar_{scenario.scenario_id}_step{step_now}.md",
        mime="text/markdown",
    )

    # Time-series charts
    st.subheader("Evolution Over Time")
    df_a = pd.DataFrame(sess_a.history)
    df_b = pd.DataFrame(sess_b.history)
    if not df_a.empty and not df_b.empty:
        ch1, ch2, ch3 = st.columns(3)
        with ch1:
            st.caption("Total Hectares Burned (ha)")
            burned_ts = pd.merge(
                df_a[["minutes", "burned_ha"]].rename(columns={"burned_ha": "Policy A"}),
                df_b[["minutes", "burned_ha"]].rename(columns={"burned_ha": "Policy B"}),
                on="minutes",
                how="outer",
            ).set_index("minutes").sort_index().ffill()
            st.line_chart(burned_ts)
        with ch2:
            st.caption("Active Burning Area (ha)")
            active_ts = pd.merge(
                df_a[["minutes", "active_ha"]].rename(columns={"active_ha": "Policy A"}),
                df_b[["minutes", "active_ha"]].rename(columns={"active_ha": "Policy B"}),
                on="minutes",
                how="outer",
            ).set_index("minutes").sort_index().ffill()
            st.line_chart(active_ts)
        with ch3:
            st.caption("Cumulative Resource Units Used")
            res_ts = pd.merge(
                df_a[["minutes", "resource_units"]].rename(columns={"resource_units": "Policy A"}),
                df_b[["minutes", "resource_units"]].rename(columns={"resource_units": "Policy B"}),
                on="minutes",
                how="outer",
            ).set_index("minutes").sort_index().ffill()
            st.line_chart(res_ts)

    # Crew status tables
    with st.expander("Crew Status & Assignments", expanded=False):
        cc1, cc2 = st.columns(2)
        for col, sess, label in ((cc1, sess_a, POLICY_LABELS["nearest_front"]), (cc2, sess_b, POLICY_LABELS["risk_aware"])):
            with col:
                st.markdown(f"**{label}**")
                rows = [
                    {
                        "Crew": f"{c.crew_id} ({c.name})",
                        "Pos (r,c)": str(c.pos),
                        "Status": c.status,
                        "Cooldown": c.cooldown_remaining,
                        "Target": str(c.assigned_target) if c.assigned_target else "—",
                        "Units": c.resource_units_used,
                        "Dist (km)": round(c.distance_cells * 0.1, 2),
                    }
                    for c in sess.crews
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Terrain layers inspector
    with st.expander("Synthetic Terrain & Fuel Layers (64×64, 100 m/cell)", expanded=False):
        tfig = render_terrain_layers(scenario.layers)
        st.pyplot(tfig, use_container_width=True)
        plt.close(tfig)

    # Saved benchmark results
    st.subheader("Saved Deterministic Benchmark Suite")
    if BENCHMARK_JSON.exists():
        bench = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
        st.caption(bench.get("disclaimer", ""))
        b_rows = []
        for sid, info in bench.get("scenarios", {}).items():
            for pid in ("nearest_front", "risk_aware"):
                m = info[pid]
                b_rows.append(
                    {
                        "Scenario": sid,
                        "Policy": "A: Nearest Front" if pid == "nearest_front" else "B: Risk-Aware",
                        "Burned (ha)": m["hectares_burned"],
                        "Active (ha)": m["active_fire_ha"],
                        "Containment": _format_containment(m),
                        "Resource Units": m["resource_units_used"],
                        "Crew Dist (km)": m["crew_distance_km"],
                        "Fireline (cells)": m["fireline_cells"],
                        "Crews": f"{m['available_crews']}/{m['total_crews']}",
                    }
                )
        st.dataframe(pd.DataFrame(b_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No saved benchmark file yet. Run `python -m src.run_benchmarks` to generate `artifacts/scenario_results.json`.")


def _render_kaggle_tab() -> None:
    st.header("Dataset & Spread Model Experiment (Separate from Simulator)")
    st.error(
        "**Resolution & Scope Limitations:**\n"
        "- The Kaggle dataset is **U.S. wildfire data at ~1 km resolution and daily intervals**.\n"
        "- It is **NOT upsampled** and does **NOT validate** the 100 m / 10-minute synthetic simulator.\n"
        "- Kaggle is a **public substitute** and has **NOT been confirmed** as satisfying the organizers' "
        "mandatory core-data requirement."
    )

    with st.expander("Test With a Different Dataset / Upload Files in App", expanded=True):
        dc1, dc2 = st.columns([1, 2])
        source_choice = dc1.selectbox(
            "Dataset loader",
            options=["kaggle", "organizer"],
            format_func=lambda x: "Kaggle Next Day Wildfire (.tfrecord)" if x == "kaggle" else "Organizer Dataset Stub",
        )
        custom_dir_str = dc2.text_input(
            "Local dataset folder path",
            value=str(DEFAULT_RAW_DIR),
            help="Point to any local folder containing extracted dataset files (default: data/raw).",
        )
        target_dir = Path(custom_dir_str).expanduser()

        uploaded_files = st.file_uploader(
            "Optional: upload `.tfrecord` files or a `.zip` archive directly into the selected folder",
            type=["tfrecord", "zip"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            target_dir.mkdir(parents=True, exist_ok=True)
            saved_names: list[str] = []
            for up in uploaded_files:
                fname = Path(up.name).name
                dest = target_dir / fname
                dest.write_bytes(up.getbuffer())
                if fname.lower().endswith(".zip"):
                    with zipfile.ZipFile(dest, "r") as zf:
                        for member in zf.infolist():
                            if member.is_dir():
                                continue
                            # Guard against zip-slip paths
                            safe_name = Path(member.filename).name
                            if not safe_name:
                                continue
                            out_path = target_dir / safe_name
                            with zf.open(member) as src_fh, out_path.open("wb") as dst_fh:
                                dst_fh.write(src_fh.read())
                            saved_names.append(safe_name)
                else:
                    saved_names.append(fname)
            st.success(f"Saved {len(saved_names)} file(s) to `{target_dir}`.")

        sc1, sc2, sc3, sc4, sc5 = st.columns([1, 1, 1, 1, 1.4])
        max_train = int(sc1.number_input("Max train", min_value=10, max_value=2000, value=200, step=20))
        max_val = int(sc2.number_input("Max val", min_value=5, max_value=500, value=60, step=10))
        max_test = int(sc3.number_input("Max test", min_value=5, max_value=500, value=100, step=10))
        train_seed = int(sc4.number_input("Split/model seed", min_value=0, max_value=99999, value=42, step=1))
        if sc5.button("🚀 Inspect & Train Model", use_container_width=True, type="primary"):
            with st.spinner("Inspecting dataset and running CPU training/evaluation..."):
                try:
                    result = run_training(
                        source=source_choice,
                        data_dir=target_dir,
                        max_train=max_train,
                        max_val=max_val,
                        max_test=max_test,
                        seed=train_seed,
                    )
                    if result.get("trained"):
                        st.success("Training and held-out evaluation completed!")
                    else:
                        st.warning(f"Status: {result.get('status')} — {result.get('reason')}")
                except NotImplementedError as exc:
                    st.error(str(exc))

    loader = get_loader(source=source_choice, data_dir=target_dir)
    inspection = loader.inspect()

    metrics_data: dict[str, object] | None = None
    if KAGGLE_METRICS_JSON.exists():
        try:
            metrics_data = json.loads(KAGGLE_METRICS_JSON.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metrics_data = None

    is_trained = bool(metrics_data and metrics_data.get("status") == "trained" and metrics_data.get("trained") is True)

    if not is_trained:
        st.markdown("### Model Status: `Not trained`")
        st.warning(
            "No real training run has completed (and **no mock scores are shown**). "
            "Follow the manual steps below to download and extract the dataset into `data/raw/`, "
            "then run `python -m src.train`."
        )
        st.code(MANUAL_DOWNLOAD_STEPS, language="text")
    else:
        st.success("### Model Status: `Trained on real extracted Kaggle files`")
        assert metrics_data is not None
        splits = metrics_data.get("splits_used", {})
        caps = metrics_data.get("subset_caps", {})
        st.write(
            f"**Model:** {metrics_data.get('model_type')}  |  "
            f"**Decision threshold (val-tuned):** `{metrics_data.get('decision_threshold')}`  |  "
            f"**Candidate radius:** `{caps.get('candidate_radius_cells')}` cells (~1 km each)  |  "
            f"**Seed:** `{caps.get('seed')}`"
        )

        # Subset / Split sizes
        st.subheader("Subset Caps & Split Counts")
        split_df = pd.DataFrame(
            [
                {
                    "Split": "Train",
                    "Examples (with candidates / total)": f"{splits.get('train_examples_with_candidates')}/{splits.get('train_examples_total')}",
                    "Eligible Candidate Cells": splits.get("train_candidate_cells"),
                    "Newly Burning Positive Cells": splits.get("train_positive_cells"),
                },
                {
                    "Split": "Validation",
                    "Examples (with candidates / total)": f"{splits.get('val_examples_with_candidates')}/{splits.get('val_examples_total')}",
                    "Eligible Candidate Cells": splits.get("val_candidate_cells"),
                    "Newly Burning Positive Cells": splits.get("val_positive_cells"),
                },
                {
                    "Split": "Held-Out Test",
                    "Examples (with candidates / total)": f"{splits.get('test_examples_with_candidates')}/{splits.get('test_examples_total')}",
                    "Eligible Candidate Cells": splits.get("test_candidate_cells"),
                    "Newly Burning Positive Cells": splits.get("test_positive_cells"),
                },
            ]
        )
        st.dataframe(split_df, use_container_width=True, hide_index=True)

        # Baseline vs Logistic Regression on held-out test cells
        bm = metrics_data.get("baseline_metrics", {})
        mm = metrics_data.get("model_metrics", {})
        st.subheader("Held-Out Test Evaluation (Exact Same Examples & Eligible Cells)")
        eval_df = pd.DataFrame(
            [
                {
                    "Model": metrics_data.get("baseline_name", "8-Neighbor Baseline"),
                    "Precision": bm.get("precision"),
                    "Recall": bm.get("recall"),
                    "IoU (newly burning)": bm.get("iou"),
                    "Examples": bm.get("n_examples"),
                    "Eligible Cells": bm.get("n_eligible_cells"),
                    "Positive Cells": bm.get("n_positive_cells"),
                },
                {
                    "Model": "Logistic Regression",
                    "Precision": mm.get("precision"),
                    "Recall": mm.get("recall"),
                    "IoU (newly burning)": mm.get("iou"),
                    "Examples": mm.get("n_examples"),
                    "Eligible Cells": mm.get("n_eligible_cells"),
                    "Positive Cells": mm.get("n_positive_cells"),
                },
            ]
        )
        st.dataframe(eval_df, use_container_width=True, hide_index=True)

        if KAGGLE_EXAMPLE_NPZ.exists():
            st.subheader("Real Held-Out Example")
            kfig = render_kaggle_example(KAGGLE_EXAMPLE_NPZ)
            st.pyplot(kfig, use_container_width=True)
            plt.close(kfig)

    with st.expander("Current `data/raw/` Inspection & Expected Feature Schema", expanded=False):
        st.json(inspection.to_dict())
        meta_rows = [
            {"Feature": k, "Unit / Encoding": v["unit"], "Description": v["desc"]}
            for k, v in KAGGLE_FEATURE_METADATA.items()
        ]
        st.dataframe(pd.DataFrame(meta_rows), use_container_width=True, hide_index=True)


def _render_docs_tab() -> None:
    st.header("Assumptions, Units & Organizer-Data Integration")
    st.markdown(
        """
### 1. Simulator Grid & Units (Synthetic Demo)
- **Grid size:** `64 × 64` cells
- **Cell size:** `100 m × 100 m` (`1.0 ha` per cell; total domain `4,096 ha`)
- **Time step:** `10 minutes` per step
- **Wind convention:** `wind_dir_deg` is the compass bearing **toward which** the wind blows (`0° = North`, `90° = East`, `180° = South`, `270° = West`).
- **Separate layers:** `elevation` (m), `slope_deg` (degrees, computed from elevation gradient over 100 m spacing), `vegetation` (fuel index `0–1`), `moisture` (fuel moisture `0–1`), `barriers` (bool mask: river, road, rocky outcrop).

### 2. Simplified Physics-Inspired Spread Equation
For an unburned cell `j` adjacent (8-connected) to a burning cell `i`:

`p(i → j) = clip(BASE_RATE × dist_factor × fuel_factor × wind_factor × slope_factor, 0.0, 0.92)`

- `BASE_RATE = 0.22` (demo calibration constant, NOT derived from real wildfire trials)
- `dist_factor = 1.0` (cardinal, 100 m) or `1/√2` (diagonal, 141.4 m)
- `fuel_factor = vegetation[j] × max(0, 1 − 1.15 × moisture[j])`
- `wind_factor = exp(0.24 × wind_speed_ms × max(cos(θ_wind), −0.45))`
- `slope_factor = exp(clip(3.2 × (elev[j] − elev[i]) / dist_m, −0.8, 1.6))`
- Multiple burning neighbors combine independently: `P_ignite(j) = 1 − ∏(1 − p(i → j))`
- Permanent barriers (`BARRIER`) and crew-built containment lines (`FIRELINE`) always block direct spread (`P = 0`).

### 3. Crew Model & Dispatch Policies
- Each crew has: `pos`, `travel_limit_cells` (`4 cells/step = 400 m / 10 min`), `work_capacity` (`2 units/step`), `max_work_streak` (`2 steps`), `cooldown_steps` (`2 steps`), and `available` flag.
- **Policy A (Nearest Active Front):** Each available crew greedily moves to the nearest active `BURNING` cell and suppresses cells within Chebyshev radius 1. Duplicate assignments are allowed.
- **Policy B (Risk-Aware Reachable Dispatch):** Scores unburned frontier cells with immediate ignition probability × downwind fuel corridor lookahead, discounts targets beyond reachable ETA, solves 1-to-1 assignment via Hungarian matching (`scipy.optimize.linear_sum_assignment`) with spatial separation to avoid duplicate assignments, dynamically reassigns every step, cuts `FIRELINE` ahead of the active head, and suppresses remaining active cells.

### 4. Plugging In Official Organizer Data Later
- Data loading is decoupled behind `BaseWildfireDatasetLoader` in `src/data_loader.py`.
- Implement `OrganizerDatasetLoader.inspect()` and `OrganizerDatasetLoader.load_splits()` returning `FireSample` patches (excluding any target mask from input features).
- Run `python -m src.train --source organizer --data-dir <path>` to evaluate using the exact same pipeline.
        """
    )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        "<div class='fireline-hero'>"
        "<h1>🔥 Ooty Hacks Mission 01: THE FIRELINE</h1>"
        "<p>Offline Wildfire Spread Simulation &amp; Firefighting Dispatch Decision-Support Prototype</p>"
        "<span class='fireline-pill'>64 × 64 Grid · 100 m/cell</span>"
        "<span class='fireline-pill'>10-Min Time Steps</span>"
        "<span class='fireline-pill'>Policy A vs Policy B</span>"
        "<span class='fireline-pill'>100% Offline · No Cloud APIs</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    tab_sim, tab_kaggle, tab_docs = st.tabs(
        [
            "🔥 1. Simulation & Dispatch",
            "🧪 2. Kaggle Spread Model (Separate)",
            "📐 3. Assumptions, Units & Data Hooks",
        ]
    )
    with tab_sim:
        _render_sim_tab()
    with tab_kaggle:
        _render_kaggle_tab()
    with tab_docs:
        _render_docs_tab()


if __name__ == "__main__":
    main()
