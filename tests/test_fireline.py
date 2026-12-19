"""Unit and integration tests for THE FIRELINE offline prototype."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data_loader import FireSample, KaggleNextDayWildfireLoader
from src.dispatch import (
    CrewState,
    DispatchSession,
    _apply_policy_a_action,
    _assign_policy_b,
    _move_crew_toward,
    compare_policies,
)
from src.model import (
    build_candidate_dataset,
    compute_binary_metrics,
    select_common_env_features,
)
from src.scenarios import CrewSpec, build_scenario
from src.simulation import (
    BARRIER,
    BURNING,
    FIRELINE,
    UNBURNED,
    compute_spread_probabilities,
    init_simulation,
    step_fire,
)


def test_deterministic_repeatable_runs() -> None:
    """Identical scenario + seed MUST produce identical grids and metrics."""
    sc1 = build_scenario("wind_shift", seed=42, max_steps=20)
    sc2 = build_scenario("wind_shift", seed=42, max_steps=20)

    res1 = compare_policies(sc1)
    res2 = compare_policies(sc2)

    for pid in ("nearest_front", "risk_aware"):
        assert np.array_equal(res1[pid].state.grid, res2[pid].state.grid)
        assert res1[pid].metrics().to_dict() == res2[pid].metrics().to_dict()


def test_barriers_and_firelines_block_spread() -> None:
    """Fire must never ignite BARRIER or FIRELINE cells or jump a closed ring."""
    scenario = build_scenario("steady_wind", seed=7, max_steps=15)
    state = init_simulation(scenario)

    # Surround a single isolated burning cell at (20, 20) with FIRELINE/BARRIER
    state.grid[:, :] = UNBURNED
    state.layers.barriers[:, :] = False
    state.layers.vegetation[:, :] = 0.95
    state.moisture[:, :] = 0.05
    state.burn_remaining[:, :] = 0

    state.grid[20, 20] = BURNING
    state.burn_remaining[20, 20] = 4

    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            r, c = 20 + dr, 20 + dc
            if dr == -1:
                state.grid[r, c] = BARRIER
                state.layers.barriers[r, c] = True
            else:
                state.grid[r, c] = FIRELINE

    probs = compute_spread_probabilities(state.grid, state.layers, state.moisture, state.weather)
    assert float(probs.max()) == 0.0

    for _ in range(6):
        step_fire(state, scenario)

    # No cell outside (20, 20) may have ignited!
    assert np.sum(state.grid == BURNING) == 0
    assert int(np.sum((state.grid == 2))) == 1  # only (20, 20) burned out


def test_crew_travel_limit_and_work_capacity_and_cooldown() -> None:
    """Verify strict enforcement of travel limit, work capacity, and cooldown."""
    scenario = build_scenario("steady_wind", seed=12, max_steps=10)
    state = init_simulation(scenario)
    state.grid[:, :] = UNBURNED
    # Place 5 burning cells right around (30, 30)
    for cell in ((30, 30), (30, 31), (31, 30), (31, 31), (29, 30)):
        state.grid[cell] = BURNING
        state.burn_remaining[cell] = 5

    spec = CrewSpec(
        crew_id="T1",
        name="TestCrew",
        start_pos=(30, 20),
        travel_limit_cells=3,
        work_capacity=2,
        cooldown_steps=2,
        max_work_streak=1,
        available=True,
    )
    crew = CrewState.from_spec(spec)

    # Travel limit test: distance is 10, crew can only move <= 3 cells per step
    moved = _move_crew_toward(crew, (30, 30))
    assert moved <= spec.travel_limit_cells + 1e-9
    assert crew.pos == (30, 23)

    # Work capacity test: move crew next to the 5 burning cells
    crew.pos = (30, 30)
    units_done = _apply_policy_a_action(state, crew, (30, 30))
    assert units_done == 2  # strictly capped at work_capacity=2 even though 5 are in reach

    # Trigger cooldown and ensure NO work happens during cooldown
    crew.cooldown_remaining = 2
    units_during_cd = _apply_policy_a_action(state, crew, (30, 30))
    assert units_during_cd == 0
    assert crew.status == "COOLDOWN"
    assert crew.cooldown_remaining == 1

    units_during_cd2 = _apply_policy_a_action(state, crew, (30, 30))
    assert units_during_cd2 == 0
    assert crew.cooldown_remaining == 0


def test_unavailable_crew_never_moves_or_works() -> None:
    """Offline crew must stay at home_pos with 0 units used and UNAVAILABLE status."""
    scenario = build_scenario("one_crew_unavailable", seed=42, max_steps=20)
    sess = DispatchSession(scenario=scenario, policy_id="risk_aware")
    sess.run_to_end()

    c1 = next(c for c in sess.crews if c.crew_id == "C1")
    assert c1.available is False
    assert c1.pos == c1.home_pos
    assert c1.distance_cells == 0.0
    assert c1.resource_units_used == 0
    assert c1.status == "UNAVAILABLE"


def test_not_contained_case() -> None:
    """When max_steps ends with active fire remaining, report 'Not contained'."""
    scenario = build_scenario("extreme_uncontained", seed=42, max_steps=12)
    sess_a = DispatchSession(scenario=scenario, policy_id="nearest_front")
    m_a = sess_a.run_to_end()

    assert m_a.active_fire_ha > 0.0
    assert m_a.contained is False
    assert m_a.minutes_to_containment is None
    assert m_a.status_label == "Not contained"


def test_policy_b_avoids_duplicate_assignments() -> None:
    """All available crews should get distinct target cells when frontier >= crews."""
    scenario = build_scenario("wind_shift", seed=42, max_steps=20)
    sess = DispatchSession(scenario=scenario, policy_id="risk_aware")
    # Step once so frontier is rich
    sess.step()
    assignments, _ = _assign_policy_b(sess.state, sess.crews)
    chosen = [tgt for tgt in assignments.values() if tgt is not None]
    assert len(chosen) >= 2
    assert len(chosen) == len(set(chosen)), f"Duplicate targets detected: {chosen}"


def test_missing_kaggle_data_reported_honestly(tmp_path: Path) -> None:
    """Empty raw directory must report found=False and raise FileNotFoundError on load."""
    loader = KaggleNextDayWildfireLoader(data_dir=tmp_path)
    insp = loader.inspect()
    assert insp.found is False
    with pytest.raises(FileNotFoundError):
        loader.load_splits()


def test_model_masking_no_leakage_and_metrics() -> None:
    """Unit test (in-memory only): verify target masking, no FireMask leakage, and IoU math."""
    prev = np.zeros((10, 10), dtype=np.float32)
    prev[5, 5] = 1.0  # active fire

    tgt = np.zeros((10, 10), dtype=np.float32)
    tgt[5, 6] = 1.0  # newly burning cell (positive)
    tgt[5, 4] = -1.0  # UNKNOWN target cell — MUST be masked out!

    sample = FireSample(
        sample_id="unit_test_0",
        split="test",
        features={
            "PrevFireMask": prev,
            "elevation": np.ones((10, 10), dtype=np.float32) * 100.0,
            "vs": np.ones((10, 10), dtype=np.float32) * 4.0,
            "th": np.ones((10, 10), dtype=np.float32) * 90.0,
            "NDVI": np.ones((10, 10), dtype=np.float32) * 5000.0,
        },
        target_mask=tgt,
        prev_fire_mask=prev,
    )

    env_feats = select_common_env_features([sample])
    assert "FireMask" not in env_feats
    assert "PrevFireMask" not in env_feats

    ds = build_candidate_dataset([sample], env_features=env_feats, candidate_radius=2.0)
    assert "FireMask" not in ds.feature_names
    assert ds.n_examples_used == 1
    assert ds.n_positives == 1
    # Unknown cell (5, 4) was excluded from candidates:
    # Total cells with 0 < dist <= 2 from (5,5) is 12; minus 1 unknown cell = 11 eligible!
    assert ds.n_candidates == 11

    # Verify exact Precision / Recall / IoU math
    y_true = np.array([1, 1, 0, 0], dtype=np.int8)
    y_pred = np.array([1, 0, 1, 0], dtype=np.int8)
    m = compute_binary_metrics(y_true, y_pred, n_examples=1)
    assert m.tp == 1 and m.fp == 1 and m.fn == 1 and m.tn == 1
    assert pytest.approx(m.precision) == 0.5
    assert pytest.approx(m.recall) == 0.5
    assert pytest.approx(m.iou) == 1.0 / 3.0
