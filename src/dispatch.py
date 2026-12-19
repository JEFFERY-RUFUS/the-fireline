"""Firefighting crew model and two comparable dispatch policies.

Policies:
  A) 'nearest_front' — Assigns each available crew independently to the nearest
     active burning cell (simple greedy heuristic; may cluster crews on the same
     flank or chase the rear of the fire). Performs direct suppression on active
     cells within reach.
  B) 'risk_aware' — Uses local wind/slope/vegetation/moisture lookahead risk to
     identify high-risk unburned frontier cells, checks reachability (ETA vs
     travel limit), avoids duplicate assignments using optimal bipartite matching
     (Hungarian algorithm) with spatial separation, and reassigns dynamically as
     wind or front conditions change. Builds fireline ahead of the head and
     suppresses residual active cells to achieve containment.

Both policies MUST be run from the exact same ScenarioConfig (starting fire,
terrain layers, weather schedule, crew specs, resource limits, and RNG seed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

from .scenarios import CELL_SIZE_M, GRID_SIZE, STEP_MINUTES, CrewSpec, ScenarioConfig
from .simulation import (
    BARRIER,
    BURNED_OUT,
    BURNING,
    FIRELINE,
    UNBURNED,
    SimulationState,
    compute_lookahead_risk_map,
    init_simulation,
    step_fire,
)

PolicyId = Literal["nearest_front", "risk_aware"]

POLICY_LABELS: dict[str, str] = {
    "nearest_front": "Policy A: Nearest Active Front",
    "risk_aware": "Policy B: Risk-Aware Reachable Dispatch",
}


@dataclass
class CrewState:
    """Mutable runtime state for a single firefighting crew."""

    crew_id: str
    name: str
    pos: tuple[int, int]
    home_pos: tuple[int, int]
    travel_limit_cells: int
    work_capacity: int
    cooldown_steps: int
    max_work_streak: int
    available: bool = True
    cooldown_remaining: int = 0
    work_streak: int = 0
    resource_units_used: int = 0
    distance_cells: float = 0.0
    assigned_target: tuple[int, int] | None = None
    status: str = "IDLE"

    @classmethod
    def from_spec(cls, spec: CrewSpec) -> "CrewState":
        return cls(
            crew_id=spec.crew_id,
            name=spec.name,
            pos=spec.start_pos,
            home_pos=spec.start_pos,
            travel_limit_cells=spec.travel_limit_cells,
            work_capacity=spec.work_capacity,
            cooldown_steps=spec.cooldown_steps,
            max_work_streak=spec.max_work_streak,
            available=spec.available,
            status=("IDLE" if spec.available else "UNAVAILABLE"),
        )


def _dist(a: tuple[int, int], b: tuple[int, int]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _move_crew_toward(crew: CrewState, target: tuple[int, int]) -> float:
    """Move crew toward target respecting travel_limit_cells. Returns cells moved."""
    if not crew.available:
        return 0.0
    r, c = crew.pos
    tr, tc = target
    dr = tr - r
    dc = tc - c
    d = float(np.hypot(dr, dc))
    if d <= 1e-9:
        return 0.0

    if d <= crew.travel_limit_cells:
        new_pos = (int(tr), int(tc))
    else:
        scale = crew.travel_limit_cells / d
        nr = int(round(r + dr * scale))
        nc = int(round(c + dc * scale))
        # Clamp strictly to travel_limit_cells in case rounding overshoots
        while float(np.hypot(nr - r, nc - c)) > crew.travel_limit_cells + 1e-9:
            if abs(nr - r) >= abs(nc - c) and nr != r:
                nr -= 1 if nr > r else -1
            elif nc != c:
                nc -= 1 if nc > c else -1
            else:
                break
        nr = max(0, min(GRID_SIZE - 1, nr))
        nc = max(0, min(GRID_SIZE - 1, nc))
        new_pos = (nr, nc)

    moved = _dist(crew.pos, new_pos)
    crew.pos = new_pos
    crew.distance_cells += moved
    return moved


def _cells_within_reach(pos: tuple[int, int], radius: int = 1) -> list[tuple[int, int]]:
    """Return in-bounds cells within Chebyshev distance `radius` of pos."""
    r, c = pos
    cells: list[tuple[int, int]] = []
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            nr, nc = r + dr, c + dc
            if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                cells.append((nr, nc))
    return cells


def _advance_cooldown_or_record_work(crew: CrewState, units_done: int) -> None:
    """Update crew streak/cooldown state after a step."""
    if not crew.available:
        crew.status = "UNAVAILABLE"
        return
    if units_done > 0:
        crew.resource_units_used += units_done
        crew.work_streak += 1
        crew.status = "WORKING"
        if crew.work_streak >= crew.max_work_streak and crew.cooldown_steps > 0:
            crew.cooldown_remaining = crew.cooldown_steps
            crew.work_streak = 0
    else:
        crew.work_streak = 0


def _assign_policy_a(
    state: SimulationState,
    crews: list[CrewState],
) -> dict[str, tuple[int, int] | None]:
    """Policy A: Each available crew picks the nearest active BURNING cell."""
    br, bc = np.where(state.grid == BURNING)
    burning_cells = list(zip(br.tolist(), bc.tolist()))
    assignments: dict[str, tuple[int, int] | None] = {}

    for crew in crews:
        if not crew.available or not burning_cells:
            assignments[crew.crew_id] = None
            continue
        dists = [_dist(crew.pos, cell) for cell in burning_cells]
        best_idx = int(np.argmin(dists))
        assignments[crew.crew_id] = burning_cells[best_idx]

    return assignments


def _select_separated_risk_candidates(
    risk_map: np.ndarray,
    max_candidates: int = 24,
    min_sep_cells: float = 2.5,
) -> list[tuple[tuple[int, int], float]]:
    """Pick high-risk frontier cells with greedy spatial separation."""
    rr, cc = np.where(risk_map > 0.0)
    if len(rr) == 0:
        return []
    vals = risk_map[rr, cc]
    order = np.argsort(-vals)

    selected: list[tuple[tuple[int, int], float]] = []
    # First pass: enforce separation so crews spread across flanks/head
    for idx in order.tolist():
        cand = (int(rr[idx]), int(cc[idx]))
        score = float(vals[idx])
        if all(_dist(cand, prev_c) >= min_sep_cells for prev_c, _ in selected):
            selected.append((cand, score))
            if len(selected) >= max_candidates:
                return selected

    # Second pass: fill remaining slots if frontier is compact
    if len(selected) < max_candidates:
        existing = {c for c, _ in selected}
        for idx in order.tolist():
            cand = (int(rr[idx]), int(cc[idx]))
            if cand not in existing:
                selected.append((cand, float(vals[idx])))
                existing.add(cand)
                if len(selected) >= max_candidates:
                    break

    return selected


def _assign_policy_b(
    state: SimulationState,
    crews: list[CrewState],
) -> tuple[dict[str, tuple[int, int] | None], np.ndarray]:
    """Policy B: Risk-aware, reachability-filtered, non-duplicate dynamic dispatch."""
    risk_map = compute_lookahead_risk_map(state)
    avail_crews = [c for c in crews if c.available]
    assignments: dict[str, tuple[int, int] | None] = {c.crew_id: None for c in crews}

    if not avail_crews:
        return assignments, risk_map

    candidates = _select_separated_risk_candidates(risk_map, max_candidates=28, min_sep_cells=2.2)

    # Fallback: if no unburned frontier cells have positive risk (e.g., fully encircled fire),
    # assign crews to remaining BURNING cells with no duplicates.
    if not candidates:
        br, bc = np.where(state.grid == BURNING)
        burning_cells = list(zip(br.tolist(), bc.tolist()))
        candidates = [(cell, 1.0) for cell in burning_cells[:28]]
        if not candidates:
            return assignments, risk_map

    n_crews = len(avail_crews)
    n_cands = len(candidates)

    # Cost matrix: lower is better.
    # Rewards high risk score; penalizes ETA beyond reachability window; penalizes
    # excessive travel distance.
    max_risk = max(s for _, s in candidates) + 1e-6
    cost = np.zeros((n_crews, n_cands), dtype=np.float64)

    for i, crew in enumerate(avail_crews):
        for j, (cell, risk_score) in enumerate(candidates):
            d = _dist(crew.pos, cell)
            eta_steps = d / max(crew.travel_limit_cells, 1)
            # Reachability penalty: cells that take > 4 steps to reach are at high
            # risk of being overrun before crew arrives (plus cooldown delay).
            cooldown_eta = eta_steps + 0.6 * crew.cooldown_remaining
            norm_risk = risk_score / max_risk
            # If risk is high and ETA exceeds ~3.5 steps, softly discount so crew
            # grabs a reachable high-risk sector instead of chasing an unreachable tail.
            reach_bonus = 1.0 / (1.0 + 0.35 * max(0.0, cooldown_eta - 1.5))
            utility = (1.6 * norm_risk * reach_bonus) - (0.045 * d)
            # Slight hysteresis bonus to reduce pointless ping-ponging when utility is equal
            if crew.assigned_target is not None and _dist(crew.assigned_target, cell) <= 1.5:
                utility += 0.08
            cost[i, j] = -utility

    # Solve optimal 1-to-1 assignment (zero duplicate targets!)
    row_ind, col_ind = linear_sum_assignment(cost)
    for r_i, c_j in zip(row_ind.tolist(), col_ind.tolist()):
        crew = avail_crews[r_i]
        assignments[crew.crew_id] = candidates[c_j][0]

    return assignments, risk_map


def _apply_policy_a_action(state: SimulationState, crew: CrewState, target: tuple[int, int] | None) -> int:
    """Move crew toward nearest active cell and suppress burning cells within reach."""
    if not crew.available:
        crew.status = "UNAVAILABLE"
        return 0
    if crew.cooldown_remaining > 0:
        crew.cooldown_remaining -= 1
        crew.status = "COOLDOWN"
        # Crew may still safely reposition slowly during rest? Keep stationary to make
        # cooldown visibly strict and auditable.
        return 0
    if target is None:
        crew.status = "IDLE"
        return 0

    _move_crew_toward(crew, target)
    crew.status = "MOVING"

    # Direct attack: extinguish BURNING cells adjacent to (or at) crew position
    reach = _cells_within_reach(crew.pos, radius=1)
    burning_reach = [cell for cell in reach if state.grid[cell] == BURNING]
    burning_reach.sort(key=lambda cell: _dist(crew.pos, cell))

    units_done = 0
    for cell in burning_reach:
        if units_done >= crew.work_capacity:
            break
        state.grid[cell] = BURNED_OUT
        state.burn_remaining[cell] = 0
        units_done += 1

    return units_done


def _apply_policy_b_action(
    state: SimulationState,
    crew: CrewState,
    target: tuple[int, int] | None,
    risk_map: np.ndarray,
) -> int:
    """Move crew toward assigned high-risk frontier cell; cut fireline or suppress."""
    if not crew.available:
        crew.status = "UNAVAILABLE"
        return 0
    if crew.cooldown_remaining > 0:
        crew.cooldown_remaining -= 1
        crew.status = "COOLDOWN"
        return 0
    if target is None:
        crew.status = "IDLE"
        return 0

    _move_crew_toward(crew, target)
    crew.status = "MOVING"

    reach = _cells_within_reach(crew.pos, radius=1)

    # Prioritize cutting FIRELINE on the highest-risk UNBURNED frontier cells within reach.
    # This stops the fire head cold and anchors around natural barriers.
    unburned_risky = [
        cell for cell in reach if state.grid[cell] == UNBURNED and risk_map[cell] > 0.0
    ]
    unburned_risky.sort(key=lambda cell: -float(risk_map[cell]))

    units_done = 0
    for cell in unburned_risky:
        if units_done >= crew.work_capacity:
            break
        state.grid[cell] = FIRELINE
        units_done += 1

    # Remaining capacity: directly suppress active burning cells within reach
    if units_done < crew.work_capacity:
        burning_reach = [cell for cell in reach if state.grid[cell] == BURNING]
        # Prefer burning cells adjacent to unburned high-fuel area
        burning_reach.sort(
            key=lambda cell: (
                -_count_unburned_neighbors(state.grid, cell),
                _dist(crew.pos, cell),
            )
        )
        for cell in burning_reach:
            if units_done >= crew.work_capacity:
                break
            state.grid[cell] = BURNED_OUT
            state.burn_remaining[cell] = 0
            units_done += 1

    return units_done


def _count_unburned_neighbors(grid: np.ndarray, cell: tuple[int, int]) -> int:
    r, c = cell
    r0, r1 = max(0, r - 1), min(GRID_SIZE, r + 2)
    c0, c1 = max(0, c - 1), min(GRID_SIZE, c + 2)
    return int(np.sum(grid[r0:r1, c0:c1] == UNBURNED))


@dataclass
class RunMetrics:
    """Summary metrics for a single policy run."""

    policy_id: str
    policy_label: str
    scenario_id: str
    steps_completed: int
    max_steps: int
    hectares_burned: float
    active_fire_ha: float
    peak_active_ha: float
    fireline_cells: int
    contained: bool
    status_label: str  # "Contained" or "Not contained"
    minutes_to_containment: int | None
    resource_units_used: int
    crew_distance_cells: float
    crew_distance_km: float
    available_crews: int
    total_crews: int

    def to_dict(self) -> dict[str, object]:
        return {
            "policy_id": self.policy_id,
            "policy_label": self.policy_label,
            "scenario_id": self.scenario_id,
            "steps_completed": self.steps_completed,
            "max_steps": self.max_steps,
            "hectares_burned": round(self.hectares_burned, 2),
            "active_fire_ha": round(self.active_fire_ha, 2),
            "peak_active_ha": round(self.peak_active_ha, 2),
            "fireline_cells": int(self.fireline_cells),
            "contained": bool(self.contained),
            "status_label": self.status_label,
            "minutes_to_containment": self.minutes_to_containment,
            "resource_units_used": int(self.resource_units_used),
            "crew_distance_cells": round(self.crew_distance_cells, 2),
            "crew_distance_km": round(self.crew_distance_km, 2),
            "available_crews": int(self.available_crews),
            "total_crews": int(self.total_crews),
        }


@dataclass
class DispatchSession:
    """Stateful runner for stepping/running a single policy on a scenario."""

    scenario: ScenarioConfig
    policy_id: PolicyId
    state: SimulationState = field(init=False)
    crews: list[CrewState] = field(init=False)
    history: list[dict[str, float | int]] = field(init=False, default_factory=list)
    peak_active_ha: float = field(init=False, default=0.0)
    last_risk_map: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.state = init_simulation(self.scenario)
        self.crews = [CrewState.from_spec(spec) for spec in self.scenario.crews]
        self.peak_active_ha = self.state.active_fire_ha
        self.last_risk_map = compute_lookahead_risk_map(self.state)
        self.history = [self._snapshot_history()]

    def _snapshot_history(self) -> dict[str, float | int]:
        return {
            "step": self.state.step,
            "minutes": self.state.step * STEP_MINUTES,
            "burned_ha": self.state.total_burned_ha,
            "active_ha": self.state.active_fire_ha,
            "fireline_cells": self.state.fireline_cells,
            "resource_units": sum(c.resource_units_used for c in self.crews),
            "distance_km": sum(c.distance_cells for c in self.crews) * (CELL_SIZE_M / 1000.0),
        }

    def is_done(self) -> bool:
        return self.state.contained or self.state.step >= self.scenario.max_steps

    def step(self) -> bool:
        """Advance one 10-minute step: dispatch crews, then advance fire spread."""
        if self.is_done():
            return False

        # Ensure weather matches current step before computing risk map
        self.state.weather = self.scenario.weather_at(self.state.step)

        if self.policy_id == "nearest_front":
            assignments = _assign_policy_a(self.state, self.crews)
            self.last_risk_map = compute_lookahead_risk_map(self.state)
            for crew in self.crews:
                target = assignments[crew.crew_id]
                crew.assigned_target = target
                units = _apply_policy_a_action(self.state, crew, target)
                _advance_cooldown_or_record_work(crew, units)
        elif self.policy_id == "risk_aware":
            assignments, risk_map = _assign_policy_b(self.state, self.crews)
            self.last_risk_map = risk_map
            for crew in self.crews:
                target = assignments[crew.crew_id]
                crew.assigned_target = target
                units = _apply_policy_b_action(self.state, crew, target, risk_map)
                _advance_cooldown_or_record_work(crew, units)
        else:
            raise ValueError(f"Unknown policy_id: {self.policy_id}")

        # Check immediate containment achieved by crew suppression BEFORE fire step
        if self.state.active_fire_cells == 0:
            self.state.step += 1
            self.state.contained = True
            self.state.containment_step = self.state.step
        else:
            step_fire(self.state, self.scenario)

        self.peak_active_ha = max(self.peak_active_ha, self.state.active_fire_ha)
        self.history.append(self._snapshot_history())
        return True

    def run_to_end(self) -> RunMetrics:
        while self.step():
            pass
        return self.metrics()

    def metrics(self) -> RunMetrics:
        total_dist_cells = sum(c.distance_cells for c in self.crews)
        contained = self.state.contained and self.state.active_fire_cells == 0
        minutes_to_contain = (
            self.state.containment_step * STEP_MINUTES
            if contained and self.state.containment_step is not None
            else None
        )
        return RunMetrics(
            policy_id=self.policy_id,
            policy_label=POLICY_LABELS[self.policy_id],
            scenario_id=self.scenario.scenario_id,
            steps_completed=self.state.step,
            max_steps=self.scenario.max_steps,
            hectares_burned=self.state.total_burned_ha,
            active_fire_ha=self.state.active_fire_ha,
            peak_active_ha=self.peak_active_ha,
            fireline_cells=self.state.fireline_cells,
            contained=contained,
            status_label=("Contained" if contained else "Not contained"),
            minutes_to_containment=minutes_to_contain,
            resource_units_used=sum(c.resource_units_used for c in self.crews),
            crew_distance_cells=total_dist_cells,
            crew_distance_km=total_dist_cells * (CELL_SIZE_M / 1000.0),
            available_crews=sum(1 for c in self.crews if c.available),
            total_crews=len(self.crews),
        )


def compare_policies(scenario: ScenarioConfig) -> dict[str, DispatchSession]:
    """Run Policy A and Policy B from the exact same scenario and seed."""
    sess_a = DispatchSession(scenario=scenario, policy_id="nearest_front")
    sess_b = DispatchSession(scenario=scenario, policy_id="risk_aware")
    sess_a.run_to_end()
    sess_b.run_to_end()
    return {"nearest_front": sess_a, "risk_aware": sess_b}
