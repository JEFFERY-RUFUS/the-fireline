"""Simplified physics-inspired 10-minute wildfire spread engine.

IMPORTANT DISCLAIMER:
  This is a transparent, simplified cellular-automata simulation for hackathon
  demonstration and dispatch-policy comparison ONLY. It is NOT an operational
  wildfire forecast, does NOT model spotting/crown-fire physics or 3D weather
  coupling, and has NOT been calibrated against real Indian or U.S. wildfires.

State codes (int8, shape 64x64):
  0 = UNBURNED
  1 = BURNING
  2 = BURNED_OUT
  3 = BARRIER   (permanent river, road, or rocky outcrop)
  4 = FIRELINE  (crew-constructed containment line)

Per-neighbor ignition probability over one 10-minute step (100 m cell spacing):
  p(i -> j) = clip(BASE_IGNITION * dist_factor * fuel_factor
                   * wind_factor * slope_factor, 0.0, P_MAX)

where:
  - dist_factor  = 1.0 (cardinal, 100 m) or 1/sqrt(2) (diagonal, 141.4 m)
  - fuel_factor  = vegetation[j] * max(0.0, 1.0 - 1.15 * moisture[j])
  - wind_factor  = exp(0.24 * wind_speed_ms * max(cos_theta_wind, -0.45))
  - slope_factor = exp(clip(3.2 * (elev[j] - elev[i]) / dist_m, -0.8, 1.6))

Multiple burning 8-neighbors combine independently:
  P_ignite(j) = 1 - prod_i (1 - p(i -> j))

Deterministic execution:
  Each SimulationState owns its own numpy PCG64 RNG seeded from ScenarioConfig.seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .scenarios import (
    CELL_AREA_HA,
    CELL_SIZE_M,
    GRID_SIZE,
    STEP_MINUTES,
    ScenarioConfig,
    TerrainLayers,
    WeatherPoint,
)

# Cell state constants
UNBURNED: int = 0
BURNING: int = 1
BURNED_OUT: int = 2
BARRIER: int = 3
FIRELINE: int = 4

STATE_LABELS: dict[int, str] = {
    UNBURNED: "Unburned Vegetation",
    BURNING: "Active Fire",
    BURNED_OUT: "Burned Out",
    BARRIER: "Natural Barrier",
    FIRELINE: "Crew Fireline",
}

# Spread model constants (explicitly documented; simplified demo parameters)
BASE_IGNITION_RATE: float = 0.22
WIND_COEFF: float = 0.24
WIND_BACKING_FLOOR: float = -0.45
SLOPE_COEFF: float = 3.2
MOISTURE_DAMP_COEFF: float = 1.15
P_MAX: float = 0.92
MIN_BURN_STEPS: int = 2
BASE_BURN_STEPS: int = 3
VEG_BURN_STEPS: float = 4.0

# 8-connected neighbor offsets: (dr, dc, dist_cells, unit_dr, unit_dc)
NEIGHBORS_8: list[tuple[int, int, float, float, float]] = []
for _dr in (-1, 0, 1):
    for _dc in (-1, 0, 1):
        if _dr == 0 and _dc == 0:
            continue
        _d = float(np.hypot(_dr, _dc))
        NEIGHBORS_8.append((_dr, _dc, _d, _dr / _d, _dc / _d))


@dataclass
class SimulationState:
    """Mutable state of a single simulation run."""

    step: int
    grid: np.ndarray  # int8 (64, 64)
    burn_remaining: np.ndarray  # int16 (64, 64) steps left before BURNED_OUT
    moisture: np.ndarray  # float32 (64, 64) dynamic surface fuel moisture
    layers: TerrainLayers  # elevation, slope_deg, vegetation, base moisture, barriers
    rng: np.random.Generator
    weather: WeatherPoint
    contained: bool = False
    containment_step: int | None = None
    last_ignition_prob: np.ndarray = field(
        default_factory=lambda: np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    )

    @property
    def active_fire_cells(self) -> int:
        return int(np.sum(self.grid == BURNING))

    @property
    def burned_out_cells(self) -> int:
        return int(np.sum(self.grid == BURNED_OUT))

    @property
    def total_burned_ha(self) -> float:
        return float(np.sum((self.grid == BURNING) | (self.grid == BURNED_OUT))) * CELL_AREA_HA

    @property
    def active_fire_ha(self) -> float:
        return float(self.active_fire_cells) * CELL_AREA_HA

    @property
    def fireline_cells(self) -> int:
        return int(np.sum(self.grid == FIRELINE))


def init_simulation(scenario: ScenarioConfig) -> SimulationState:
    """Initialize a fresh SimulationState from a ScenarioConfig."""
    layers = scenario.layers.copy()
    grid = np.full((GRID_SIZE, GRID_SIZE), UNBURNED, dtype=np.int8)
    grid[layers.barriers] = BARRIER

    fire_mask = scenario.initial_fire & (~layers.barriers)
    grid[fire_mask] = BURNING

    burn_remaining = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int16)
    veg_steps = np.maximum(
        MIN_BURN_STEPS,
        np.rint(BASE_BURN_STEPS + VEG_BURN_STEPS * layers.vegetation).astype(np.int16),
    )
    burn_remaining[fire_mask] = veg_steps[fire_mask]

    rng = np.random.Generator(np.random.PCG64(scenario.seed))
    weather = scenario.weather_at(0)
    active = int(np.sum(grid == BURNING))
    return SimulationState(
        step=0,
        grid=grid,
        burn_remaining=burn_remaining,
        moisture=layers.moisture.copy(),
        layers=layers,
        rng=rng,
        weather=weather,
        contained=(active == 0),
        containment_step=(0 if active == 0 else None),
    )


def compute_spread_probabilities(
    grid: np.ndarray,
    layers: TerrainLayers,
    moisture: np.ndarray,
    weather: WeatherPoint,
    base_rate: float = BASE_IGNITION_RATE,
) -> np.ndarray:
    """Compute per-cell probability of igniting in the next 10-min step.

    Only UNBURNED cells adjacent (8-connected) to at least one BURNING cell
    receive non-zero probability. BARRIER and FIRELINE cells always have 0.0.
    """
    h, w = grid.shape
    non_ignite = np.ones((h, w), dtype=np.float64)
    eligible = grid == UNBURNED

    burning = grid == BURNING
    if not np.any(burning) or not np.any(eligible):
        return np.zeros((h, w), dtype=np.float32)

    w_dr, w_dc = weather.wind_vector_rc()
    elev = layers.elevation.astype(np.float64)
    veg = layers.vegetation.astype(np.float64)
    moist = moisture.astype(np.float64)

    fuel_all = veg * np.maximum(0.0, 1.0 - MOISTURE_DAMP_COEFF * moist)

    for dr, dc, dist_cells, u_dr, u_dc in NEIGHBORS_8:
        # Source burning cell is at (r - dr, c - dc), target cell is at (r, c)
        src_r0 = max(0, -dr)
        src_r1 = h - max(0, dr)
        src_c0 = max(0, -dc)
        src_c1 = w - max(0, dc)

        dst_r0 = max(0, dr)
        dst_r1 = h - max(0, -dr)
        dst_c0 = max(0, dc)
        dst_c1 = w - max(0, -dc)

        src_burn = burning[src_r0:src_r1, src_c0:src_c1]
        dst_elig = eligible[dst_r0:dst_r1, dst_c0:dst_c1]
        active_pair = src_burn & dst_elig
        if not np.any(active_pair):
            continue

        dist_m = dist_cells * CELL_SIZE_M
        dist_factor = 1.0 / dist_cells

        cos_wind = u_dr * w_dr + u_dc * w_dc
        wind_factor = float(np.exp(WIND_COEFF * weather.wind_speed_ms * max(cos_wind, WIND_BACKING_FLOOR)))

        elev_diff = elev[dst_r0:dst_r1, dst_c0:dst_c1] - elev[src_r0:src_r1, src_c0:src_c1]
        tan_slope = elev_diff / dist_m
        slope_factor = np.exp(np.clip(SLOPE_COEFF * tan_slope, -0.8, 1.6))

        p_pair = base_rate * dist_factor * fuel_all[dst_r0:dst_r1, dst_c0:dst_c1] * wind_factor * slope_factor
        p_pair = np.clip(p_pair, 0.0, P_MAX)

        sub_non_ignite = non_ignite[dst_r0:dst_r1, dst_c0:dst_c1]
        sub_non_ignite[active_pair] *= 1.0 - p_pair[active_pair]

    prob = np.where(eligible, 1.0 - non_ignite, 0.0)
    return prob.astype(np.float32)


def compute_lookahead_risk_map(
    state: SimulationState,
    weather: WeatherPoint | None = None,
) -> np.ndarray:
    """Compute a tactical risk score for unburned frontier cells.

    Combines immediate ignition probability with local downwind fuel load and
    uphill exposure so Risk-Aware dispatch prioritizes cells that would cause
    the largest future fire growth if left unguarded.
    """
    w = weather if weather is not None else state.weather
    p_now = compute_spread_probabilities(state.grid, state.layers, state.moisture, w)
    if not np.any(p_now > 0):
        return p_now

    h, wd = state.grid.shape
    w_dr, w_dc = w.wind_vector_rc()
    fuel_dry = state.layers.vegetation.astype(np.float64) * np.maximum(
        0.05, 1.0 - 0.9 * state.moisture.astype(np.float64)
    )
    # Downwind fuel corridor lookahead (1..3 cells ahead along the wind vector)
    corridor = np.zeros((h, wd), dtype=np.float64)
    rr, cc = np.where(p_now > 0.0)
    for r, c in zip(rr.tolist(), cc.tolist()):
        score = 0.0
        weight_sum = 0.0
        for k in (1, 2, 3):
            nr = int(round(r + k * w_dr))
            nc = int(round(c + k * w_dc))
            if 0 <= nr < h and 0 <= nc < wd and state.grid[nr, nc] == UNBURNED:
                wt = 1.0 / k
                elev_bonus = 1.0 + np.clip(
                    (float(state.layers.elevation[nr, nc]) - float(state.layers.elevation[r, c])) / 120.0,
                    -0.2,
                    0.8,
                )
                score += wt * float(fuel_dry[nr, nc]) * elev_bonus
                weight_sum += wt
            else:
                # Blocked by barrier/fireline/burned area downwind reduces threat!
                weight_sum += 0.5 / k
        corridor_factor = 0.4 + (score / max(weight_sum, 1e-6))
        corridor[r, c] = corridor_factor

    risk = p_now.astype(np.float64) * (0.55 + 0.85 * corridor)
    return risk.astype(np.float32)


def step_fire(state: SimulationState, scenario: ScenarioConfig) -> dict[str, float | int]:
    """Advance fire physics and weather by one 10-minute step."""
    weather = scenario.weather_at(state.step)
    state.weather = weather

    # Update surface moisture slowly according to weather schedule
    if weather.moisture_drift != 0.0:
        state.moisture = np.clip(state.moisture + weather.moisture_drift, 0.04, 0.90).astype(np.float32)

    probs = compute_spread_probabilities(state.grid, state.layers, state.moisture, weather)
    state.last_ignition_prob = probs

    # Sample new ignitions using the state's seeded RNG
    rolls = state.rng.random(state.grid.shape, dtype=np.float64)
    new_ignitions = (state.grid == UNBURNED) & (rolls < probs)

    # Advance burn timers on currently burning cells
    currently_burning = state.grid == BURNING
    state.burn_remaining[currently_burning] -= 1
    burnouts = currently_burning & (state.burn_remaining <= 0)
    state.grid[burnouts] = BURNED_OUT
    state.burn_remaining[burnouts] = 0

    # Apply new ignitions
    if np.any(new_ignitions):
        state.grid[new_ignitions] = BURNING
        veg_steps = np.maximum(
            MIN_BURN_STEPS,
            np.rint(BASE_BURN_STEPS + VEG_BURN_STEPS * state.layers.vegetation).astype(np.int16),
        )
        state.burn_remaining[new_ignitions] = veg_steps[new_ignitions]

    state.step += 1

    active = state.active_fire_cells
    if active == 0 and not state.contained:
        state.contained = True
        state.containment_step = state.step

    return {
        "step": state.step,
        "minutes": state.step * STEP_MINUTES,
        "new_ignitions": int(np.sum(new_ignitions)),
        "burnouts": int(np.sum(burnouts)),
        "active_fire_cells": active,
        "burned_ha": state.total_burned_ha,
    }


def run_uncontrolled(scenario: ScenarioConfig) -> dict[str, object]:
    """Run a single deterministic scenario end-to-end with no crews (sanity check)."""
    state = init_simulation(scenario)
    history = []
    for _ in range(scenario.max_steps):
        if state.contained:
            break
        info = step_fire(state, scenario)
        history.append(info)
    minutes_to_contain = state.containment_step * STEP_MINUTES if state.contained and state.containment_step is not None else None
    return {
        "scenario_id": scenario.scenario_id,
        "steps_completed": state.step,
        "hectares_burned": state.total_burned_ha,
        "active_fire_ha": state.active_fire_ha,
        "contained": state.contained,
        "status_label": "Contained" if state.contained else "Not contained",
        "minutes_to_containment": minutes_to_contain,
        "final_grid": state.grid.copy(),
        "history": history,
    }
