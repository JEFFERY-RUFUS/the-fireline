"""Deterministic synthetic terrain layers, weather schedules, and scenarios.

All scenarios in this module are SYNTHETIC demo environments built for offline
simulation and policy comparison. They are NOT operational wildfire forecasts
and do NOT represent real GIS data or measured real-world fires.

Grid convention:
  - Shape: 64 x 64 cells
  - Cell size: 100 m x 100 m (1.0 hectare per cell; 4,096 ha total)
  - Time step: 10 minutes per step
  - Row index increases southward (+r = South, -r = North)
  - Col index increases eastward (+c = East, -c = West)

Wind convention:
  - wind_dir_deg is the compass bearing TOWARD which the wind blows:
    0 deg = North (-r, 0), 90 deg = East (0, +c),
    180 deg = South (+r, 0), 270 deg = West (0, -c).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

GRID_SIZE: int = 64
CELL_SIZE_M: float = 100.0
CELL_AREA_HA: float = (CELL_SIZE_M * CELL_SIZE_M) / 10_000.0  # 1.0 ha
STEP_MINUTES: int = 10


@dataclass(frozen=True)
class WeatherPoint:
    """Weather conditions for a single 10-minute simulation step."""

    wind_speed_ms: float  # m/s (at ~10 m reference height)
    wind_dir_deg: float  # compass bearing TOWARD which wind blows
    temp_c: float  # ambient air temperature (deg C)
    rel_humidity: float  # relative humidity (0..1)
    moisture_drift: float = 0.0  # additive change to surface moisture per step

    def wind_vector_rc(self) -> tuple[float, float]:
        """Unit vector (dr, dc) pointing in the direction wind blows."""
        rad = np.deg2rad(self.wind_dir_deg)
        return float(-np.cos(rad)), float(np.sin(rad))


@dataclass(frozen=True)
class CrewSpec:
    """Initial specification for a firefighting crew."""

    crew_id: str
    name: str
    start_pos: tuple[int, int]  # (row, col)
    travel_limit_cells: int = 4  # max cells moved per 10-min step (400 m / 10 min)
    work_capacity: int = 2  # max suppression/fireline resource units per active step
    cooldown_steps: int = 2  # rest steps triggered after hitting max_work_streak
    max_work_streak: int = 2  # consecutive working steps before cooldown
    available: bool = True


@dataclass
class TerrainLayers:
    """Separate physical/fuel layers on the 64 x 64 grid."""

    elevation: np.ndarray  # meters above datum, float32
    slope_deg: np.ndarray  # terrain slope magnitude in degrees, float32
    vegetation: np.ndarray  # fuel load / flammability index [0..1], float32
    moisture: np.ndarray  # fuel moisture content [0..1], float32
    barriers: np.ndarray  # permanent non-burnable cells (river, road, rock), bool

    def copy(self) -> "TerrainLayers":
        return TerrainLayers(
            elevation=self.elevation.copy(),
            slope_deg=self.slope_deg.copy(),
            vegetation=self.vegetation.copy(),
            moisture=self.moisture.copy(),
            barriers=self.barriers.copy(),
        )


@dataclass
class ScenarioConfig:
    """Complete deterministic definition of a simulation scenario."""

    scenario_id: str
    title: str
    description: str
    layers: TerrainLayers
    initial_fire: np.ndarray  # bool mask (64, 64)
    weather_schedule: list[WeatherPoint]
    crews: list[CrewSpec]
    max_steps: int
    seed: int = 42
    is_synthetic: bool = True
    notes: list[str] = field(default_factory=list)

    def weather_at(self, step: int) -> WeatherPoint:
        """Return weather for the given 0-based step (clamped to last entry)."""
        idx = max(0, min(step, len(self.weather_schedule) - 1))
        return self.weather_schedule[idx]


def compute_slope_deg(elevation: np.ndarray, cell_size_m: float = CELL_SIZE_M) -> np.ndarray:
    """Compute slope magnitude in degrees from elevation (meters) via central diff."""
    dz_dr, dz_dc = np.gradient(elevation.astype(np.float64), cell_size_m)
    grad_mag = np.hypot(dz_dr, dz_dc)
    return np.rad2deg(np.arctan(grad_mag)).astype(np.float32)


def _build_base_synthetic_terrain(seed: int = 42) -> TerrainLayers:
    """Create a deterministic, realistic-feeling 64x64 synthetic ridge/valley terrain."""
    rng = np.random.default_rng(seed)
    rr, cc = np.mgrid[0:GRID_SIZE, 0:GRID_SIZE].astype(np.float64)

    # Elevation: gentle valley on the SW, broad ridge rising diagonally toward NE,
    # secondary hill in the SE so wind shifts test different uphill runs.
    main_ridge = 420.0 * np.exp(-(((rr - 16.0) + 0.55 * (cc - 42.0)) ** 2) / 360.0)
    se_hill = 310.0 * np.exp(-(((rr - 46.0) ** 2) / 180.0 + ((cc - 46.0) ** 2) / 210.0))
    nw_spur = 190.0 * np.exp(-(((rr - 18.0) ** 2) / 220.0 + ((cc - 14.0) ** 2) / 160.0))
    undulation = 18.0 * np.sin(rr / 6.5) * np.cos(cc / 7.5) + 8.0 * np.sin((rr + cc) / 4.2)
    base_slope = 220.0 + 3.2 * cc - 2.4 * rr
    elevation = (base_slope + main_ridge + se_hill + nw_spur + undulation).astype(np.float32)

    slope_deg = compute_slope_deg(elevation, CELL_SIZE_M)

    # Vegetation (fuel load 0..1): dense timber/scrub corridors in central-east & SE,
    # moderate grass in SW valley, sparser near rocky crest.
    veg = 0.52 + 0.28 * np.exp(-(((rr - 26.0) ** 2) / 340.0 + ((cc - 36.0) ** 2) / 360.0))
    veg += 0.26 * np.exp(-(((rr - 45.0) ** 2) / 200.0 + ((cc - 38.0) ** 2) / 260.0))
    veg -= 0.22 * np.exp(-(((rr - 10.0) ** 2) / 90.0 + ((cc - 52.0) ** 2) / 110.0))
    veg += rng.normal(0.0, 0.04, size=(GRID_SIZE, GRID_SIZE))
    vegetation = np.clip(veg, 0.15, 0.98).astype(np.float32)

    # Natural barriers:
    barriers = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)

    # 1) Winding creek/river running roughly north-south on the far west side
    for r in range(GRID_SIZE):
        c_river = int(round(10.0 + 2.5 * np.sin(r / 8.0)))
        barriers[r, max(0, c_river)] = True
        if r % 3 == 0 and c_river + 1 < GRID_SIZE:
            barriers[r, c_river + 1] = True

    # 2) Narrow mountain road running diagonally through the eastern saddle (broken in places
    #    where overhanging canopy bridges it so fire can still flank around ends).
    for c in range(28, 59):
        r_road = int(round(8.0 + 0.85 * (c - 28)))
        if 0 <= r_road < GRID_SIZE and c not in (40, 41, 49):
            barriers[r_road, c] = True

    # 3) Small rocky ridge outcrop in the far NE corner
    rocky = ((rr - 9.0) ** 2) / 8.0 + ((cc - 54.0) ** 2) / 14.0 <= 1.0
    barriers |= rocky

    # Moisture [0..1]: wetter near the creek, drier on warm slopes & SE hill
    c_grid = cc - (10.0 + 2.5 * np.sin(rr / 8.0))
    river_wetness = 0.34 * np.exp(-(c_grid ** 2) / 28.0)
    ridge_dryness = 0.14 * np.clip((elevation - np.median(elevation)) / 260.0, -0.5, 1.0)
    moist = 0.28 + river_wetness - ridge_dryness + rng.normal(0.0, 0.025, size=(GRID_SIZE, GRID_SIZE))
    moisture = np.clip(moist, 0.08, 0.85).astype(np.float32)

    # Vegetation is zero on permanent barriers
    vegetation[barriers] = 0.0

    return TerrainLayers(
        elevation=elevation,
        slope_deg=slope_deg,
        vegetation=vegetation,
        moisture=moisture,
        barriers=barriers,
    )


def _initial_fire_patch(center: tuple[int, int] = (34, 24), radius: int = 2) -> np.ndarray:
    """Create a small circular deterministic starting fire patch."""
    mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    cr, cc = center
    rr, cc_grid = np.mgrid[0:GRID_SIZE, 0:GRID_SIZE]
    dist2 = (rr - cr) ** 2 + (cc_grid - cc) ** 2
    mask[dist2 <= radius ** 2] = True
    return mask


def _default_crews(disable_first: bool = False) -> list[CrewSpec]:
    """Four crews stationed around the perimeter road/valley access points."""
    return [
        CrewSpec(
            crew_id="C1",
            name="Alpha",
            start_pos=(30, 17),
            travel_limit_cells=4,
            work_capacity=2,
            cooldown_steps=2,
            max_work_streak=2,
            available=not disable_first,
        ),
        CrewSpec(
            crew_id="C2",
            name="Bravo",
            start_pos=(25, 31),
            travel_limit_cells=4,
            work_capacity=2,
            cooldown_steps=2,
            max_work_streak=2,
            available=True,
        ),
        CrewSpec(
            crew_id="C3",
            name="Charlie",
            start_pos=(42, 29),
            travel_limit_cells=4,
            work_capacity=2,
            cooldown_steps=2,
            max_work_streak=2,
            available=True,
        ),
        CrewSpec(
            crew_id="C4",
            name="Delta",
            start_pos=(35, 38),
            travel_limit_cells=4,
            work_capacity=2,
            cooldown_steps=2,
            max_work_streak=2,
            available=True,
        ),
    ]


def _make_steady_weather(
    steps: int,
    wind_speed_ms: float = 5.5,
    wind_dir_deg: float = 45.0,
    temp_c: float = 31.0,
    rel_humidity: float = 0.24,
) -> list[WeatherPoint]:
    return [
        WeatherPoint(
            wind_speed_ms=wind_speed_ms,
            wind_dir_deg=wind_dir_deg,
            temp_c=temp_c,
            rel_humidity=rel_humidity,
            moisture_drift=-0.002,
        )
        for _ in range(steps)
    ]


def _make_shift_weather(steps: int, shift_step: int = 10) -> list[WeatherPoint]:
    """Starts SW->NE (45 deg), shifts sharply at shift_step to NW->SE (135 deg)."""
    schedule: list[WeatherPoint] = []
    for t in range(steps):
        if t < shift_step:
            schedule.append(
                WeatherPoint(
                    wind_speed_ms=4.8,
                    wind_dir_deg=45.0,
                    temp_c=30.0,
                    rel_humidity=0.25,
                    moisture_drift=-0.002,
                )
            )
        else:
            schedule.append(
                WeatherPoint(
                    wind_speed_ms=7.0,
                    wind_dir_deg=135.0,
                    temp_c=33.0,
                    rel_humidity=0.19,
                    moisture_drift=-0.003,
                )
            )
    return schedule


def build_scenario(scenario_id: str, seed: int = 42, max_steps: int | None = None) -> ScenarioConfig:
    """Build one of the deterministic synthetic scenarios by ID."""
    builders: dict[str, Callable[[int, int | None], ScenarioConfig]] = {
        "steady_wind": _build_steady_wind,
        "wind_shift": _build_wind_shift,
        "one_crew_unavailable": _build_one_crew_unavailable,
        "extreme_uncontained": _build_extreme_uncontained,
    }
    if scenario_id not in builders:
        raise ValueError(f"Unknown scenario_id '{scenario_id}'. Choose from: {list(builders)}")
    return builders[scenario_id](seed, max_steps)


def list_scenarios() -> list[tuple[str, str]]:
    """Return list of (scenario_id, title) pairs."""
    return [
        ("steady_wind", "Steady Wind (SW → NE, 4 Crews)"),
        ("wind_shift", "Wind Shift at t=100 min (NE → SE, 4 Crews)"),
        ("one_crew_unavailable", "One Crew Unavailable (Wind Shift, 3 Crews)"),
        ("extreme_uncontained", "Extreme Uncontained Stress Test (2 Crews)"),
    ]


def _build_steady_wind(seed: int, max_steps: int | None) -> ScenarioConfig:
    steps = max_steps if max_steps is not None else 36
    layers = _build_base_synthetic_terrain(seed=seed)
    fire = _initial_fire_patch(center=(34, 24), radius=2) & (~layers.barriers)
    return ScenarioConfig(
        scenario_id="steady_wind",
        title="Steady Wind (SW → NE, 4 Crews)",
        description=(
            "Synthetic ridge-and-valley demo with steady 5.5 m/s wind blowing toward NE (45°). "
            "All 4 crews available."
        ),
        layers=layers,
        initial_fire=fire,
        weather_schedule=_make_steady_weather(steps, wind_speed_ms=5.5, wind_dir_deg=45.0),
        crews=_default_crews(disable_first=False),
        max_steps=steps,
        seed=seed,
        notes=["Deterministic synthetic terrain — NOT real GIS data."],
    )


def _build_wind_shift(seed: int, max_steps: int | None) -> ScenarioConfig:
    steps = max_steps if max_steps is not None else 36
    layers = _build_base_synthetic_terrain(seed=seed)
    fire = _initial_fire_patch(center=(34, 24), radius=2) & (~layers.barriers)
    return ScenarioConfig(
        scenario_id="wind_shift",
        title="Wind Shift at t=100 min (NE → SE, 4 Crews)",
        description=(
            "Synthetic demo starting with 4.8 m/s wind toward NE (45°), shifting sharply at "
            "step 10 (100 min) to 7.0 m/s toward SE (135°) aimed at the denser SE fuel hill."
        ),
        layers=layers,
        initial_fire=fire,
        weather_schedule=_make_shift_weather(steps, shift_step=10),
        crews=_default_crews(disable_first=False),
        max_steps=steps,
        seed=seed,
        notes=[
            "Wind shifts abruptly at step 10 (t = 100 min).",
            "Tests whether dispatch policies dynamically reassign crews to the new head.",
        ],
    )


def _build_one_crew_unavailable(seed: int, max_steps: int | None) -> ScenarioConfig:
    steps = max_steps if max_steps is not None else 36
    layers = _build_base_synthetic_terrain(seed=seed)
    fire = _initial_fire_patch(center=(34, 24), radius=2) & (~layers.barriers)
    return ScenarioConfig(
        scenario_id="one_crew_unavailable",
        title="One Crew Unavailable (Wind Shift, 3 Crews)",
        description=(
            "Same wind-shift scenario as above, except Crew Alpha (C1) is unavailable "
            "(mechanical delay / safety stand-down), leaving only 3 active crews."
        ),
        layers=layers,
        initial_fire=fire,
        weather_schedule=_make_shift_weather(steps, shift_step=10),
        crews=_default_crews(disable_first=True),
        max_steps=steps,
        seed=seed,
        notes=[
            "Crew Alpha (C1) is offline for the entire run.",
            "Highlights trade-offs under resource scarcity.",
        ],
    )


def _build_extreme_uncontained(seed: int, max_steps: int | None) -> ScenarioConfig:
    steps = max_steps if max_steps is not None else 18
    layers = _build_base_synthetic_terrain(seed=seed)
    layers.moisture = np.clip(layers.moisture - 0.14, 0.05, 0.85).astype(np.float32)
    fire = _initial_fire_patch(center=(34, 24), radius=3) & (~layers.barriers)
    crews = [
        CrewSpec("C1", "Alpha", (48, 16), travel_limit_cells=3, work_capacity=1, cooldown_steps=3, max_work_streak=1, available=True),
        CrewSpec("C2", "Bravo", (16, 48), travel_limit_cells=3, work_capacity=1, cooldown_steps=3, max_work_streak=1, available=True),
    ]
    weather = [
        WeatherPoint(
            wind_speed_ms=9.5,
            wind_dir_deg=55.0 if t < 8 else 125.0,
            temp_c=38.0,
            rel_humidity=0.12,
            moisture_drift=-0.005,
        )
        for t in range(steps)
    ]
    return ScenarioConfig(
        scenario_id="extreme_uncontained",
        title="Extreme Uncontained Stress Test (2 Crews)",
        description=(
            "Dry fuels, 9.5 m/s shifting winds, larger ignition, and 2 limited crews over "
            "180 minutes. Designed to verify 'Not contained' reporting."
        ),
        layers=layers,
        initial_fire=fire,
        weather_schedule=weather,
        crews=crews,
        max_steps=steps,
        seed=seed,
        notes=["Intentionally hard scenario demonstrating uncontained reporting."],
    )
