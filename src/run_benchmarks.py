"""Run deterministic offline simulation benchmarks and save results.

Runs both Policy A (nearest_front) and Policy B (risk_aware) on:
  - steady_wind
  - wind_shift
  - one_crew_unavailable
  - extreme_uncontained (verifies 'Not contained' reporting)

Saves outputs to `artifacts/scenario_results.json` and `artifacts/scenario_results.csv`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .dispatch import compare_policies
from .scenarios import build_scenario

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_JSON = ARTIFACTS_DIR / "scenario_results.json"
RESULTS_CSV = ARTIFACTS_DIR / "scenario_results.csv"

BENCHMARK_IDS = [
    "steady_wind",
    "wind_shift",
    "one_crew_unavailable",
    "extreme_uncontained",
]


def run_all_benchmarks(seed: int = 42) -> dict[str, object]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    scenarios_out: dict[str, object] = {}

    for sid in BENCHMARK_IDS:
        scenario = build_scenario(sid, seed=seed)
        sessions = compare_policies(scenario)
        m_a = sessions["nearest_front"].metrics().to_dict()
        m_b = sessions["risk_aware"].metrics().to_dict()

        delta_ha = round(float(m_b["hectares_burned"]) - float(m_a["hectares_burned"]), 2)
        delta_res = int(m_b["resource_units_used"]) - int(m_a["resource_units_used"])
        delta_km = round(float(m_b["crew_distance_km"]) - float(m_a["crew_distance_km"]), 2)

        t_a = m_a["minutes_to_containment"]
        t_b = m_b["minutes_to_containment"]
        delta_min = (int(t_b) - int(t_a)) if (t_a is not None and t_b is not None) else None

        scenarios_out[sid] = {
            "title": scenario.title,
            "description": scenario.description,
            "seed": scenario.seed,
            "max_steps": scenario.max_steps,
            "is_synthetic": True,
            "nearest_front": m_a,
            "risk_aware": m_b,
            "delta_b_minus_a": {
                "hectares_burned": delta_ha,
                "minutes_to_containment": delta_min,
                "resource_units_used": delta_res,
                "crew_distance_km": delta_km,
            },
        }
        records.append(m_a)
        records.append(m_b)

    payload = {
        "disclaimer": (
            "SYNTHETIC SIMULATION RESULTS ONLY. Not measured in real wildfires and "
            "not an operational fire forecast. Both policies used the exact same "
            "starting state, weather schedule, crew specs, resource limits, and seed."
        ),
        "seed": seed,
        "scenarios": scenarios_out,
    }
    RESULTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fieldnames = list(records[0].keys())
    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    return payload


def print_summary(payload: dict[str, object]) -> None:
    print("=== OFFLINE SYNTHETIC BENCHMARK RESULTS ===")
    print(payload["disclaimer"])
    print()
    header = (
        f"{'Scenario':<22} {'Policy':<15} {'Burned(ha)':>10} {'Active(ha)':>10} "
        f"{'Contain':>14} {'ResUnits':>8} {'Dist(km)':>9} {'LineCells':>9}"
    )
    print(header)
    print("-" * len(header))
    scenarios = payload["scenarios"]
    assert isinstance(scenarios, dict)
    for sid, info in scenarios.items():
        for pid in ("nearest_front", "risk_aware"):
            m = info[pid]
            cont = f"{m['minutes_to_containment']} min" if m["contained"] else "Not contained"
            print(
                f"{sid:<22} {pid:<15} {m['hectares_burned']:>10.1f} {m['active_fire_ha']:>10.1f} "
                f"{cont:>14} {m['resource_units_used']:>8} {m['crew_distance_km']:>9.2f} {m['fireline_cells']:>9}"
            )
    print()
    print(f"Saved JSON: {RESULTS_JSON}")
    print(f"Saved CSV:  {RESULTS_CSV}")


if __name__ == "__main__":
    out = run_all_benchmarks(seed=42)
    print_summary(out)
