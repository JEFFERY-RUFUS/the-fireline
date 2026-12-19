# Ooty Hacks Mission 01: THE FIRELINE

An **offline** wildfire spread simulation and firefighting dispatch decision-support prototype built with Python and Streamlit.

> **Important Disclaimers**
> 1. **Synthetic Simulation Only:** The 64×64 / 100 m / 10-minute simulator is a transparent, simplified physics-inspired model running on deterministic synthetic terrain. It is **NOT** an operational wildfire forecast, and simulated results were **NOT** measured in a real wildfire.
> 2. **Kaggle Public Substitute:** Google Research's [Next Day Wildfire Spread](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread) dataset (U.S., ~1 km resolution, daily intervals) is a **public substitute** and has **NOT been confirmed** as satisfying the organizers' mandatory core-data requirement. Do **NOT** upsample it or claim it validates 100 m or 10-minute forecasts.

---

## Project Structure

```text
the-fireline/
├── app.py                     # Offline Streamlit UI (3 separate tabs)
├── requirements.txt           # CPU-friendly Python dependencies
├── data/
│   └── raw/                   # Place extracted Kaggle TFRecord files here
├── artifacts/                 # Saved benchmark results & Kaggle model/status
├── src/
│   ├── scenarios.py           # 64×64 layers, wind schedules, deterministic scenarios
│   ├── simulation.py          # Simplified physics-inspired 10-min spread engine
│   ├── dispatch.py            # Crew model + Policy A & Policy B + metrics
│   ├── run_benchmarks.py      # Runs & saves steady wind, wind shift, 1-crew-off, uncontained
│   ├── data_loader.py         # Kaggle TFRecord inspector/loader + OrganizerDatasetLoader stub
│   ├── model.py               # Candidate-cell features, masking, baseline & LogisticRegression
│   ├── train.py               # Offline training/eval CLI (honest "Not trained" when missing)
│   └── viz.py                 # Offline Matplotlib maps, legends, and Kaggle plots
└── tests/
    └── test_fireline.py       # Unit & integration tests
```

---

## Windows Setup & Offline Run Commands

Open PowerShell inside `the-fireline\`:

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run unit & integration tests
pytest -v

# 4. Run deterministic offline simulation benchmarks (saves artifacts/scenario_results.json & .csv)
python -m src.run_benchmarks

# 5. Inspect Kaggle data / train model (writes "Not trained" honestly if data/raw/ is empty)
python -m src.train --data-dir data/raw

# 6. Launch offline Streamlit demo (zero cloud APIs, zero login, zero DB, zero live tiles)
streamlit run app.py
```

---

## Manual Kaggle Dataset Download & Extraction Steps

No credentials are requested by this app. If you want to train and evaluate the spread model on real Kaggle data:

1. Open [https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread) in your browser and download `archive.zip`.
2. Extract its contents directly into:
   `the-fireline\data\raw\`
3. Confirm the folder contains:
   - `next_day_wildfire_spread_train_*.tfrecord`
   - `next_day_wildfire_spread_eval_*.tfrecord`
   - `next_day_wildfire_spread_test_*.tfrecord`
   (and any accompanying README/metadata file).
4. Run:
   ```powershell
   python -m src.train --data-dir data/raw --max-train 200 --max-val 60 --max-test 100
   ```
5. Refresh the **Kaggle Spread Model (Separate)** tab in Streamlit.

The loader keeps original train/eval/test splits intact (never random pixel splits), uses pure-Python TFRecord parsing (no TensorFlow required), masks out unknown target cells (`FireMask == -1`), never uses `FireMask` as an input, evaluates an 8-neighbor adjacent spread baseline and Logistic Regression on the **exact same held-out examples and eligible candidate cells**, and saves `artifacts/kaggle_model.joblib`, `artifacts/kaggle_metrics.json`, and `artifacts/kaggle_example.npz`.

---

## Simulator Assumptions, Units & Policies

- **Grid:** `64 × 64` cells, `100 m × 100 m` (`1.0 ha` per cell, `4,096 ha` total), `10-minute` steps.
- **Wind convention:** `wind_dir_deg` is the compass bearing **toward which** the wind blows (`0° = North`, `90° = East`, `180° = South`, `270° = West`).
- **Separate layers:** `elevation` (m), `slope_deg` (deg), `vegetation` (0–1 fuel index), `moisture` (0–1), `barriers` (bool mask: river, road, rocky outcrop).
- **Per-neighbor spread probability:**
  `p(i → j) = clip(0.22 × dist_factor × veg[j] × max(0, 1 − 1.15 × moisture[j]) × exp(0.24 × wind_ms × max(cos θ, −0.45)) × exp(clip(3.2 × (elev[j] − elev[i]) / dist_m, −0.8, 1.6)), 0.0, 0.92)`
- **Crew parameters:** `travel_limit_cells=4` (400 m/step), `work_capacity=2` units/step, `max_work_streak=2`, `cooldown_steps=2`, `available` flag.
- **Policy A (`nearest_front`):** Each available crew greedily targets the nearest active burning cell and performs direct suppression. Duplicate assignments allowed.
- **Policy B (`risk_aware`):** Computes lookahead spread risk (immediate probability × downwind fuel corridor), discounts unreachable ETA targets, assigns crews 1-to-1 via Hungarian matching (`scipy.optimize.linear_sum_assignment`) with spatial separation to avoid duplicate assignments, reassigns dynamically on wind shifts, cuts `FIRELINE` ahead of the active head, and suppresses residual active cells.
- **Uncontained reporting:** If the horizon ends with active fire remaining, containment time is reported as `None` and status is `"Not contained"`.

---

## Adding the Official Organizer Dataset Later

Implement `OrganizerDatasetLoader.inspect()` and `OrganizerDatasetLoader.load_splits()` in `src/data_loader.py` (inheriting `BaseWildfireDatasetLoader`), then run:

```powershell
python -m src.train --source organizer --data-dir <path-to-organizer-data>
```

---

## Pushing to GitHub (Manual Steps if Git / Auth Are Not Yet Installed)

If `git` is not installed on your machine or `gh` is not logged in:

```powershell
winget install --id Git.Git -e --source winget
gh auth login
cd the-fireline
git init
git add .
git commit -m "Initial commit: Ooty Hacks Mission 01 THE FIRELINE offline prototype"
gh repo create the-fireline --public --source=. --remote=origin --push
```
