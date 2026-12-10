"""Connect the dashboard to the group's real model output.

Reads files the model notebooks already saved in  data/processed/ :
    yas_mariana_straights.parquet   -> the model's 5 straights (number, start, length)
    yas_after.csv                   -> AFTER prediction (with practice + quali data)
    yas_final_comparison.csv        -> before vs after vs actual race

Writes (into dashboard/data/):
    predictions.csv    the pre-race forecast shown on the Superclipping tab
    model_check.csv    the Model check tab
    track_map.csv      same file, but the straights relabelled to match the model

Run from the dashboard folder:
    uv run python build_from_model.py
"""

from pathlib import Path

import pandas as pd

TRACK = "Yas Marina"          # must match the --track name used in fetch_openf1.py
SESSION = "Race"
HERE = Path(__file__).parent
OUT = HERE / "data"


def project_root() -> Path:
    """Walk up from this file until we find the folder with pyproject.toml."""
    for folder in [HERE, *HERE.parents]:
        if (folder / "pyproject.toml").exists():
            return folder
    raise SystemExit("Could not find the project folder (no pyproject.toml above this file).")


PROCESSED = project_root() / "data" / "processed"


def sid(n) -> str:
    """Model straight number 3 -> 'S3' (the label the dashboard uses)."""
    return f"S{int(n)}"


# --- 1. Relabel the track map with the MODEL's straights ----------------------
straights = pd.read_parquet(PROCESSED / "yas_mariana_straights.parquet")
tm_path = OUT / "track_map.csv"
tm = pd.read_csv(tm_path)
is_yas = tm["track"] == TRACK

tm.loc[is_yas, "straight_id"] = None
for _, s in straights.iterrows():
    on_it = is_yas & tm["distance_m"].between(s.start_m, s.start_m + s.straight_m)
    tm.loc[on_it, "straight_id"] = sid(s.straight_num)
tm.to_csv(tm_path, index=False)
print("track_map.csv relabelled:")
print(tm[is_yas].dropna(subset=["straight_id"]).groupby("straight_id").size()
      .rename("map points").to_string(), "\n")

# --- 2. predictions.csv = the AFTER forecast (what engineers see pre-race) ----
after = pd.read_csv(PROCESSED / "yas_after.csv")
pred = pd.DataFrame({
    "track": TRACK,
    "session": SESSION,
    "driver": after["driver"],
    "straight_id": after["straight_num"].map(sid),
    "straight_length_m": after["straight_m"],
    "prob_mean": after["chance"],
    "prob_low": after["low_90"],
    "prob_high": after["high_90"],
})
pred.to_csv(OUT / "predictions.csv", index=False)
print(f"predictions.csv: {len(pred)} rows, drivers = {sorted(pred.driver.unique())}")

# --- 3. model_check.csv = before vs after vs actual race ----------------------
final = pd.read_csv(PROCESSED / "yas_final_comparison.csv")
check = pd.DataFrame({
    "track": TRACK,
    "driver": final["driver"],
    "straight_id": final["straight_num"].map(sid),
    "prob_before": final["chance_before"],
    "prob_after": final["chance_after"],
    "actual_rate": final["actual_rate"],
}).dropna(subset=["actual_rate"])          # skip straights with no race laps
check.to_csv(OUT / "model_check.csv", index=False)
print(f"model_check.csv: {len(check)} rows")
print("\nDone. Refresh the dashboard in your browser.")
