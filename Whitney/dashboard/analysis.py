"""Summary tables for the driver and team views.

Uses the same superclip rule as the group's model notebook
(PredictSuperclipping.qmd):
  - flat out = throttle >= 99%
  - superclip = 4 or more readings in a row with no speed gain while flat out
"""

import numpy as np
import pandas as pd

FULL_THROTTLE = 99
CLIP_READINGS = 4


def tag_superclip(tele: pd.DataFrame) -> pd.DataFrame:
    """Re-flag superclipping on every lap trace with the model's rule."""
    out = []
    for _, g in tele.groupby(["track", "session", "driver"], sort=False):
        g = g.sort_values("distance_m").copy()
        flat = g["throttle_pct"] >= FULL_THROTTLE
        run = (flat != flat.shift()).cumsum()                     # each flat-out stretch
        not_rising = (g["speed_kph"].diff() <= 0) & flat
        stall = (not_rising != not_rising.shift()).cumsum()       # each "no gain" streak
        streak = not_rising.groupby([run, stall]).transform("size").where(not_rising, 0)
        g["superclip"] = (streak >= CLIP_READINGS).astype(int)
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else tele


def clip_by_driver(tele: pd.DataFrame, laps: pd.DataFrame, teams: dict) -> pd.DataFrame:
    """Per driver: metres spent superclipping on their fastest lap + top speed."""
    rows = []
    for drv, g in tele.groupby("driver"):
        g = g.sort_values("distance_m")
        step = g["distance_m"].diff().clip(lower=0).fillna(0)
        rows.append({"driver": drv,
                     "clip_m": float((step * g["superclip"]).sum()),
                     "lap_m": float(g["distance_m"].max())})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    trap = laps.groupby("driver")["speed_trap_kph"].max().rename("top_speed")
    df = df.merge(trap, on="driver", how="left")
    df["team"] = df["driver"].map(teams).fillna("Unknown")
    return df


def clip_by_straight(tele: pd.DataFrame, track_map: pd.DataFrame) -> pd.DataFrame:
    """Share of each straight spent superclipping, per driver (fastest lap)."""
    spans = (track_map.dropna(subset=["straight_id"])
             .groupby("straight_id")["distance_m"].agg(["min", "max"]))
    rows = []
    for drv, g in tele.groupby("driver"):
        for sid, s in spans.iterrows():
            on = g[g["distance_m"].between(s["min"], s["max"])]
            if len(on):
                rows.append({"driver": drv, "straight_id": sid,
                             "share": float(on["superclip"].mean())})
    return pd.DataFrame(rows)


def team_pace(laps: pd.DataFrame, teams: dict) -> pd.DataFrame:
    """Typical race lap per team (pit and slow laps removed)."""
    L = laps.dropna(subset=["lap_time_s"]).copy()
    if L.empty:
        return L
    med = L.groupby("driver")["lap_time_s"].transform("median")
    L = L[L["lap_time_s"] <= med * 1.07]
    L["team"] = L["driver"].map(teams).fillna("Unknown")
    out = (L.groupby("team")["lap_time_s"]
             .agg(median="median",
                  q25=lambda s: np.quantile(s, 0.25),
                  q75=lambda s: np.quantile(s, 0.75),
                  laps="size")
             .reset_index())
    out["gap_s"] = out["median"] - out["median"].min()
    return out.sort_values("median")
