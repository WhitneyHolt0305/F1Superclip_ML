"""Every chart in the dashboard. Each function takes data, returns a Plotly figure."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import theme as T

PCT = dict(tickformat=".0%", range=[0, 1])


# -----------------------------------------------------------------------------
# 1. Track map: WHERE on the lap the car is likely to superclip
# -----------------------------------------------------------------------------
def track_map(tm: pd.DataFrame, by_straight: pd.DataFrame) -> go.Figure:
    """tm = track outline points; by_straight = straight_id, prob_mean."""
    fig = go.Figure()

    # whole track in gray (corners stay quiet)
    loop = pd.concat([tm, tm.iloc[[0]]])
    fig.add_trace(go.Scatter(
        x=loop.x, y=loop.y, mode="lines",
        line=dict(color=T.NOT_STRAIGHT, width=6), hoverinfo="skip", showlegend=False,
    ))

    # straights colored by superclip chance
    st = tm.dropna(subset=["straight_id"]).merge(by_straight, on="straight_id", how="left")
    fig.add_trace(go.Scatter(
        x=st.x, y=st.y, mode="markers",
        marker=dict(size=10, color=st.prob_mean, colorscale=T.RISK_SCALE, cmin=0, cmax=1),
        customdata=st[["straight_id", "prob_mean"]],
        hovertemplate="<b>%{customdata[0]}</b><br>Superclip chance: %{customdata[1]:.0%}<extra></extra>",
        showlegend=False,
    ))

    # one label per straight, placed at its middle
    st = st.reset_index(drop=True)
    mid_idx = [idx[len(idx) // 2] for idx in st.groupby("straight_id").indices.values()]
    mids = st.loc[mid_idx]
    for _, r in mids.iterrows():
        fig.add_annotation(x=r.x, y=r.y, text=f"<b>{r.straight_id}</b> {r.prob_mean:.0%}",
                           showarrow=False, yshift=16, font=dict(size=12, color=T.TEXT),
                           bgcolor="rgba(25,25,25,0.75)")

    # start/finish marker
    fig.add_annotation(x=tm.x.iloc[0], y=tm.y.iloc[0], text="Start / Finish",
                       showarrow=True, arrowcolor=T.TEXT_2, ax=-40, ay=30,
                       font=dict(size=11, color=T.TEXT_2))

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(height=470, title="Superclip chance on each straight",
                      margin=dict(l=10, r=10, t=60, b=10))
    return fig


# -----------------------------------------------------------------------------
# 2. Chance per straight WITH the model's uncertainty (Bayesian interval)
# -----------------------------------------------------------------------------
def straight_intervals(df: pd.DataFrame) -> go.Figure:
    """df = straight_id, prob_mean, prob_low, prob_high (one driver)."""
    d = df.sort_values("prob_mean")
    fig = go.Figure(go.Scatter(
        x=d.prob_mean, y=d.straight_id, mode="markers",
        marker=dict(size=13, color=d.prob_mean, colorscale=T.RISK_SCALE, cmin=0, cmax=1,
                    line=dict(color=T.SURFACE, width=2)),
        error_x=dict(type="data", symmetric=False,
                     array=d.prob_high - d.prob_mean,
                     arrayminus=d.prob_mean - d.prob_low,
                     color=T.TEXT_2, thickness=2, width=0),
        customdata=d[["prob_low", "prob_high"]],
        hovertemplate=("<b>%{y}</b><br>Most likely: %{x:.0%}<br>"
                       "Range: %{customdata[0]:.0%} – %{customdata[1]:.0%}<extra></extra>"),
    ))
    fig.add_vline(x=0.5, line=dict(color=T.AXIS, dash="dot", width=1))
    fig.add_annotation(x=0.5, y=1.02, yref="paper", text="50%", showarrow=False,
                       font=dict(size=11, color=T.TEXT_2))
    fig.update_xaxes(title="Chance of superclipping", **PCT)
    fig.update_yaxes(title=None)
    fig.update_layout(height=460, showlegend=False,
                      title="How sure is the model?<br><span style='font-size:12px;color:#9c9c9c'>Dot = most likely · line = likely range (90% interval)</span>")
    return fig


# -----------------------------------------------------------------------------
# 3. Whole field: which drivers superclip where
# -----------------------------------------------------------------------------
def field_heatmap(df: pd.DataFrame, highlight: str, value: str = "prob_mean",
                  title: str = "Superclip chance by driver (most at risk on top)",
                  hover_label: str = "Superclip chance", zmax: float | None = 1.0) -> go.Figure:
    """df = driver, straight_id, <value>. Highlighted driver shown in bold."""
    wide = df.pivot_table(index="driver", columns="straight_id", values=value)
    wide = wide.loc[wide.mean(axis=1).sort_values().index]           # worst at top
    wide = wide[sorted(wide.columns, key=lambda s: int(str(s).lstrip("S"))
                       if str(s).lstrip("S").isdigit() else 0)]
    labels = [f"<b>{d}  (you)</b>" if d == highlight else d for d in wide.index]

    fig = go.Figure(go.Heatmap(
        z=wide.values, x=wide.columns, y=labels,
        colorscale=T.RISK_SCALE, zmin=0,
        zmax=zmax if zmax is not None else max(0.1, float(np.nanmax(wide.values))),
        xgap=2, ygap=2,
        colorbar=dict(tickformat=".0%", thickness=10, outlinewidth=0,
                      tickfont=dict(color=T.TEXT_2)),
        hovertemplate=f"<b>%{{y}}</b> on %{{x}}<br>{hover_label}: %{{z:.0%}}<extra></extra>",
    ))
    fig.update_layout(height=max(320, 24 * len(wide) + 110), title=title)
    fig.update_xaxes(side="top", showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


# -----------------------------------------------------------------------------
# 4. Speed trace: what superclipping looks like on a real lap
# -----------------------------------------------------------------------------
def speed_trace(a: pd.DataFrame, b: pd.DataFrame | None, name_a: str, name_b: str | None):
    """Speed on top, throttle below, same distance axis (two charts, not two y-axes)."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3],
                        vertical_spacing=0.06)

    a = a.sort_values("distance_m")
    for df, name, color in [(a, name_a, T.DRIVER_A), (b, name_b, T.DRIVER_B)]:
        if df is None:
            continue
        df = df.sort_values("distance_m")
        fig.add_trace(go.Scatter(x=df.distance_m, y=df.speed_kph, name=name,
                                 line=dict(color=color, width=2),
                                 hovertemplate=f"{name}: %{{y:.0f}} km/h<extra></extra>"),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=df.distance_m, y=df.throttle_pct, name=name,
                                 line=dict(color=color, width=2), showlegend=False,
                                 hovertemplate=f"{name}: %{{y:.0f}}%<extra></extra>"),
                      row=2, col=1)

    # shade where driver A is superclipping (added after traces so both rows get it)
    clip = a["superclip"].fillna(0).astype(int).to_numpy()
    dist = a["distance_m"].to_numpy()
    start = None
    for i, c in enumerate(clip):
        if c and start is None:
            start = dist[i]
        if (not c or i == len(clip) - 1) and start is not None:
            fig.add_vrect(x0=start, x1=dist[i], fillcolor=T.RISK, opacity=0.28,
                          line_width=0, row="all", col=1)
            start = None

    fig.update_yaxes(title="Speed (km/h)", row=1, col=1)
    fig.update_yaxes(title="Throttle %", range=[-5, 105], row=2, col=1)
    fig.update_xaxes(title="Distance around the lap (m)", row=2, col=1)
    fig.update_layout(height=520, hovermode="x unified",
                      title=f"Fastest lap: red zones = {name_a} flat out but not gaining speed")
    return fig


# -----------------------------------------------------------------------------
# 5. Speed trap ranking (superclipping caps top speed)
# -----------------------------------------------------------------------------
def speed_trap(laps: pd.DataFrame, highlight: str, compare: str | None) -> go.Figure:
    top = laps.groupby("driver")["speed_trap_kph"].max().sort_values()
    colors = [T.DRIVER_A if d == highlight else T.DRIVER_B if d == compare else T.MUTED
              for d in top.index]
    # dots, not bars: the axis does not start at zero, so bar length would mislead
    fig = go.Figure(go.Scatter(
        x=top.values, y=top.index, mode="markers+text",
        marker=dict(size=[13 if d in (highlight, compare) else 9 for d in top.index],
                    color=colors, line=dict(color=T.SURFACE, width=2)),
        text=[f"{v:.0f}" if d in (highlight, compare) else "" for d, v in top.items()],
        textposition="middle right", textfont=dict(color=T.TEXT),
        hovertemplate="<b>%{y}</b>: %{x:.1f} km/h<extra></extra>",
    ))
    fig.update_xaxes(title="Best speed-trap reading (km/h)",
                     range=[top.min() - 3, top.max() + 4])
    fig.update_yaxes(showgrid=True)
    fig.update_layout(height=max(380, 22 * len(top) + 80),
                      title="Top speed through the speed trap")
    return fig


# -----------------------------------------------------------------------------
# 6. Lap times through the session
# -----------------------------------------------------------------------------
def lap_times(laps: pd.DataFrame, drivers: list[str]) -> go.Figure:
    fig = go.Figure()
    colors = [T.DRIVER_A, T.DRIVER_B]
    for drv, color in zip(drivers, colors):
        d = laps[laps.driver == drv].sort_values("lap_number")
        cutoff = d.lap_time_s.median() * 1.07          # hide pit / slow laps
        d = d[d.lap_time_s <= cutoff]
        fig.add_trace(go.Scatter(
            x=d.lap_number, y=d.lap_time_s, name=drv, mode="lines+markers",
            line=dict(color=color, width=2), marker=dict(size=8),
            customdata=d[["compound"]],
            hovertemplate=f"<b>{drv}</b> lap %{{x}}<br>%{{y:.3f}} s · %{{customdata[0]}}<extra></extra>",
        ))
    fig.update_xaxes(title="Lap")
    fig.update_yaxes(title="Lap time (s)")
    fig.update_layout(height=380, title="Lap times (pit and slow laps hidden)",
                      hovermode="x unified")
    return fig


# -----------------------------------------------------------------------------
# 7. Tyre strategy for the whole field
# -----------------------------------------------------------------------------
def tyre_strategy(laps: pd.DataFrame, highlight: str) -> go.Figure:
    stints = (laps.groupby(["driver", "stint", "compound"])["lap_number"]
                  .agg(["min", "max"]).reset_index())
    order = laps.groupby("driver")["lap_number"].max().index.tolist()
    labels = {d: f"<b>{d}  (you)</b>" if d == highlight else d for d in order}
    fig = go.Figure()
    shown = set()
    for _, s in stints.iterrows():
        comp = str(s.compound).upper()
        fig.add_trace(go.Bar(
            x=[s["max"] - s["min"] + 1], y=[labels[s.driver]], base=[s["min"] - 1],
            orientation="h", name=comp.title(), legendgroup=comp,
            showlegend=comp not in shown,
            marker=dict(color=T.TYRES.get(comp, "#888888"),
                        line=dict(color=T.SURFACE, width=2)),
            hovertemplate=(f"<b>{s.driver}</b> stint {s.stint}<br>{comp.title()}: "
                           f"laps {s['min']}–{s['max']}<extra></extra>"),
        ))
        shown.add(comp)
    fig.update_layout(barmode="overlay", height=max(380, 22 * len(order) + 90),
                      title="Tyre strategy (each bar = one stint)")
    fig.update_xaxes(title="Lap")
    fig.update_yaxes(categoryorder="array", categoryarray=[labels[d] for d in order][::-1])
    return fig


# -----------------------------------------------------------------------------
# 8. Conditions: air and track temperature
# -----------------------------------------------------------------------------
def conditions(w: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for col, name, color in [("track_temp_c", "Track", T.TRACK_TEMP), ("air_temp_c", "Air", T.AIR_TEMP)]:
        fig.add_trace(go.Scatter(x=w.minute, y=w[col], name=name, mode="lines",
                                 line=dict(color=color, width=2),
                                 hovertemplate=f"{name}: %{{y:.1f}} °C<extra></extra>"))
        fig.add_annotation(x=w.minute.iloc[-1], y=w[col].iloc[-1], text=f"<b>{name}</b>",
                           showarrow=False, xanchor="left", xshift=6,
                           font=dict(color=T.TEXT, size=12))
    fig.update_xaxes(title="Minutes into the session")
    fig.update_yaxes(title="Temperature (°C)")
    fig.update_layout(height=340, showlegend=False, hovermode="x unified",
                      margin=dict(r=60), title="Air and track temperature")
    return fig


# -----------------------------------------------------------------------------
# 9. Model check: did the prediction improve once real track data came in?
# -----------------------------------------------------------------------------
def model_check(df: pd.DataFrame) -> go.Figure:
    """df = straight_id, prob_before, prob_after, actual_rate (already averaged)."""
    d = df.sort_values("actual_rate")
    fig = go.Figure()
    for _, r in d.iterrows():   # thin connector from guess to reality
        fig.add_shape(type="line", x0=min(r.prob_before, r.prob_after, r.actual_rate),
                      x1=max(r.prob_before, r.prob_after, r.actual_rate),
                      y0=r.straight_id, y1=r.straight_id,
                      line=dict(color=T.GRID, width=2))
    for col, name, color, symbol in [
        ("prob_before", "Before: no track data", T.BEFORE, "circle-open"),
        ("prob_after", "After qualifying", T.AFTER, "circle"),
        ("actual_rate", "Actual race", T.ACTUAL, "diamond"),
    ]:
        fig.add_trace(go.Scatter(
            x=d[col], y=d.straight_id, mode="markers", name=name,
            marker=dict(size=13, color=color, symbol=symbol,
                        line=dict(color=T.SURFACE, width=2)),
            hovertemplate=f"<b>%{{y}}</b><br>{name}: %{{x:.0%}}<extra></extra>",
        ))
    fig.update_xaxes(title="Superclip chance / actual share of laps", **PCT)
    fig.update_layout(height=380, title="Prediction vs. what actually happened")
    return fig


# -----------------------------------------------------------------------------
# 10. Teams: how much of the fastest lap each driver spent superclipping
# -----------------------------------------------------------------------------
def team_superclip(df: pd.DataFrame, highlight: str, compare: str | None) -> go.Figure:
    """df = driver, team, clip_m. Two dots per team, joined by a line."""
    order = df.groupby("team")["clip_m"].mean().sort_values().index.tolist()
    fig = go.Figure()
    for team in order:   # thin line from teammate to teammate
        g = df[df.team == team]
        fig.add_trace(go.Scatter(x=[g.clip_m.min(), g.clip_m.max()], y=[team, team],
                                 mode="lines", line=dict(color=T.GRID, width=3),
                                 hoverinfo="skip", showlegend=False))
    colors = [T.DRIVER_A if d == highlight else T.DRIVER_B if d == compare else T.MUTED
              for d in df.driver]
    sizes = [14 if d in (highlight, compare) else 10 for d in df.driver]
    # higher teammate labelled above the dot, lower one below, so names never overlap
    rank = df.groupby("team")["clip_m"].rank(method="first")
    positions = ["top center" if r > 1 else "bottom center" for r in rank]
    fig.add_trace(go.Scatter(
        x=df.clip_m, y=df.team, mode="markers+text", text=df.driver,
        textposition=positions, textfont=dict(size=12, color=T.TEXT_2),
        marker=dict(size=sizes, color=colors, line=dict(color=T.SURFACE, width=2)),
        hovertemplate="<b>%{text}</b> · %{y}<br>%{x:.0f} m superclipping<extra></extra>",
        showlegend=False,
    ))
    hi = max(float(df.clip_m.max()), 1.0)
    fig.update_xaxes(title="Metres spent superclipping on the fastest lap",
                     range=[-0.06 * hi, 1.08 * hi])
    fig.update_yaxes(categoryorder="array", categoryarray=order, showgrid=False)
    fig.update_layout(height=max(380, 34 * len(order) + 110),
                      title="Superclipping by team (one dot per driver)")
    return fig


# -----------------------------------------------------------------------------
# 11. Does superclipping cost top speed?
# -----------------------------------------------------------------------------
def clip_vs_speed(df: pd.DataFrame, highlight: str, compare: str | None) -> go.Figure:
    d = df.dropna(subset=["top_speed"])
    colors = [T.DRIVER_A if x == highlight else T.DRIVER_B if x == compare else T.MUTED
              for x in d.driver]
    # label the chosen drivers plus the two extremes so the chart reads on its own
    keep = {highlight, compare, d.loc[d.clip_m.idxmax(), "driver"] if len(d) else None,
            d.loc[d.top_speed.idxmax(), "driver"] if len(d) else None}
    fig = go.Figure(go.Scatter(
        x=d.clip_m, y=d.top_speed, mode="markers+text",
        text=[x if x in keep else "" for x in d.driver], textposition="top center",
        textfont=dict(color=T.TEXT, size=11),
        marker=dict(size=12, color=colors, line=dict(color=T.SURFACE, width=2)),
        customdata=d[["driver", "team"]],
        hovertemplate=("<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
                       "%{x:.0f} m superclipping<br>Top speed %{y:.0f} km/h<extra></extra>"),
    ))
    hi = max(float(d.clip_m.max()), 1.0) if len(d) else 1.0
    fig.update_xaxes(title="Metres spent superclipping on the fastest lap",
                     range=[-0.06 * hi, 1.1 * hi])
    fig.update_yaxes(title="Best speed-trap reading (km/h)")
    fig.update_layout(height=420, title="Superclipping vs. top speed (one dot per driver)")
    return fig


# -----------------------------------------------------------------------------
# 12. Team race pace
# -----------------------------------------------------------------------------
def team_pace(df: pd.DataFrame, highlight_team: str | None) -> go.Figure:
    """df = team, median, q25, q75, gap_s (already sorted fastest first)."""
    d = df.iloc[::-1]                                    # fastest at top
    colors = [T.DRIVER_A if t == highlight_team else T.MUTED for t in d.team]
    fig = go.Figure(go.Scatter(
        x=d["median"], y=d.team, mode="markers",
        marker=dict(size=12, color=colors, line=dict(color=T.SURFACE, width=2)),
        error_x=dict(type="data", symmetric=False, array=d.q75 - d["median"],
                     arrayminus=d["median"] - d.q25, color=T.AXIS, thickness=2, width=0),
        customdata=d[["gap_s", "laps"]],
        hovertemplate=("<b>%{y}</b><br>Typical lap %{x:.3f} s<br>"
                       "+%{customdata[0]:.3f} s to fastest team · %{customdata[1]} laps"
                       "<extra></extra>"),
    ))
    fig.update_xaxes(title="Typical race lap (s) · dot = median, line = middle half of laps")
    fig.update_yaxes(showgrid=False)
    fig.update_layout(height=max(380, 34 * len(d) + 110), title="Race pace by team")
    return fig


def _straight_order(ids) -> list:
    return sorted(set(ids), key=lambda s: int(str(s).lstrip("S")) if str(s).lstrip("S").isdigit() else 0)


# -----------------------------------------------------------------------------
# 13. Drivers side by side on every straight (replaces the forecast heatmap)
# -----------------------------------------------------------------------------
def driver_compare(df: pd.DataFrame, highlight: str, compare: str | None) -> go.Figure:
    """df = driver, straight_id, prob_mean, prob_low, prob_high (one track, whole grid).
    One row per straight: gray band = where the whole field sits, gray ticks = each other
    driver, blue/amber dot + line = your driver / comparison driver with the 90% range."""
    order = _straight_order(df.straight_id)[::-1]            # S1 at the top
    ypos = {s: i for i, s in enumerate(order)}
    fig = go.Figure()

    # field band (min to max of the grid) + one tick per other driver
    band = df.groupby("straight_id")["prob_mean"].agg(["min", "max", "median"]).reindex(order)
    for s, r in band.iterrows():
        fig.add_shape(type="line", x0=r["min"], x1=r["max"], y0=ypos[s], y1=ypos[s],
                      line=dict(color="#3a3a42", width=14), layer="below")
    others = df[~df.driver.isin([highlight, compare])]
    fig.add_trace(go.Scatter(
        x=others.prob_mean, y=[ypos[s] for s in others.straight_id], mode="markers",
        name="Rest of the field", marker=dict(symbol="line-ns-open", size=14, color=T.MUTED,
                                              line=dict(width=2, color=T.MUTED)),
        customdata=others[["driver", "straight_id"]],
        hovertemplate="<b>%{customdata[0]}</b> on %{customdata[1]}: %{x:.0%}<extra></extra>",
    ))

    # chosen drivers, nudged just above / below the band so both stay readable
    for drv, color, nudge in [(highlight, T.DRIVER_A, 0.2), (compare, T.DRIVER_B, -0.2)]:
        g = df[df.driver == drv]
        if not drv or g.empty:
            continue
        fig.add_trace(go.Scatter(
            x=g.prob_mean, y=[ypos[s] + nudge for s in g.straight_id], mode="markers", name=drv,
            marker=dict(size=13, color=color, line=dict(color=T.SURFACE, width=1.5)),
            error_x=dict(type="data", symmetric=False, array=g.prob_high - g.prob_mean,
                         arrayminus=g.prob_mean - g.prob_low, color=color, thickness=2, width=0),
            customdata=g[["straight_id", "prob_low", "prob_high"]],
            hovertemplate=(f"<b>{drv}</b> on %{{customdata[0]}}<br>Most likely %{{x:.0%}}"
                           "<br>Range %{customdata[1]:.0%}–%{customdata[2]:.0%}<extra></extra>"),
        ))
    fig.add_vline(x=0.5, line=dict(color=T.AXIS, dash="dot", width=1))
    fig.update_xaxes(title="Chance of superclipping (band = whole grid, dot = your driver)", **PCT)
    fig.update_yaxes(tickvals=list(range(len(order))), ticktext=order, showgrid=False,
                     range=[-0.6, len(order) - 0.4])
    fig.update_layout(height=max(340, 80 * len(order) + 130),
                      title="Your driver vs. the whole grid, straight by straight")
    return fig


# -----------------------------------------------------------------------------
# 14. Field vs. your driver on each straight (replaces the observed heatmap)
# -----------------------------------------------------------------------------
def field_by_straight(df: pd.DataFrame, highlight: str, compare: str | None) -> go.Figure:
    """df = driver, straight_id, share. Gray bar = field average, dots = chosen drivers."""
    order = _straight_order(df.straight_id)
    avg = df.groupby("straight_id")["share"].mean().reindex(order)
    fig = go.Figure(go.Bar(
        x=order, y=avg.values, name="Field average", marker=dict(color=T.MUTED),
        hovertemplate="<b>%{x}</b><br>Field average: %{y:.0%}<extra></extra>",
    ))
    for drv, color in [(highlight, T.DRIVER_A), (compare, T.DRIVER_B)]:
        if not drv:
            continue
        g = df[df.driver == drv].set_index("straight_id").reindex(order)
        fig.add_trace(go.Scatter(
            x=order, y=g["share"], mode="markers", name=drv,
            marker=dict(size=15, color=color, symbol="diamond", line=dict(color=T.SURFACE, width=2)),
            hovertemplate=f"<b>{drv}</b> on %{{x}}: %{{y:.0%}}<extra></extra>",
        ))
    top = max(0.1, float(np.nanmax([avg.max(), df["share"].max()])) * 1.15)
    fig.update_yaxes(title="Share of the straight spent superclipping", tickformat=".0%",
                     range=[0, top])
    fig.update_xaxes(title=None, showgrid=False)
    fig.update_layout(height=400, bargap=0.45,
                      title="Superclipping on each straight: field average vs. your driver")
    return fig
