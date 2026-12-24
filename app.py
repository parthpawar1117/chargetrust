"""ChargeTrust — Streamlit app.  Run:  streamlit run app.py"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from src.config import MODELS, REPORTS, SCENARIOS
from src.evaluation import run_request
from src.feature_engineering import build_world, station_history
from src.pipeline import load_scenario, load_stations
from src.recommendation_engine import STRATEGY_LABELS, Recommender
from src.simulator import simulate_network

st.set_page_config(page_title="ChargeTrust", page_icon="⚡", layout="wide")

GREEN, AMBER, RED, NAVY, CARD = "#2EE59D", "#FFB020", "#FF5C6C", "#0B1220", "#131C2E"
st.markdown(f"""
<style>
  .block-container {{ padding-top: 1.6rem; max-width: 1400px; }}
  h1, h2, h3 {{ letter-spacing: -0.01em; }}
  .ct-hero {{ display:flex; align-items:baseline; gap:14px; margin-bottom:.2rem; }}
  .ct-hero h1 {{ font-size: 2.6rem !important; font-weight: 800 !important; margin:0; padding:0 !important; color:#E8EEF7; }}
  .ct-hero span {{ color:#93A1B8; font-size:1.05rem; }}
  .ct-badge {{ display:inline-block; padding:3px 10px; border-radius:999px; font-size:.78rem; font-weight:600;
               border:1px solid #22304A; color:#93A1B8; margin-right:6px; }}
  .ct-badge.real {{ color:{GREEN}; border-color:#1f6b4f; }}
  .ct-badge.sim {{ color:{AMBER}; border-color:#6b5320; }}
  .ct-card {{ background:{CARD}; border:1px solid #22304A; border-radius:14px; padding:16px 18px; height:100%; }}
  .ct-card h4 {{ margin:0 0 6px 0; font-size:.82rem; color:#93A1B8; text-transform:uppercase; letter-spacing:.08em; }}
  .ct-card .v {{ font-size:1.7rem; font-weight:700; color:#E8EEF7; }}
  .ct-card .s {{ font-size:.82rem; color:#93A1B8; }}
  .ct-best {{ border-color:#1f6b4f; background:linear-gradient(135deg,#0f2a22 0%, {CARD} 70%); }}
  .ct-explain {{ border-left:4px solid {GREEN}; background:#0E1626; padding:12px 16px; border-radius:8px; color:#C9D3E3; }}
</style>""", unsafe_allow_html=True)

PLACES = {  # approximate locality centres, for picking a start point
    "AIT Pune, Dighi": (18.6111, 73.8779), "Shivajinagar": (18.5308, 73.8475), "Hinjewadi Phase 1": (18.5913, 73.7389),
    "Kharadi": (18.5515, 73.9348), "Kothrud": (18.5074, 73.8077), "Pune Railway Station": (18.5286, 73.8743),
    "Pimpri": (18.6298, 73.7997), "Hadapsar": (18.5089, 73.9260),
}


@st.cache_resource
def models():
    return joblib.load(MODELS / "availability_model.pkl"), joblib.load(MODELS / "wait_time_model.pkl")


@st.cache_resource
def scenario_world(name):
    return load_scenario(name)


@st.cache_resource
def custom_world(demand, downtime, peak, ports, dur):
    stn = load_stations().copy()
    if ports:
        stn["sim_ports"] = ports
    snaps, sess, params = simulate_network(stn, "A_normal", overrides=dict(demand=demand, downtime=downtime,
                                                                            peak_boost=peak, duration_scale=dur, seed=777))
    w = build_world(snaps, sess, params)
    return w, station_history(w, sess), stn


def jload(name):
    p = REPORTS / name
    return json.loads(p.read_text()) if p.exists() else None


def card(title, value, sub="", best=False):
    st.markdown(f'<div class="ct-card {"ct-best" if best else ""}"><h4>{title}</h4><div class="v">{value}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def color(p):
    return [46, 229, 157] if p >= 0.85 else [255, 176, 32] if p >= 0.6 else [255, 92, 108]


def station_map(scored, origin, best_id, nearest_id):
    df = scored.copy()
    df["color"] = df.p_up.apply(color)
    df["radius"] = np.where(df.station_id == best_id, 260, 150)
    df["tip"] = df.apply(lambda r: f"<b>{r['name']}</b><br/>{r.km:.1f} km · {r.travel_min:.0f} min drive<br/>"
                         f"P(working) {r.p_up:.0%} · predicted wait {r.wait_pred:.0f} min<br/>"
                         f"Expected to start charging: {r.expected_min:.0f} min<br/>Operator feed: {r.reported}", axis=1)
    ring = df[df.station_id.isin([best_id])]
    layers = [
        pdk.Layer("ScatterplotLayer", df, get_position="[lon, lat]", get_fill_color="color", get_radius="radius",
                  pickable=True, opacity=0.85, stroked=True, get_line_color=[11, 18, 32], line_width_min_pixels=1),
        pdk.Layer("ScatterplotLayer", ring, get_position="[lon, lat]", get_radius=520, filled=False, stroked=True,
                  get_line_color=[46, 229, 157], line_width_min_pixels=3),
        pdk.Layer("ScatterplotLayer", pd.DataFrame([{"lat": origin[0], "lon": origin[1], "tip": "<b>You are here</b>"}]),
                  get_position="[lon, lat]", get_fill_color=[110, 168, 254], get_radius=200, pickable=True),
    ]
    view = pdk.ViewState(latitude=origin[0], longitude=origin[1], zoom=11.2, pitch=0)
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_style=pdk.map_styles.CARTO_DARK,
                             tooltip={"html": "{tip}", "style": {"backgroundColor": CARD, "color": "#E8EEF7"}}),
                    height=470)


# ---------------- sidebar
st.sidebar.markdown("### ⚡ ChargeTrust")
scenario = st.sidebar.selectbox("Simulation scenario", list(SCENARIOS), index=1,
                                format_func=lambda s: s.split("_", 1)[0] + " · " + s.split("_", 1)[1].replace("_", " "))
place = st.sidebar.selectbox("Starting point", list(PLACES) + ["Custom"], index=list(PLACES).index("Pimpri"))
if place == "Custom":
    lat = st.sidebar.number_input("Latitude", 18.40, 18.75, 18.53, format="%.4f")
    lon = st.sidebar.number_input("Longitude", 73.70, 74.05, 73.85, format="%.4f")
else:
    lat, lon = PLACES[place]
day = st.sidebar.select_slider("Day (held-out test week)", options=[26, 27, 28, 29], value=27)
hour = st.sidebar.slider("Time of day", 0.0, 23.5, 15.5, 0.5, format="%.1f h")
need = st.sidebar.slider("Charge needed (kWh)", 5, 60, 25)
pref = st.sidebar.radio("Travel preference", ["Balanced", "Avoid risk (urgent)", "Shortest trip"], index=0)
urgency = {"Balanced": 1.0, "Avoid risk (urgent)": 1.6, "Shortest trip": 0.6}[pref]
t0 = day * 1440 + hour * 60
st.sidebar.caption("Default view is the seeded demo case (B · Pimpri · day 27 · 15:30), chosen to illustrate a "
                   "re-route; averages over 1,000 requests are in Model intelligence. "
                   "Station locations: OpenStreetMap (real). Station behaviour: simulated. "
                   "Start points are approximate locality centres.")

am, wm = models()
stations = load_stations()
world, sess, params, hist = scenario_world(scenario)
rec = Recommender(world, hist, stations, am, wm, urgency=urgency)
scored = rec.score(lat, lon, t0)
cats = rec.categories(scored)
best = scored.iloc[0]
nearest = scored.loc[scored.travel_min.idxmin()]

# ---------------- header
st.markdown('<div class="ct-hero"><h1>ChargeTrust</h1><span>Intelligent EV Charging Recommendations</span></div>',
            unsafe_allow_html=True)
st.markdown('<span class="ct-badge real">Real · 42 OpenStreetMap charger locations</span>'
            '<span class="ct-badge sim">Simulated · queues, outages, operator status</span>'
            f'<span class="ct-badge">Scenario {scenario}</span>', unsafe_allow_html=True)
st.write("")

tab_rec, tab_cmp, tab_sim, tab_model, tab_about = st.tabs(
    ["Recommend", "Compare stations", "Simulation lab", "Model intelligence", "Data & method"])

with tab_rec:
    c = st.columns(5)
    with c[0]: card("Mapped stations", f"{len(stations)}", "real OSM locations")
    with c[1]: card("Predicted working", f"{int((scored.p_up >= 0.5).sum())}", "P(working) ≥ 50% · simulated")
    with c[2]: card("Congested", f"{int((scored.wait_pred > 10).sum())}", "predicted wait > 10 min")
    with c[3]: card("Avg predicted wait", f"{scored.wait_pred.mean():.1f} min", "when working")
    with c[4]: card("Feed says offline", f"{int((scored.reported == 'offline').sum())}", "operator status now")
    st.write("")
    left, right = st.columns([1.45, 1])
    with left:
        station_map(scored, (lat, lon), best.station_id, nearest.station_id)
        st.caption("Green ≥ 85% likely working · amber 60–85% · red < 60%. Ringed: ChargeTrust pick. Blue: you.")
    with right:
        card("ChargeTrust recommends", best["name"],
             f"{best.travel_min:.0f} min drive · {best.p_up:.0%} likely working · wait ≈ {best.wait_pred:.0f} min<br/>"
             f"<b style='color:{GREEN}'>Expected to start charging in ≈ {best.expected_min:.0f} min</b> · "
             f"confidence {best.confidence}", best=True)
        st.write("")
        st.markdown(f'<div class="ct-explain">{rec.explain(scored)}</div>', unsafe_allow_html=True)
        st.write("")
        a, b = st.columns(2)
        alt = scored.set_index("station_id")
        with a:
            f = alt.loc[cats["fastest_alternative"]] if cats["fastest_alternative"] else None
            card("Fastest alternative", f["name"] if f is not None else "—",
                 f"{f.travel_min + f.wait_pred:.0f} min if it works · {f.p_up:.0%} likely" if f is not None else "")
        with b:
            r_ = alt.loc[cats["most_reliable_alternative"]] if cats["most_reliable_alternative"] else None
            card("Most reliable alternative", r_["name"] if r_ is not None else "—",
                 f"{r_.p_up:.0%} likely working · {r_.expected_min:.0f} min expected" if r_ is not None else "")
        st.write("")
        st.caption(f"Charging {need} kWh takes roughly {need / 30 * 60:.0f} min on a 30 kW DC charger "
                   f"(assumption); ChargeTrust optimises the time until charging starts.")

    st.markdown("#### Replay: what actually happened in the simulation")
    q = pd.Series({"lat": lat, "lon": lon, "t0": t0})
    out = run_request(world, rec, q, ["nearest", "nearest_available", "chargetrust"], first_scores=scored)
    cc = st.columns(3)
    for col, key in zip(cc, ["nearest", "nearest_available", "chargetrust"]):
        o = out[key]
        nm = scored.set_index("station_id").loc[o["first_choice"], "name"]
        status = "dead on arrival, had to re-route" if o["failed_any"] else "working on arrival"
        with col:
            card(STRATEGY_LABELS[key], f"{o['minutes']:.0f} min to charge", f"First stop: {nm} — {status} "
                 f"({o['attempts']} stop{'s' if o['attempts'] > 1 else ''})", best=key == "chargetrust")
    st.caption("Ground truth from the simulator for this exact time and place. Predictions above were made "
               "without seeing it.")

    st.markdown("#### Ranked stations")
    show = scored.head(12)[["name", "km", "travel_min", "p_up", "wait_pred", "expected_min", "confidence", "reported"]]
    st.dataframe(show.rename(columns={"name": "Station", "km": "km", "travel_min": "Drive (min)", "p_up": "P(working)",
                                      "wait_pred": "Pred. wait (min)", "expected_min": "Expected to charge (min)",
                                      "confidence": "Confidence", "reported": "Operator feed"}),
                 hide_index=True, width="stretch",
                 column_config={"P(working)": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
                                "km": st.column_config.NumberColumn(format="%.1f"),
                                "Drive (min)": st.column_config.NumberColumn(format="%.0f"),
                                "Pred. wait (min)": st.column_config.NumberColumn(format="%.0f"),
                                "Expected to charge (min)": st.column_config.NumberColumn(format="%.0f")})

with tab_cmp:
    opts = list(scored.station_id)
    pick = st.multiselect("Stations to compare", opts, default=opts[:3] if nearest.station_id in opts[:3]
                          else opts[:2] + [nearest.station_id],
                          format_func=lambda s: scored.set_index("station_id").loc[s, "name"])
    sub = scored.set_index("station_id").loc[pick].reset_index() if pick else scored.head(3)
    risk = (1 - sub.p_up) * sub.fallback_min * urgency
    fig = go.Figure()
    for name, vals, col in [("Drive", sub.travel_min, "#6EA8FE"), ("Expected wait", sub.p_up * sub.wait_pred, AMBER),
                            ("Outage risk", risk, RED)]:
        fig.add_bar(y=sub["name"], x=vals, name=name, orientation="h", marker_color=col)
    fig.update_layout(barmode="stack", height=120 + 70 * len(sub), paper_bgcolor=NAVY, plot_bgcolor=NAVY,
                      font_color="#E8EEF7", xaxis_title="Expected minutes until charging starts",
                      legend=dict(orientation="h", y=1.15), margin=dict(l=10, r=10, t=40, b=40))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(sub[["name", "travel_min", "wait_pred", "p_up", "fallback_min", "expected_min", "confidence"]]
                 .rename(columns={"name": "Station", "travel_min": "Drive", "wait_pred": "Wait if working",
                                  "p_up": "P(working)", "fallback_min": "Fallback if dead", "expected_min": "Expected total",
                                  "confidence": "Reliability"}).round(2), hide_index=True, width="stretch")
    st.caption("Expected total = drive + P(working) × wait + (1 − P(working)) × fallback × risk weight.")

with tab_sim:
    st.markdown("Change the simulated world and see how the recommendation for the same start point and time responds. "
                "Models stay as trained; only the world changes.")
    s1, s2, s3, s4, s5 = st.columns(5)
    demand = s1.slider("Arrival rate ×", 0.5, 2.5, 1.0, 0.1)
    downtime = s2.slider("Average downtime", 0.05, 0.7, 0.35, 0.05)
    peak = s3.slider("Peak-hour demand ×", 1.0, 2.5, 1.0, 0.1)
    ports = s4.select_slider("Ports per station", options=[0, 1, 2, 4, 6], value=0,
                             format_func=lambda v: "as mapped" if v == 0 else str(v))
    dur = s5.slider("Charging duration ×", 0.5, 2.0, 1.0, 0.1)
    if st.button("Run simulation", type="primary"):
        st.session_state["sim"] = (demand, downtime, peak, ports, dur)
    if "sim" in st.session_state:
        with st.spinner("Simulating 30 days at 42 stations…"):
            w2, h2, stn2 = custom_world(*st.session_state["sim"])
        rec2 = Recommender(w2, h2, stn2, am, wm, urgency=urgency)
        sc2 = rec2.score(lat, lon, t0)
        out2 = run_request(w2, rec2, pd.Series({"lat": lat, "lon": lon, "t0": t0}),
                           ["nearest", "nearest_available", "chargetrust"], first_scores=sc2)
        k = st.columns(4)
        with k[0]: card("Stations down now", f"{int((~w2.up[:, w2.idx(t0)]).sum())} / {len(stn2)}", "simulated truth")
        with k[1]: card("Recommended", sc2.iloc[0]["name"], f"expected {sc2.iloc[0].expected_min:.0f} min", best=True)
        with k[2]: card("Nearest-station result", f"{out2['nearest']['minutes']:.0f} min",
                        "re-routed" if out2["nearest"]["failed_any"] else "worked")
        with k[3]: card("ChargeTrust result", f"{out2['chargetrust']['minutes']:.0f} min",
                        "re-routed" if out2["chargetrust"]["failed_any"] else "worked", best=True)
        st.markdown(f'<div class="ct-explain">{rec2.explain(sc2)}</div>', unsafe_allow_html=True)

with tab_model:
    ev, mm, meta = jload("evaluation_summary.json"), jload("model_metrics.json"), json.loads((MODELS / "model_metadata.json").read_text())
    if ev:
        st.markdown(f"#### Benchmark: {ev['requests_per_scenario']} identical held-out requests per scenario")
        rows = [{"Scenario": sc, "Strategy": STRATEGY_LABELS[s], "Mean minutes": v["mean_minutes"],
                 "Failed arrivals": v["failed_arrival_rate"], "Regret": v["mean_regret"]}
                for sc, d in ev["summary"].items() for s, v in d.items()]
        bdf = pd.DataFrame(rows)
        fig = go.Figure()
        palette = {"Nearest station": "#56657F", "Nearest reported available": "#7C8BA6", "Queue-length rule": "#A3B1CC",
                   "Erlang-C queue model": "#6EA8FE", "ChargeTrust": GREEN}
        for strat, col in palette.items():
            g = bdf[bdf.Strategy == strat]
            fig.add_bar(x=g.Scenario, y=g["Mean minutes"], name=strat, marker_color=col)
        fig.update_layout(barmode="group", height=380, paper_bgcolor=NAVY, plot_bgcolor=NAVY, font_color="#E8EEF7",
                          yaxis_title="Mean minutes until charging starts", legend=dict(orientation="h", y=1.18),
                          margin=dict(l=10, r=10, t=50, b=30))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(bdf.pivot(index="Strategy", columns="Scenario", values="Failed arrivals")
                     .map(lambda v: f"{v:.1%}"), width="stretch")
        st.caption("Failed arrivals: share of requests that reached at least one dead charger.")
    else:
        st.info("Run `python -m src.evaluation` to produce benchmark results.")
    if mm:
        a, b = st.columns(2)
        with a:
            st.markdown("#### Will the charger work? (test set)")
            st.dataframe(pd.DataFrame(mm["availability_test"]).T[["roc_auc", "brier", "f1", "precision", "recall"]],
                         width="stretch")
            cal = pd.DataFrame(mm["calibration_test"])
            f2 = go.Figure()
            f2.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="#56657F"), name="perfect")
            f2.add_scatter(x=cal.mean_pred, y=cal.observed, mode="lines+markers", line=dict(color=GREEN), name="ChargeTrust")
            f2.update_layout(height=300, paper_bgcolor=NAVY, plot_bgcolor=NAVY, font_color="#E8EEF7",
                             xaxis_title="Predicted P(working)", yaxis_title="Observed share working",
                             margin=dict(l=10, r=10, t=10, b=40))
            st.plotly_chart(f2, width="stretch")
        with b:
            st.markdown("#### How long is the wait? (test set, station working)")
            st.dataframe(pd.DataFrame(mm["wait_test_station_up"]).T[["mae", "rmse", "median_ae"]], width="stretch")
            st.markdown(f"Model in use: **{meta['wait_model_chosen']}**, chosen on validation RMSE. If a baseline had won, "
                        f"the app would use it instead. Erlang-C is applied only below 90% utilisation "
                        f"({mm['erlang_c_applicable_share_test']:.0%} of test cases).")
            st.markdown(f"Training examples: {meta['examples']['train']:,} · validation {meta['examples']['val']:,} · "
                        f"test {meta['examples']['test']:,}. Data: {meta['data_origin']}.")

with tab_about:
    st.markdown("""
#### What is real and what is simulated
- **Real:** 42 charging-station locations in Pune and Pimpri-Chinchwad from OpenStreetMap (© OpenStreetMap contributors, ODbL),
  fetched 25 Dec 2026. Operator tags where mapped.
- **Simulated:** arrivals, charging sessions, queues, outages, repairs and what the operator feed reports. No real-time data
  is claimed. Port counts are assumed (2) where OSM has no capacity tag.

#### How a recommendation is made
1. For each station, estimate the drive time (straight-line distance × 1.35, 24 km/h off-peak, 15 km/h at peak).
2. Predict P(working on arrival) from the operator feed, time since the last session started and station history
   (calibrated gradient boosting).
3. Predict the wait if it is working (gradient boosting, used only because it beat the baselines on validation).
4. Expected minutes = drive + P × wait + (1 − P) × fallback, where fallback is the best next station if this one is dead.

#### Limitations
- Behaviour is simulated, so absolute minutes depend on the assumptions (documented in `docs/TECHNICAL_DOCUMENTATION.md`).
- OSM maps only part of Pune's charging network.
- Drive times are estimates, not routed.
- The next step is real feeds via OCPI and driver check-ins.
""")
