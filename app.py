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

from src.config import MODELS, PUNE_PLACES, REPORTS, SCENARIOS
from src.evaluation import run_request
from src.cascade import knock_out
from src.data_confidence import documentation
from src.feature_engineering import build_world, station_history
from src.pipeline import load_scenario, load_stations
from src.recommendation_engine import STRATEGY_LABELS, Recommender
from src.simulator import simulate_network
from src.config import DATA
from src.national.normalise import COMPAT_UNKNOWN, CONNECTOR_CHOICES, compatible, filter_stations
from src.national.local_world import build_local
from src.national import corridor as cor
from src.national.gaps import city_gaps, nearest_neighbour_km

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

PLACES = PUNE_PLACES  # approximate locality centres, for picking a start point


@st.cache_resource
def models():
    return joblib.load(MODELS / "availability_model.pkl"), joblib.load(MODELS / "wait_time_model.pkl")


@st.cache_resource
def scenario_world(name):
    return load_scenario(name)


@st.cache_resource
def pune_road():
    from src.config import PUNE_ROAD_CACHE
    from src.road import RoadKm, osrm_table
    try:
        return RoadKm(load_stations(), PUNE_ROAD_CACHE, fetch=osrm_table)   # custom points fetched live, cached
    except Exception:
        return None


@st.cache_data
def national():
    f = DATA / "processed" / "india_stations.csv"
    return pd.read_csv(f) if f.exists() else None


@st.cache_resource
def local_world(key, _stations, lat, lon, scenario):
    return build_local(_stations, lat, lon, scenario=scenario, n=40, radius_km=40)


@st.cache_resource
def custom_world(key, _stations, demand, downtime, peak, ports, dur):
    stn = _stations.copy()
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
nat = national()
st.sidebar.markdown("### ⚡ ChargeTrust")
region = st.sidebar.radio("Region", ["Pune demo", "Anywhere in India"], index=0,
                          help="Pune demo uses the 42 stations the models were trained on. "
                               "India mode simulates behaviour for the 40 nearest real stations.")
scenario = st.sidebar.selectbox("Simulation scenario", list(SCENARIOS), index=1,
                                format_func=lambda s: s.split("_", 1)[0] + " · " + s.split("_", 1)[1].replace("_", " "))
want_conn, incl_unknown = [], True
if region == "Anywhere in India" and nat is not None:
    states = sorted(nat.state.dropna().unique())
    state = st.sidebar.selectbox("State / UT", states, index=states.index("Maharashtra") if "Maharashtra" in states else 0)
    cities = nat[nat.state == state].city.value_counts()
    city = st.sidebar.selectbox("City", ["(custom point)"] + list(cities.index),
                                format_func=lambda c: c if c == "(custom point)" else f"{c} ({cities[c]})")
    if city == "(custom point)":
        lat = st.sidebar.number_input("Latitude", 6.0, 37.6, float(nat[nat.state == state].lat.median()), format="%.4f")
        lon = st.sidebar.number_input("Longitude", 68.0, 97.5, float(nat[nat.state == state].lon.median()), format="%.4f")
    else:
        sub = nat[(nat.state == state) & (nat.city == city)]
        lat, lon = float(sub.lat.median()), float(sub.lon.median())
    want_conn = st.sidebar.multiselect("Your vehicle's connector", CONNECTOR_CHOICES, default=[])
    incl_unknown = st.sidebar.checkbox("Include stations with unknown connectors", value=True)
else:
    if region == "Anywhere in India":
        st.sidebar.warning("National dataset not built yet; showing the Pune demo.")
        region = "Pune demo"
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
if region == "Pune demo":
    stations = load_stations()
    world, sess, params, hist = scenario_world(scenario)
    region_key = f"pune|{scenario}"
else:
    pool = filter_stations(nat, connectors=want_conn or None, include_unknown=incl_unknown) if want_conn else nat
    region_key = f"in|{lat:.4f}|{lon:.4f}|{scenario}|{','.join(want_conn)}|{incl_unknown}"
    loc = local_world(region_key, pool, lat, lon, scenario)
    if loc is None:
        st.error("Fewer than two mapped stations within 40 km of this point match the filters. "
                 "Try another city or include unknown connectors.")
        st.stop()
    stations, world, hist = loc.stations, loc.world, loc.hist
rec = Recommender(world, hist, stations, am, wm, urgency=urgency, road=pune_road() if region == "Pune demo" else None)
_wbp = MODELS / "wait_bound_model.pkl"
rec.wb = joblib.load(_wbp) if _wbp.exists() else None
scored = rec.score(lat, lon, t0)
if region != "Pune demo":
    comp = compatible(stations.set_index("station_id").loc[scored.station_id].reset_index(), want_conn) if want_conn else None
    scored["compatibility"] = comp.to_numpy() if comp is not None else "No connector filter"
_srow = stations.set_index("station_id")
scored["map_data"] = [documentation(_srow.loc[i])["label"] for i in scored.station_id]
cats = rec.categories(scored)
best = scored.iloc[0]
nearest = scored.loc[scored.travel_min.idxmin()]

# ---------------- header
st.markdown('<div class="ct-hero"><h1>ChargeTrust</h1><span>Intelligent EV Charging Recommendations</span></div>',
            unsafe_allow_html=True)
st.markdown(f'<span class="ct-badge real">Real · {len(stations)} OpenStreetMap charger locations in view'
            f'{" · " + format(len(nat), ",") + " nationwide" if nat is not None else ""}</span>'
            '<span class="ct-badge sim">Simulated · queues, outages, operator status</span>'
            f'<span class="ct-badge">Scenario {scenario}</span>', unsafe_allow_html=True)
st.write("")

tab_rec, tab_cor, tab_nat, tab_exp, tab_cmp, tab_sim, tab_model, tab_about = st.tabs(
    ["Smart recommendations", "Highway corridors", "National overview", "Explore stations", "Compare stations",
     "Simulation lab", "Model intelligence", "Data quality"])

def national_map(df, view=None, height=520):
    df = df.copy()
    big = len(df) > 2500
    if big:  # aggregate instead of drawing thousands of markers
        layer = pdk.Layer("HexagonLayer", df, get_position="[lon, lat]", radius=6000, elevation_scale=0,
                          extruded=False, pickable=True, coverage=0.9,
                          color_range=[[19, 47, 61], [22, 86, 89], [29, 128, 110], [37, 171, 130], [46, 229, 157], [170, 255, 214]])
        tip = {"html": "<b>{elevationValue}</b> stations in this cell"}
    else:
        df["tip"] = df.apply(lambda r: f"<b>{r['name'] if isinstance(r['name'], str) else (r['operator'] if isinstance(r['operator'], str) else 'Unnamed')}</b>"
                             f"<br/>{r['city'] if isinstance(r['city'], str) else ''}, {r['state']}"
                             f"<br/>Connectors: {r['connectors'] if isinstance(r['connectors'], str) and r['connectors'] else 'unknown'}"
                             f"<br/>Max power: {str(r['max_power_kw']) + ' kW' if pd.notna(r['max_power_kw']) else 'unknown'}"
                             f"<br/>Operational status: unknown", axis=1)
        layer = pdk.Layer("ScatterplotLayer", df, get_position="[lon, lat]", get_fill_color=[46, 229, 157, 200],
                          get_radius=120, radius_min_pixels=2, radius_max_pixels=8, pickable=True)
        tip = {"html": "{tip}", "style": {"backgroundColor": CARD, "color": "#E8EEF7"}}
    view = view or pdk.ViewState(latitude=22.5, longitude=79.0, zoom=3.8)
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, map_style=pdk.map_styles.CARTO_DARK, tooltip=tip),
                    height=height)
    if big:
        st.caption(f"{len(df):,} stations aggregated into 6 km hexagons for speed. Filter to a state or city to see markers.")


with tab_nat:
    if nat is None:
        st.info("National dataset not built yet. Run `python -m src.national.ingest_osm` then "
                "`python -m src.national.normalise`. The Pune demo works without it.")
    else:
        q = json.loads((DATA / "metadata" / "data_quality_report.json").read_text(encoding="utf-8"))
        st.markdown('<span class="ct-badge real">Category A · real infrastructure (OpenStreetMap)</span>'
                    '<span class="ct-badge">Category B · real operational data: none available</span>',
                    unsafe_allow_html=True)
        st.write("")
        k = st.columns(6)
        with k[0]: card("Unique mapped stations", f"{q['unique_stations']:,}", "after duplicate removal")
        with k[1]: card("States / UTs", f"{q['states_represented']}", "with at least one station")
        with k[2]: card("Cities / towns", f"{q['cities_represented']:,}", "tagged or nearest place")
        with k[3]: card("Known operator", f"{q['share_with_operator']:.0%}", f"{q['unique_stations'] - q['missing']['operator']:,} stations")
        with k[4]: card("Known connectors", f"{q['share_with_connector_info']:.0%}", f"{q['unique_stations'] - q['missing']['connector_info']:,} stations")
        with k[5]: card("Status known", "0%", f"operational status for all {q['unique_stations']:,} · no public feed")
        st.write("")
        a, b = st.columns([1.5, 1])
        with a:
            national_map(nat)
        with b:
            ss = pd.read_csv(DATA / "processed" / "state_summary.csv")
            fig = go.Figure(go.Bar(y=ss.state.head(15)[::-1], x=ss.stations.head(15)[::-1], orientation="h", marker_color=GREEN))
            fig.update_layout(height=520, paper_bgcolor=NAVY, plot_bgcolor=NAVY, font_color="#E8EEF7",
                              title="Mapped stations by state (top 15)", margin=dict(l=10, r=10, t=40, b=30))
            st.plotly_chart(fig, width="stretch")
        st.caption("Coverage reflects what volunteers have mapped in OpenStreetMap, not the true number of chargers. "
                   "A listed station is not necessarily operational.")
        st.markdown("#### Backup coverage: where a failed charger leaves drivers stranded")
        g = city_gaps(nat, backup_km=5, min_stations=5)
        nn = nearest_neighbour_km(nat)
        k2 = st.columns(3)
        with k2[0]: card("Isolated stations", f"{np.mean(nn > 5):.0%}", "no other mapped station within 5 km")
        with k2[1]: card("Median distance to next station", f"{np.nanmedian(nn):.1f} km", "nationwide")
        with k2[2]: card("Cities analysed", f"{len(g)}", "with at least 5 mapped stations")
        st.dataframe(g.head(15).rename(columns={"stations": "Stations", "median_nn_km": "Median km to next station",
                                                "isolated": "Isolated", "isolated_share": "Isolated share"}),
                     hide_index=True, width="stretch")
        st.caption("Cities with the highest share of stations that have no mapped backup within 5 km. "
                   "Sparse mapping is not proof that chargers are absent.")

with tab_exp:
    if nat is None:
        st.info("National dataset not built yet.")
    else:
        f1, f2, f3, f4, f5 = st.columns(5)
        e_state = f1.selectbox("State", ["All"] + sorted(nat.state.dropna().unique()), key="e_state")
        base = nat if e_state == "All" else nat[nat.state == e_state]
        e_city = f2.selectbox("City", ["All"] + list(base.city.value_counts().index), key="e_city")
        ops = base.operator.dropna().str.strip().value_counts()
        e_op = f3.selectbox("Operator", ["All"] + list(ops.index[:60]), key="e_op")
        e_conn = f4.multiselect("Connector", CONNECTOR_CHOICES, key="e_conn")
        e_pow = f5.select_slider("Min power (kW)", options=[0, 3, 7, 15, 22, 30, 50, 60, 120], value=0, key="e_pow")
        e_unk = st.checkbox("Include stations whose connectors or power are unknown", value=True, key="e_unk")
        res = filter_stations(nat, state=None if e_state == "All" else e_state, city=None if e_city == "All" else e_city,
                              operator=None if e_op == "All" else e_op, connectors=e_conn or None,
                              min_power_kw=e_pow or None, include_unknown=e_unk)
        if e_conn:
            res = res.assign(compatibility=compatible(res, e_conn))
        st.markdown(f"**{len(res):,} stations** match · real OpenStreetMap infrastructure · operational status unknown")
        if len(res):
            v = None if e_state == "All" else pdk.ViewState(latitude=float(res.lat.median()), longitude=float(res.lon.median()),
                                                             zoom=10.5 if e_city != "All" else 6.2)
            national_map(res, v, height=440)
            per = 200
            pages = max(1, int(np.ceil(len(res) / per)))
            pg = st.number_input(f"Page (of {pages}, {per} per page)", 1, pages, 1) if pages > 1 else 1
            cols = ["station_id", "name", "operator", "city", "state", "connectors", "max_power_kw", "num_connectors",
                    "verification_status", "operational_status"] + (["compatibility"] if e_conn else [])
            show = res[cols].iloc[(pg - 1) * per: pg * per].copy()
            show["connectors"] = show["connectors"].fillna("").replace("", COMPAT_UNKNOWN)
            st.dataframe(show, hide_index=True, width="stretch")

with tab_cor:
    if nat is None:
        st.info("National dataset not built yet.")
    else:
        st.markdown('<span class="ct-badge real">Category A · real mapped stations and real road geometry</span>',
                    unsafe_allow_html=True)
        cc1, cc2 = st.columns([2, 1])
        cname = cc1.selectbox("Corridor", list(cor.CORRIDORS), key="cor_name")
        buf = cc2.select_slider("Search distance from the road", options=[2, 5, 10], value=5, format_func=lambda k: f"{k} km",
                                key="cor_buf")
        try:
            route = cor.fetch_route(cname)
        except Exception as exc:  # network unavailable and not cached
            st.error(f"Route geometry unavailable: {exc}")
            route = None
        if route:
            a_ = cor.analyse(nat, route, buffer_km=buf)
            k = st.columns(5)
            with k[0]: card("Road distance", f"{a_['route_km']:.0f} km", f"≈ {route['duration_min'] / 60:.1f} h drive (OSRM)")
            with k[1]: card("Mapped stations on route", f"{a_['stations_within_buffer']}", f"within {buf} km of the road")
            with k[2]: card("Longest mapped gap", f"{a_['longest_gap_km']:.0f} km", "between stations along the road")
            with k[3]: card("Gaps over 50 km", f"{a_['gaps_over_50km']}", "stretches to plan around")
            with k[4]: card("Low-coverage road", f"{a_['risky_km']:.0f} km", f"no mapped station within {buf} km, ≥ 20 km long")
            pts, cs = a_["points"], a_["stations"]
            path = pd.DataFrame({"path": [pts[["lon", "lat"]].to_numpy().tolist()]})
            layers = [pdk.Layer("PathLayer", path, get_path="path", get_color=[120, 160, 255], width_min_pixels=3)]
            if len(cs):
                cs = cs.assign(tip=[f"<b>{(n if isinstance(n, str) else (o if isinstance(o, str) else 'Unnamed'))}</b>"
                                    f"<br/>km {ak:.0f} along route · {ok:.1f} km off road<br/>Operational status: unknown"
                                    for n, o, ak, ok in zip(cs["name"], cs["operator"], cs.along_km, cs.offset_km)])
                layers.append(pdk.Layer("ScatterplotLayer", cs, get_position="[lon, lat]", get_fill_color=[46, 229, 157, 220],
                                        get_radius=400, radius_min_pixels=4, pickable=True))
            for r_ in a_["risky_stretches"]:
                seg = pts[(pts.km >= r_["start_km"]) & (pts.km <= r_["end_km"])]
                layers.append(pdk.Layer("PathLayer", pd.DataFrame({"path": [seg[["lon", "lat"]].to_numpy().tolist()]}),
                                        get_path="path", get_color=[255, 90, 90], width_min_pixels=6))
            view = pdk.ViewState(latitude=float(pts.lat.mean()), longitude=float(pts.lon.mean()),
                                 zoom=8.3 if a_["route_km"] < 250 else 6.0)
            st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_style=pdk.map_styles.CARTO_DARK,
                                     tooltip={"html": "{tip}", "style": {"backgroundColor": CARD, "color": "#E8EEF7"}}),
                            height=460)
            st.caption("Blue: road route. Red: stretches of 20 km or more with no mapped station within the search distance. "
                       "Green: mapped stations.")
            bk = cor.backups_along(nat, pts, buf)
            fig = go.Figure(go.Scatter(x=pts.km, y=bk, mode="lines", line=dict(color=GREEN), fill="tozeroy"))
            fig.update_layout(height=240, paper_bgcolor=NAVY, plot_bgcolor=NAVY, font_color="#E8EEF7",
                              title=f"Mapped stations within {buf} km of each point on the road (backup options)",
                              xaxis_title="km from origin", yaxis_title="stations", margin=dict(l=10, r=10, t=40, b=30))
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Route: {route['source']}. A gap means no station is mapped in OpenStreetMap there, not proof "
                       "that none exists. Whether the mapped stations work is unknown (no public real-time feed).")

with tab_rec:
    c = st.columns(5)
    with c[0]: card("Stations in view", f"{len(stations)}", "real OSM locations" if region == "Pune demo"
                    else "nearest 40 within 40 km · real OSM")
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
        if "wait_p90" in best:
            st.caption(f"Wait if working: ≈ {best.wait_pred:.0f} min predicted; at most {best.wait_p90:.0f} min in at least "
                       "90% of cases (held-out coverage 94.7%, simulated).")
        doc = documentation(_srow.loc[best.station_id])
        st.markdown(f'<span class="ct-badge sim">P(working) {best.p_up:.0%} · simulated</span>'
                    f'<span class="ct-badge real">Map data: {doc["label"]} · real</span>', unsafe_allow_html=True)
        st.caption(f"Map data known: {', '.join(doc['known']) or 'nothing'}; missing: {', '.join(doc['missing']) or 'nothing'}. "
                   f"{doc['note']}")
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

    st.markdown("#### Failure cascade: what if the recommended station also fails?")
    kc = st.columns([1, 1, 2])
    ko_hours = kc[0].select_slider("Outage length (assumption)", options=[1, 2, 4, 8], value=4, format_func=lambda h: f"{h} h")
    ko_go = kc[1].toggle("Knock out the pick", value=False,
                         help="Forces ChargeTrust's first choice down from now. The operator feed is not told.")
    if ko_go:
        ko_sid = out["chargetrust"]["path"][0]["station_id"]
        w_ko = knock_out(world, ko_sid, t0, hours=ko_hours)
        rec_ko = Recommender(w_ko, hist, stations, am, wm, urgency=urgency, road=rec.road)
        out_ko = run_request(w_ko, rec_ko, q, ["nearest_available", "chargetrust"], first_scores=scored)
        names = scored.set_index("station_id")["name"]
        def path_text(o):
            steps = []
            for k, stp in enumerate(o["path"], 1):
                state = f"working, waited {stp['wait_min']:.0f} min" if stp["working"] else "dead, re-route"
                steps.append(f"{k}. {names.get(stp['station_id'], stp['station_id'])} at +{stp['arrive_min']:.0f} min: {state}")
            return "<br/>".join(steps) or "no reachable station"
        pc = st.columns(2)
        for col, key in zip(pc, ["nearest_available", "chargetrust"]):
            with col:
                card(STRATEGY_LABELS[key] + " (with knock-out)", f"{out_ko[key]['minutes']:.0f} min to charge",
                     path_text(out_ko[key]), best=key == "chargetrust")
        st.caption(f"Counterfactual: {names.get(ko_sid, ko_sid)} forced offline for {ko_hours} h from the request time "
                   "while its feed still shows the old status. Drivers displaced from it are not added to other queues. "
                   "Simulated (Category C).")

    st.markdown("#### Ranked stations")
    show = scored.head(12)[["name", "km", "travel_min", "p_up", "wait_pred", "expected_min", "confidence", "reported",
                            "map_data"] + (["compatibility"] if "compatibility" in scored else [])]
    st.dataframe(show.rename(columns={"name": "Station", "km": "km", "travel_min": "Drive (min)", "p_up": "P(working)",
                                      "wait_pred": "Pred. wait (min)", "expected_min": "Expected to charge (min)",
                                      "confidence": "Confidence", "reported": "Operator feed (simulated)",
                                      "compatibility": "Connector compatibility",
                                      "map_data": "Map data (real)"}),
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
        with st.spinner(f"Simulating 30 days at {len(stations)} stations…"):
            w2, h2, stn2 = custom_world(region_key, stations, *st.session_state["sim"])
        rec2 = Recommender(w2, h2, stn2, am, wm, urgency=urgency, road=rec.road)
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
    oa = REPORTS / "operator_alerts.json"
    if oa.exists():
        st.markdown("#### For operators: catching outages the status feed hides")
        r = json.loads(oa.read_text(encoding="utf-8"))
        st.dataframe(pd.DataFrame([{"Scenario": k, "Hidden outages": v["chargetrust"]["hidden_outages"],
                                    "ChargeTrust precision": v["chargetrust"]["precision"],
                                    "ChargeTrust recall": v["chargetrust"]["recall"], "ChargeTrust F1": v["chargetrust"]["f1"],
                                    f"Idle-rule F1": v["idle_rule"]["f1"], "Idle-rule recall": v["idle_rule"]["recall"]}
                                   for k, v in r.items()]), hide_index=True, width="stretch")
        st.caption("Alert when P(working) drops below a validation-chosen threshold while the feed does not say offline. "
                   "Higher precision and F1 than the 'no session for N minutes' rule; the idle rule has higher recall "
                   "but many more false alarms. Simulated, held-out test window.")

with tab_about:
    st.markdown("""
#### Three data categories
| Category | Meaning | In ChargeTrust |
| --- | --- | --- |
| **A · Real infrastructure** | Locations, names, operators, connectors, power as mapped | OpenStreetMap, Pune demo and national dataset |
| **B · Real operational data** | Live connector status, real queues, real sessions | **None.** No public real-time feed was available. |
| **C · Simulated operations** | Arrivals, queues, outages, operator-feed status, waits | Every P(working), wait and replay number in the app |
""")
    if nat is not None:
        q = json.loads((DATA / "metadata" / "data_quality_report.json").read_text(encoding="utf-8"))
        st.markdown("#### National data quality (OpenStreetMap)")
        k = st.columns(5)
        with k[0]: card("Source records", f"{q['total_source_records']:,}", "charging stations returned")
        with k[1]: card("Exact repeats", f"{q['exact_duplicate_ids']:,}", "same OSM id in two state queries")
        with k[2]: card("Probable duplicates", f"{q['probable_duplicates_merged']:,}", "merged with an explained rule")
        with k[3]: card("Unique stations", f"{q['unique_stations']:,}", "in india_stations.csv")
        with k[4]: card("Known power", f"{q['share_with_power']:.0%}", "max kW from socket tags")
        m = q["missing"]
        st.dataframe(pd.DataFrame({"Field": list(m), "Missing": list(m.values()),
                                   "Share missing": [f"{v / q['unique_stations']:.0%}" for v in m.values()]}),
                     hide_index=True, width="stretch")
        dpath = DATA / "processed" / "duplicates.csv"
        if dpath.exists():
            st.markdown("**Duplicate decisions (first 50), each with its reason**")
            st.dataframe(pd.read_csv(dpath).head(50), hide_index=True, width="stretch")
        reg = DATA / "metadata" / "source_registry.json"
        if reg.exists():
            st.markdown("#### Sources investigated")
            st.dataframe(pd.DataFrame(json.loads(reg.read_text(encoding="utf-8"))["sources"])[["name", "status", "used", "note"]],
                         hide_index=True, width="stretch")
    st.markdown("""
#### How a recommendation is made
1. Drive distance: real road km from OSRM on OpenStreetMap roads (Pune pilot; cached). Elsewhere, straight-line × 1.35, labelled. Speeds are assumptions: 24 km/h off-peak, 15 km/h at peak.
2. P(working on arrival) from the (simulated) operator feed, time since the last session and station history.
3. Predicted wait if working (gradient boosting; used because it beat the baselines on validation).
4. Expected minutes = drive + P × wait + (1 − P) × fallback.

#### Limitations
- Operational behaviour is simulated everywhere; no claim of real-time availability is made.
- The models were trained on simulated Pune data; transfer to other cities is measured only inside the simulator
  (`reports/generalisation.md`).
- OpenStreetMap coverage is incomplete and uneven across states.
- Map data © OpenStreetMap contributors (ODbL). Base map © CARTO.
""")
