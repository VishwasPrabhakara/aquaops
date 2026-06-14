import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from aquaops.models.predict import ModelArtifactError, Predictor
from aquaops.monitoring.drift import calculate_drift

DATA_PATH = Path(os.getenv("AQUAOPS_DATA_PATH", "data/public/austin_water_demand.csv"))
FEATURES_PATH = Path(os.getenv("AQUAOPS_FEATURES_PATH", "data/public/features.parquet"))
MODEL_PATH = Path(os.getenv("AQUAOPS_MODEL_PATH", "models/public/model.joblib"))
METADATA_PATH = Path(os.getenv("AQUAOPS_METADATA_PATH", "models/public/metadata.json"))
FIGURES_PATH = Path(os.getenv("AQUAOPS_FIGURES_PATH", "reports/figures"))

NAVY = "#081525"
BLUE = "#28a8ff"
CYAN = "#5ee7f7"
MINT = "#5ce1b9"
ORANGE = "#ffb45c"

st.set_page_config(
    page_title="AquaOps | Water Demand Intelligence",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    f"""
    <style>
    .stApp {{
        background:
            radial-gradient(circle at 8% 0%, rgba(40,168,255,.17), transparent 27rem),
            radial-gradient(circle at 92% 5%, rgba(92,225,185,.12), transparent 25rem),
            {NAVY};
        color: #eef7ff;
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stToolbar"] {{ right: 1.25rem; }}
    .block-container {{ max-width: 1440px; padding-top: 2rem; padding-bottom: 4rem; }}
    h1, h2, h3, p, label, [data-testid="stMetricLabel"] {{ color: #eef7ff !important; }}
    h1 {{ letter-spacing: -.04em; }}
    .hero {{
        padding: 2.2rem 2.4rem;
        border: 1px solid rgba(137,205,255,.18);
        border-radius: 28px;
        background: linear-gradient(135deg, rgba(20,55,88,.82), rgba(9,27,47,.86));
        box-shadow: 0 24px 70px rgba(0,0,0,.28);
        margin-bottom: 1.4rem;
    }}
    .eyebrow {{
        color: {CYAN}; font-weight: 700; letter-spacing: .16em;
        text-transform: uppercase; font-size: .76rem;
    }}
    .hero-title {{ font-size: 3.1rem; font-weight: 800; line-height: 1.03; margin: .45rem 0; }}
    .hero-copy {{ color: #a8bdd1; max-width: 760px; font-size: 1.05rem; }}
    .badge {{
        display: inline-block; padding: .38rem .72rem; margin: .8rem .35rem 0 0;
        border-radius: 999px; color: #ccecff; background: rgba(40,168,255,.12);
        border: 1px solid rgba(40,168,255,.28); font-size: .82rem;
    }}
    [data-testid="stMetric"] {{
        background: linear-gradient(145deg, rgba(18,48,76,.86), rgba(10,28,48,.92));
        border: 1px solid rgba(137,205,255,.14);
        border-radius: 18px; padding: 1rem 1.1rem;
        box-shadow: 0 12px 35px rgba(0,0,0,.16);
    }}
    [data-testid="stMetricValue"] {{ color: white; font-weight: 750; }}
    [data-testid="stMetricDelta"] {{ color: {MINT}; }}
    .section-copy {{ color: #9fb3c7; margin-top: -.5rem; margin-bottom: 1rem; }}
    .insight-card {{
        padding: 1.15rem 1.25rem; border-radius: 18px;
        background: rgba(16,42,67,.72); border: 1px solid rgba(137,205,255,.14);
        min-height: 126px;
    }}
    .insight-title {{
        color: #93abc1; font-size: .78rem; text-transform: uppercase;
        letter-spacing: .08em;
    }}
    .insight-value {{ color: white; font-size: 1.35rem; font-weight: 760; margin-top: .35rem; }}
    .insight-note {{ color: #8da5ba; font-size: .86rem; margin-top: .35rem; }}
    [data-testid="stTabs"] button {{ color: #a9bed2; font-weight: 650; }}
    [data-testid="stTabs"] button[aria-selected="true"] {{ color: {CYAN}; }}
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ background-color: {CYAN}; }}
    .stPlotlyChart, [data-testid="stImage"] {{
        border-radius: 18px; overflow: hidden;
    }}
    .stButton > button {{
        border: 0; border-radius: 12px; font-weight: 750;
        color: #061423; background: linear-gradient(90deg, {CYAN}, {MINT});
        min-height: 2.8rem;
    }}
    [data-testid="stDataFrame"] {{ border-radius: 16px; overflow: hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return value if isinstance(value, dict) else None


@st.cache_data
def load_demand_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    data = pd.read_csv(path, dtype={"zone_id": str})
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce", utc=True)
    return data.dropna(subset=["timestamp"]).sort_values(["timestamp", "zone_id"])


@st.cache_data
def load_features(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    data = pd.read_parquet(path)
    data["zone_id"] = data["zone_id"].astype(str)
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce", utc=True)
    return data.dropna(subset=["timestamp"]).sort_values(["timestamp", "zone_id"])


@st.cache_resource
def load_predictor(path: Path) -> Predictor | None:
    try:
        return Predictor(path)
    except (ModelArtifactError, OSError, ValueError):
        return None


def plot_layout(figure: go.Figure) -> go.Figure:
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(6,20,35,.45)",
        font_color="#c8d9e8",
        title_font_color="#f4f9ff",
        legend_title_text="",
        hoverlabel_bgcolor="#102a43",
        margin=dict(l=25, r=20, t=65, b=25),
    )
    figure.update_xaxes(gridcolor="rgba(151,185,211,.09)", zeroline=False)
    figure.update_yaxes(gridcolor="rgba(151,185,211,.09)", zeroline=False)
    return figure


def render_header(data: pd.DataFrame, predictor: Predictor | None) -> None:
    latest = data["timestamp"].max().strftime("%b %Y") if not data.empty else "Unavailable"
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">Urban demand intelligence</div>
          <div class="hero-title">AquaOps</div>
          <div class="hero-copy">
            Production-style monthly water-demand forecasting for Austin ZIP-code
            zones, backed by observed utility, climate and drought data.
          </div>
          <span class="badge">Observed data through {latest}</span>
          <span class="badge">Rolling-origin backtests</span>
          <span class="badge">Baseline-gated promotion</span>
          <span class="badge">{"Champion online" if predictor else "Model unavailable"}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpis(data: pd.DataFrame, predictor: Predictor | None) -> None:
    metrics = predictor.metrics if predictor else {}
    total_demand = data["demand_liters"].sum() if not data.empty else 0
    columns = st.columns(5)
    columns[0].metric("Champion sMAPE", f"{metrics.get('smape', 0):.2f}%")
    columns[1].metric("WAPE", f"{metrics.get('wape', 0):.2f}%")
    columns[2].metric("Observed zones", data["zone_id"].nunique() if not data.empty else 0)
    columns[3].metric("Observed rows", f"{len(data):,}")
    columns[4].metric("Demand represented", f"{total_demand / 1e9:,.1f}B L")


def render_demand(data: pd.DataFrame) -> None:
    st.subheader("Demand intelligence")
    st.markdown(
        '<div class="section-copy">Explore monthly demand patterns across '
        "the observed ZIP-code cohort.</div>",
        unsafe_allow_html=True,
    )
    if data.empty:
        st.error(f"Observed dataset was not found at `{DATA_PATH}`.")
        return

    filter_1, filter_2 = st.columns([2, 1])
    zones = sorted(data["zone_id"].unique())
    selected_zones = filter_1.multiselect(
        "ZIP-code zones",
        zones,
        default=zones[: min(6, len(zones))],
    )
    history = filter_2.select_slider(
        "History window",
        options=[24, 36, 60, 96, 144],
        value=60,
        format_func=lambda months: f"{months} months",
    )

    start = data["timestamp"].max() - pd.DateOffset(months=history)
    filtered = data[data["zone_id"].isin(selected_zones) & (data["timestamp"] >= start)]
    figure = px.line(
        filtered,
        x="timestamp",
        y="demand_liters",
        color="zone_id",
        title="Monthly demand by ZIP-code zone",
        labels={
            "timestamp": "",
            "demand_liters": "Demand (liters)",
            "zone_id": "ZIP code",
        },
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    figure.update_traces(line=dict(width=2))
    figure.update_layout(hovermode="x unified")
    st.plotly_chart(plot_layout(figure), width="stretch")

    monthly = data.groupby("timestamp", as_index=False)["demand_liters"].sum()
    latest = monthly.iloc[-1]
    previous_year = monthly[monthly["timestamp"] == latest["timestamp"] - pd.DateOffset(years=1)]
    year_delta = (
        (latest["demand_liters"] / previous_year.iloc[0]["demand_liters"] - 1) * 100
        if not previous_year.empty
        else 0
    )
    hottest = data.groupby("zone_id")["demand_liters"].mean().idxmax()
    insights = st.columns(3)
    insights[0].markdown(
        f'<div class="insight-card"><div class="insight-title">Latest network demand</div>'
        f'<div class="insight-value">{latest["demand_liters"] / 1e9:,.2f}B liters</div>'
        f'<div class="insight-note">{year_delta:+.1f}% versus the same month last year</div></div>',
        unsafe_allow_html=True,
    )
    insights[1].markdown(
        f'<div class="insight-card"><div class="insight-title">Highest average-demand zone</div>'
        f'<div class="insight-value">{hottest}</div>'
        '<div class="insight-note">Across the complete observed history</div></div>',
        unsafe_allow_html=True,
    )
    insights[2].markdown(
        f'<div class="insight-card"><div class="insight-title">Observed period</div>'
        f'<div class="insight-value">{data["timestamp"].min():%b %Y} - '
        f"{data['timestamp'].max():%b %Y}</div>"
        '<div class="insight-note">Monthly public utility observations</div></div>',
        unsafe_allow_html=True,
    )


def render_model(predictor: Predictor | None, metadata: dict[str, Any] | None) -> None:
    st.subheader("Champion evaluation")
    st.markdown(
        '<div class="section-copy">Evidence from four six-month '
        "rolling-origin backtest windows.</div>",
        unsafe_allow_html=True,
    )
    if predictor is None:
        st.error(f"Champion model was not found at `{MODEL_PATH}`.")
        return

    metrics = predictor.metrics
    columns = st.columns(4)
    columns[0].metric("MAE", f"{metrics.get('mae', 0) / 1e6:.2f}M L")
    columns[1].metric("RMSE", f"{metrics.get('rmse', 0) / 1e6:.2f}M L")
    columns[2].metric("sMAPE", f"{metrics.get('smape', 0):.2f}%")
    columns[3].metric("WAPE", f"{metrics.get('wape', 0):.2f}%")

    image_1, image_2 = st.columns(2)
    for column, filename, caption in (
        (image_1, "actual-vs-predicted.png", "Actual vs predicted demand"),
        (image_2, "baseline-comparison.png", "Model vs simple baselines"),
    ):
        path = FIGURES_PATH / filename
        if path.exists():
            column.image(path, caption=caption, width="stretch")

    image_3, image_4 = st.columns(2)
    for column, filename, caption in (
        (image_3, "backtest-windows.png", "Performance by backtest window"),
        (image_4, "feature-importance.png", "Champion feature importance"),
    ):
        path = FIGURES_PATH / filename
        if path.exists():
            column.image(path, caption=caption, width="stretch")

    if metadata:
        evaluation = metadata.get("evaluation", {})
        windows_won = evaluation.get("windows_won", "Unknown")
        best_baseline = evaluation.get("best_baseline", "Unknown")
        st.info(
            f"Promotion decision: champion beat the best baseline in "
            f"{windows_won} of 4 windows. Best baseline: {best_baseline}."
        )


def current_drift(data: pd.DataFrame) -> dict[str, Any] | None:
    if data.empty:
        return None
    periods = pd.Index(data["timestamp"].drop_duplicates().sort_values())
    if len(periods) < 48:
        return None
    reference_periods = periods[-48:-12]
    current_periods = periods[-12:]
    return calculate_drift(
        data[data["timestamp"].isin(reference_periods)],
        data[data["timestamp"].isin(current_periods)],
        ["demand_liters", "temperature_c", "rainfall_mm"],
        threshold=0.2,
    )


def render_operations(data: pd.DataFrame) -> None:
    st.subheader("Operational monitoring")
    st.markdown(
        '<div class="section-copy">Latest 12 months compared with the '
        "preceding 36-month reference window.</div>",
        unsafe_allow_html=True,
    )
    report = current_drift(data)
    if not report:
        st.info("Not enough observed history to calculate drift.")
        return

    status = "Review required" if report["drift_detected"] else "Stable"
    columns = st.columns(3)
    columns[0].metric("Monitoring status", status)
    columns[1].metric("PSI threshold", f"{report['threshold']:.2f}")
    columns[2].metric(
        "Features flagged",
        sum(item["drift_detected"] for item in report["features"].values()),
    )

    drift = pd.DataFrame(
        [
            {
                "Feature": name.replace("_", " ").title(),
                "PSI": values["psi"],
                "Status": "Drift" if values["drift_detected"] else "Stable",
            }
            for name, values in report["features"].items()
        ]
    )
    figure = px.bar(
        drift,
        x="Feature",
        y="PSI",
        color="Status",
        color_discrete_map={"Stable": MINT, "Drift": ORANGE},
        title="Population Stability Index",
    )
    figure.add_hline(
        y=report["threshold"],
        line_dash="dash",
        line_color=CYAN,
        annotation_text="Review threshold",
    )
    st.plotly_chart(plot_layout(figure), width="stretch")


def render_prediction(features: pd.DataFrame, predictor: Predictor | None) -> None:
    st.subheader("Scenario forecast")
    st.markdown(
        '<div class="section-copy">Start from the latest observed feature '
        "state and test a climate scenario.</div>",
        unsafe_allow_html=True,
    )
    if features.empty or predictor is None:
        st.info("The feature store and champion model are required.")
        return

    zones = sorted(features["zone_id"].unique())
    selected_zone = st.selectbox("ZIP-code zone", zones)
    latest = features[features["zone_id"] == selected_zone].iloc[-1].copy()

    input_1, input_2, input_3 = st.columns(3)
    temperature = input_1.number_input(
        "Mean temperature (C)",
        value=float(latest["temperature_c"]),
        step=0.5,
    )
    rainfall = input_2.number_input(
        "Monthly rainfall (mm)",
        min_value=0.0,
        value=float(latest["rainfall_mm"]),
        step=5.0,
    )
    evapotranspiration = input_3.number_input(
        "Evapotranspiration (mm)",
        min_value=0.0,
        value=float(latest["evapotranspiration_mm"]),
        step=5.0,
    )

    prediction_features = {column: latest[column] for column in predictor.feature_columns}
    prediction_features["temperature_c"] = temperature
    prediction_features["rainfall_mm"] = rainfall
    prediction_features["evapotranspiration_mm"] = evapotranspiration

    if st.button("Run scenario forecast", type="primary", width="stretch"):
        prediction = predictor.predict(prediction_features)
        latest_actual = float(latest["demand_liters"])
        change = (prediction / latest_actual - 1) * 100
        result_1, result_2 = st.columns(2)
        result_1.metric("Forecast demand", f"{prediction / 1e6:,.2f}M liters")
        result_2.metric("Versus latest observed", f"{change:+.2f}%")
        st.caption(
            "Scenario forecasts hold all lagged demand and contextual features "
            "at their latest observed values except the controls above."
        )


def main() -> None:
    data = load_demand_data(DATA_PATH)
    features = load_features(FEATURES_PATH)
    predictor = load_predictor(MODEL_PATH)
    metadata = load_json(METADATA_PATH)

    render_header(data, predictor)
    render_kpis(data, predictor)
    st.write("")

    demand_tab, model_tab, operations_tab, forecast_tab = st.tabs(
        ["Demand", "Model evidence", "Monitoring", "Scenario forecast"]
    )
    with demand_tab:
        render_demand(data)
    with model_tab:
        render_model(predictor, metadata)
    with operations_tab:
        render_operations(data)
    with forecast_tab:
        render_prediction(features, predictor)


if __name__ == "__main__":
    main()
