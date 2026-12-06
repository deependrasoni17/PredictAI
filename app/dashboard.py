
import sys
import io
import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.inference.predictor import PredictAIPredictor


METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"
CONFIGS = ROOT / "configs"
DATA = ROOT / "data" / "processed"


# ==========================================
# 1. Dashboard configuration
# ==========================================

st.set_page_config(
    page_title="PredictAI | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 12px;
    padding: 16px;
}

h1 {
    letter-spacing: -1px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. Cached resources
# ==========================================

@st.cache_data
def load_csv(filename):

    return pd.read_csv(METRICS / filename)


@st.cache_data
def load_config(filename):

    with open(CONFIGS / filename) as f:
        return json.load(f)


@st.cache_resource
def load_predictor():

    return PredictAIPredictor()


def show_figure(filename, caption=None):

    path = FIGURES / filename

    if path.exists():

        st.image(
            str(path),
            caption=caption
        )

    else:

        st.info(f"Figure unavailable: {filename}")


def download_dataframe(df, filename):

    st.download_button(
        label="Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv"
    )


def latest_per_engine(df):

    return (
        df.sort_values(["engine_id", "cycle"])
        .groupby("engine_id")
        .tail(1)
        .reset_index(drop=True)
    )


# ==========================================
# 3. Interactive trajectory charts
# ==========================================

def rul_chart(engine, coverage=90):

    lower = f"Adaptive_Lower_{coverage}"
    upper = f"Adaptive_Upper_{coverage}"

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=engine["cycle"],
        y=engine[upper],
        mode="lines",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip"
    ))

    fig.add_trace(go.Scatter(
        x=engine["cycle"],
        y=engine[lower],
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(59,130,246,0.18)",
        name=f"Nominal {coverage}% interval"
    ))

    if "RUL" in engine.columns:

        fig.add_trace(go.Scatter(
            x=engine["cycle"],
            y=engine["RUL"],
            mode="lines",
            name="Actual RUL",
            line=dict(
                color="#64748b",
                dash="dash",
                width=2
            )
        ))

    fig.add_trace(go.Scatter(
        x=engine["cycle"],
        y=engine["Predicted_RUL"],
        mode="lines",
        name="Predicted RUL",
        line=dict(
            color="#2563eb",
            width=3
        )
    ))

    fig.update_layout(
        title="Remaining Useful Life",
        xaxis_title="Operating cycle",
        yaxis_title="Remaining cycles",
        hovermode="x unified",
        height=440,
        legend=dict(orientation="h")
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def probability_chart(engine):

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=engine["cycle"],
        y=engine["Failure_Probability"] * 100,
        mode="lines",
        name="Calibrated failure probability",
        line=dict(
            color="#dc2626",
            width=2
        ),
        fill="tozeroy",
        fillcolor="rgba(220,38,38,0.10)"
    ))

    fig.update_layout(
        title="Estimated Failure Probability — Next 20 Cycles",
        xaxis_title="Operating cycle",
        yaxis_title="Estimated probability (%)",
        yaxis=dict(range=[0, 105]),
        height=380,
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def anomaly_chart(engine):

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=engine["cycle"],
        y=engine["Anomaly_Normalized"],
        mode="lines",
        name="Normalized anomaly score",
        line=dict(
            color="#7c3aed",
            width=2
        )
    ))

    fig.add_hline(
        y=1,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text="Anomaly threshold"
    )

    anomalies = engine[
        engine["Anomaly_Flag"] == 1
    ]

    fig.add_trace(go.Scatter(
        x=anomalies["cycle"],
        y=anomalies["Anomaly_Normalized"],
        mode="markers",
        name="Flagged observations",
        marker=dict(
            color="#dc2626",
            size=5
        )
    ))

    fig.update_layout(
        title="Isolation Forest Anomaly Score",
        xaxis_title="Operating cycle",
        yaxis_title="Score / threshold",
        height=380
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==========================================
# 4. Shared engine monitoring interface
# ==========================================

def show_engine(engine, coverage=90):

    engine = engine.sort_values("cycle")

    latest = engine.iloc[-1]

    lower = latest[f"Adaptive_Lower_{coverage}"]
    upper = latest[f"Adaptive_Upper_{coverage}"]

    st.subheader(
        f"Engine {int(latest['engine_id'])} — "
        f"Cycle {int(latest['cycle'])}"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Predicted RUL",
        f"{latest['Predicted_RUL']:.2f} cycles"
    )

    c2.metric(
        "Failure probability",
        f"{latest['Failure_Probability']:.2%}"
    )

    c3.metric(
        f"Nominal {coverage}% interval",
        f"{lower:.1f} – {upper:.1f}"
    )

    c4.metric(
        "Anomaly score",
        f"{latest['Anomaly_Normalized']:.3f}"
    )

    if "RUL" in engine.columns:

        c1, c2 = st.columns(2)

        c1.metric(
            "Actual RUL",
            f"{latest['RUL']:.0f} cycles"
        )

        c2.metric(
            "Absolute RUL error",
            f"{abs(latest['RUL'] - latest['Predicted_RUL']):.2f}"
        )

    if latest["Anomaly_Flag"] == 1:

        st.warning(
            "Sensor behaviour exceeds the learned "
            "healthy-reference anomaly threshold."
        )

    else:

        st.success(
            "Latest sensor observation is below "
            "the anomaly threshold."
        )

    # First maintenance warning observed in history
    warnings = engine[
        engine["Maintenance_Warning"].astype(bool)
    ]

    if not warnings.empty:

        first_cycle = int(
            warnings["cycle"].iloc[0]
        )

        config = load_config(
            "FD001_maintenance.json"
        )

        delay = config["scenarios"]["Base"][
            "preparation_cycles"
        ]

        due_cycle = first_cycle + delay

        st.warning(
            f"Simulated maintenance recommendation: "
            f"first warning at cycle {first_cycle}; "
            f"maintenance due at cycle {due_cycle}."
        )

        if latest["cycle"] >= due_cycle:

            st.caption(
                "The observed history has reached or passed "
                "the simulated maintenance due cycle."
            )

    else:

        st.info(
            "The selected maintenance policy has not "
            "triggered within the supplied history."
        )

    rul_chart(engine, coverage)

    c1, c2 = st.columns(2)

    with c1:

        probability_chart(engine)

    with c2:

        anomaly_chart(engine)

    st.caption(
        "Prediction intervals are empirical. "
        "Early-life RUL estimates can be underestimated "
        "because the model was trained with a capped target."
    )

    with st.expander("Detailed prediction data"):

        st.dataframe(
            engine,
            use_container_width=True,
            hide_index=True
        )

        download_dataframe(
            engine,
            f"engine_{int(latest['engine_id'])}_predictions.csv"
        )


# ==========================================
# 5. Project overview
# ==========================================

def overview():

    st.title("PredictAI")

    st.subheader(
        "Explainable Predictive Maintenance "
        "and Remaining Useful Life Estimation"
    )

    st.write(
        "An end-to-end Data Science system integrating "
        "sensor analytics, Machine Learning, Deep Learning, "
        "explainability, uncertainty quantification and "
        "simulated maintenance optimization."
    )

    st.caption(
        "Developed by Deependra Soni | IIT Jodhpur"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Official test engines", "100")
    c2.metric("Ensemble RMSE", "15.21 cycles")
    c3.metric("Endpoint ROC-AUC", "0.9896")
    c4.metric("Simulated validation savings", "85.05%")

    st.divider()

    st.subheader("System architecture")

    st.graphviz_chart("""
    digraph {
        rankdir=TB;
        node [
            shape=box,
            style="rounded",
            fontname="Arial"
        ];

        Sensors [label="15 Sensors + Operating Features"];
        Preprocess [label="Causal Preprocessing"];
        Ensemble [label="PredictAI-Net Deep Ensemble"];
        RUL [label="RUL Regression"];
        Failure [label="Failure Classification"];
        Calibration [label="Platt Calibration"];
        Intervals [label="Adaptive RUL Intervals"];
        Anomaly [label="Isolation Forest"];
        Policy [label="Hybrid Maintenance Policy"];
        Dashboard [label="PredictAI Dashboard"];

        Sensors -> Preprocess;
        Preprocess -> Ensemble;
        Preprocess -> Anomaly;

        Ensemble -> RUL;
        Ensemble -> Failure;

        RUL -> Intervals;
        Failure -> Calibration;

        Calibration -> Policy;
        Intervals -> Policy;

        Policy -> Dashboard;
        Anomaly -> Dashboard;
    }
    """)

    st.subheader("Dataset and experiments")

    dataset = pd.DataFrame({
        "Dataset split": [
            "Training",
            "Validation",
            "Official test"
        ],
        "Engines": [80, 20, 100],
        "Observations": [
            16561, 4070, 13096
        ]
    })

    st.dataframe(
        dataset,
        use_container_width=True,
        hide_index=True
    )

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("#### Model capabilities")

        st.markdown("""
        - RUL regression
        - Failure-within-20-cycle classification
        - Sensor anomaly detection
        - Probability calibration
        - Adaptive prediction intervals
        - Explainable model predictions
        """)

    with c2:

        st.markdown("#### Experimental design")

        st.markdown("""
        - Engine-disjoint data splitting
        - Grouped cross-validation
        - Optuna hyperparameter optimization
        - Architecture ablation
        - Multi-seed robustness analysis
        - Independent official test evaluation
        """)

    st.info(
        "Research and portfolio demonstration using "
        "simulated NASA C-MAPSS FD001 data. "
        "Not a certified industrial or aviation "
        "maintenance system."
    )


# ==========================================
# 6. Official test engine monitoring
# ==========================================

def engine_monitoring():

    st.title("Engine Health Monitoring")

    df = load_csv(
        "FD001_official_test_predictions.csv"
    )

    latest = latest_per_engine(df)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Observed engines",
        len(latest)
    )

    c2.metric(
        "Mean predicted RUL",
        f"{latest['Predicted_RUL'].mean():.1f}"
    )

    c3.metric(
        "Anomalous latest readings",
        int(latest["Anomaly_Flag"].sum())
    )

    c4.metric(
        "Engines with historical warnings",
        int(
            df.groupby("engine_id")[
                "Maintenance_Warning"
            ].any().sum()
        )
    )

    st.subheader("Fleet risk overview")

    fig = px.scatter(
        latest,
        x="Predicted_RUL",
        y="Failure_Probability",
        color="Anomaly_Normalized",
        hover_data=[
            "engine_id",
            "cycle",
            "Lower_RUL",
            "Upper_RUL"
        ],
        labels={
            "Predicted_RUL": "Predicted RUL",
            "Failure_Probability": "Failure probability"
        },
        title="Latest observation of each test engine"
    )

    fig.update_yaxes(tickformat=".0%")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    c1, c2 = st.columns(2)

    engine_id = c1.selectbox(
        "Select engine",
        sorted(df["engine_id"].unique())
    )

    coverage = c2.selectbox(
        "Nominal prediction interval (%)",
        [80, 90, 95],
        index=1
    )

    engine = df[
        df["engine_id"] == engine_id
    ]

    show_engine(engine, coverage)


# ==========================================
# 7. Live CSV prediction
# ==========================================

def live_prediction():

    st.title("Live CSV Prediction")

    st.write(
        "Upload observed FD001-format sensor histories "
        "to generate predictions using our frozen models."
    )

    predictor = load_predictor()

    with st.expander("Required CSV format"):

        st.code(
            ", ".join(predictor.required_columns),
            language="text"
        )

        st.markdown("""
        - Each engine must start at cycle 1.
        - Operating cycles must be consecutive.
        - Sensor values must be numeric and finite.
        - Duplicate engine-cycle records are not allowed.
        - Actual RUL and failure labels are not required.
        - Maximum supported rows: 20,000.
        """)

    # Example input without ground-truth labels
    sample_data = pd.read_csv(
        DATA / "FD001_test.csv"
    )

    sample = sample_data[
        sample_data["engine_id"] == 1
    ][predictor.required_columns]

    st.download_button(
        "Download sample sensor CSV",
        sample.to_csv(index=False).encode("utf-8"),
        file_name="predictai_sample_input.csv",
        mime="text/csv"
    )

    uploaded = st.file_uploader(
        "Upload engine sensor observations",
        type=["csv"]
    )

    if uploaded is None:

        st.info("Upload a CSV file to begin inference.")
        return

    raw = uploaded.getvalue()

    if len(raw) > 20 * 1024 * 1024:

        st.error("Maximum CSV file size is 20 MB.")
        return

    fingerprint = hashlib.sha256(raw).hexdigest()

    try:

        data = pd.read_csv(io.BytesIO(raw))

    except Exception as error:

        st.error(f"CSV could not be read: {error}")
        return

    if len(data) > 20000:

        st.error("Maximum supported rows: 20,000.")
        return

    st.caption(
        f"Uploaded rows: {len(data):,} | "
        f"Columns: {len(data.columns)}"
    )

    st.dataframe(
        data.head(10),
        use_container_width=True,
        hide_index=True
    )

    if st.button(
        "Run PredictAI Inference",
        type="primary"
    ):

        st.session_state.pop(
            "live_prediction_result", None
        )

        try:

            with st.spinner(
                "Running frozen model inference..."
            ):

                result = predictor.predict(data)

            st.session_state[
                "live_prediction_result"
            ] = {
                "fingerprint": fingerprint,
                "predictions": result
            }

        except Exception as error:

            st.error(f"Prediction failed: {error}")
            return

    saved = st.session_state.get(
        "live_prediction_result"
    )

    if (
        saved is None
        or saved["fingerprint"] != fingerprint
    ):

        return

    result = saved["predictions"]

    latest = latest_per_engine(result)

    st.success(
        f"Inference completed for {len(result):,} "
        f"observations and {len(latest)} engines."
    )

    st.subheader("Latest prediction per engine")

    columns = [
        "engine_id",
        "cycle",
        "Predicted_RUL",
        "Failure_Probability",
        "Lower_RUL",
        "Upper_RUL",
        "Anomaly_Normalized",
        "Maintenance_Scheduled",
        "Maintenance_Due_Cycle"
    ]

    st.dataframe(
        latest[columns].round(4),
        use_container_width=True,
        hide_index=True
    )

    download_dataframe(
        result,
        "predictai_live_predictions.csv"
    )

    c1, c2 = st.columns(2)

    engine_id = c1.selectbox(
        "Inspect uploaded engine",
        sorted(result["engine_id"].unique())
    )

    coverage = c2.selectbox(
        "Prediction interval (%)",
        [80, 90, 95],
        index=1
    )

    show_engine(
        result[result["engine_id"] == engine_id],
        coverage
    )


# ==========================================
# 8. Model performance
# ==========================================

def model_performance():

    st.title("Model Performance")

    regression = load_csv(
        "FD001_official_regression.csv"
    )

    best = regression.loc[
        regression["RMSE"].idxmin()
    ]

    custom = regression[
        regression["Model"] ==
        "PredictAI-Net_A6_Ensemble"
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Best standalone regression model",
        best["Model"]
    )

    c2.metric(
        "Best endpoint RMSE",
        f"{best['RMSE']:.4f}"
    )

    c3.metric(
        "PredictAI-Net endpoint RMSE",
        f"{custom['RMSE']:.4f}"
    )

    metric = st.selectbox(
        "Select regression metric",
        ["RMSE", "MAE", "R2", "NASA_Score"]
    )

    ordered = regression.sort_values(
        metric,
        ascending=(metric == "R2")
    )

    fig = px.bar(
        ordered,
        x=metric,
        y="Model",
        orientation="h",
        color="Model",
        title=f"Official Test Comparison — {metric}"
    )

    fig.update_layout(
        height=570,
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        regression.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "ANN achieved the lowest standalone endpoint RMSE. "
        "PredictAI-Net remains the primary integrated "
        "multitask system, as selected before official testing."
    )

    st.subheader("Failure classification")

    classification = load_csv(
        "FD001_official_classification.csv"
    )

    st.dataframe(
        classification.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Probability calibration")

    calibration = load_csv(
        "FD001_official_calibration.csv"
    )

    st.dataframe(
        calibration.round(6),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Prediction interval coverage")

    intervals = load_csv(
        "FD001_official_intervals.csv"
    )

    fig = px.bar(
        intervals,
        x="Nominal_Coverage",
        y="Empirical_Coverage",
        color="Evaluation_Set",
        barmode="group",
        title="Nominal versus empirical interval coverage"
    )

    fig.update_yaxes(
        tickformat=".0%",
        range=[0, 1.05]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        intervals.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "Nominal 90% intervals achieved 95% endpoint "
        "coverage but only 68.26% coverage across "
        "all observed test cycles."
    )


# ==========================================
# 9. Explainable AI
# ==========================================

def explainability():

    st.title("Explainable Artificial Intelligence")

    st.write(
        "Validation-based explanations from statistical "
        "analysis, SHAP, temporal attention and "
        "Integrated Gradients."
    )

    method = st.radio(
        "Explanation method",
        [
            "SHAP",
            "Integrated Gradients",
            "Temporal Attention",
            "Statistical Analysis"
        ],
        horizontal=True
    )

    if method == "SHAP":

        st.subheader("LightGBM feature attribution")

        c1, c2 = st.columns(2)

        with c1:

            show_figure(
                "FD001_SHAP_global.png"
            )

        with c2:

            show_figure(
                "FD001_SHAP_beeswarm.png"
            )

        show_figure(
            "FD001_SHAP_waterfall.png",
            "Individual validation prediction"
        )

        df = load_csv(
            "FD001_SHAP_importance.csv"
        )

        st.dataframe(
            df.head(20).round(5),
            use_container_width=True,
            hide_index=True
        )

    elif method == "Integrated Gradients":

        df = load_csv(
            "FD001_A6_IG_importance.csv"
        )

        c1, c2 = st.columns(2)

        with c1:

            show_figure(
                "FD001_A6_IG_RUL_importance.png"
            )

        with c2:

            show_figure(
                "FD001_A6_IG_failure_importance.png"
            )

        show_figure(
            "FD001_A6_IG_temporal.png"
        )

        st.subheader("Individual validation explanations")

        show_figure(
            "FD001_A6_IG_local_RUL.png"
        )

        show_figure(
            "FD001_A6_IG_local_Failure.png"
        )

        st.dataframe(
            df.round(5),
            use_container_width=True,
            hide_index=True
        )

    elif method == "Temporal Attention":

        show_figure(
            "FD001_A6_attention_heatmap.png"
        )

        show_figure(
            "FD001_A6_attention_profiles.png"
        )

        show_figure(
            "FD001_A6_individual_attention.png"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Healthy: last 5 cycles", "11.24%")
        c2.metric("Degrading: last 5 cycles", "19.69%")
        c3.metric("Critical: last 5 cycles", "43.09%")

    else:

        show_figure(
            "FD001_sensor_degradation.png"
        )

        c1, c2 = st.columns(2)

        with c1:

            show_figure(
                "FD001_sensor_RUL_correlation.png"
            )

        with c2:

            show_figure(
                "FD001_sensor_importance.png"
            )

    st.caption(
        "These are previously computed experimental "
        "explanations, not live explanations of uploaded data. "
        "Attribution and attention do not establish causality."
    )


# ==========================================
# 10. Anomaly detection
# ==========================================

def anomaly_detection():

    st.title("Anomaly Detection")

    st.write(
        "Comparison of Isolation Forest, PCA and "
        "a neural autoencoder trained on healthy "
        "reference observations."
    )

    comparison = load_csv(
        "FD001_anomaly_comparison.csv"
    )

    official = load_csv(
        "FD001_official_anomaly.csv"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Selected detector", "Isolation Forest")
    c2.metric("Critical test alarm rate", "100%")
    c3.metric("Healthy test alarm rate", "5.96%")

    st.subheader("Validation detector comparison")

    st.dataframe(
        comparison.round(6),
        use_container_width=True,
        hide_index=True
    )

    show_figure(
        "FD001_anomaly_detection_rates.png"
    )

    st.subheader("Official test alarm rates")

    fig = px.bar(
        official,
        x="Stage",
        y="Alarm_Rate",
        color="Stage",
        category_orders={
            "Stage": [
                "Healthy",
                "Degrading",
                "Critical"
            ]
        }
    )

    fig.update_yaxes(
        tickformat=".0%",
        range=[0, 1.05]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        official.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Anomaly evaluation uses RUL-based degradation "
        "stages as proxy labels. Anomaly scores are not "
        "failure probabilities."
    )


# ==========================================
# 11. Maintenance optimization
# ==========================================

def maintenance():

    st.title("Maintenance Cost Optimization")

    config = load_config(
        "FD001_maintenance.json"
    )

    df = load_csv(
        "FD001_maintenance_comparison.csv"
    )

    st.write(
        f"OOF-selected policy: "
        f"**{config['selected_policy']}**"
    )

    scenario = st.selectbox(
        "Hypothetical cost scenario",
        list(config["scenarios"])
    )

    assumptions = config["scenarios"][scenario]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Planned maintenance",
        assumptions["planned_cost"]
    )

    c2.metric(
        "Failure cost",
        assumptions["failure_cost"]
    )

    c3.metric(
        "Unused life cost/cycle",
        assumptions["unused_life_cost"]
    )

    c4.metric(
        "Preparation cycles",
        assumptions["preparation_cycles"]
    )

    subset = df[
        (df["Split"] == "Validation")
        & (df["Scenario"] == scenario)
    ].sort_values("Mean_Cost")

    selected = subset[
        subset["Policy"] ==
        config["selected_policy"]
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Selected policy mean cost",
        f"{selected['Mean_Cost']:,.2f}"
    )

    c2.metric(
        "Simulated savings",
        f"{selected['Savings_Percent']:.2f}%"
    )

    c3.metric(
        "Simulated failures prevented",
        f"{int(selected['Prevented_Failures'])}/"
        f"{int(selected['Engines'])}"
    )

    fig = px.bar(
        subset.sort_values(
            "Mean_Cost",
            ascending=False
        ),
        x="Mean_Cost",
        y="Policy",
        orientation="h",
        color="Savings_Percent",
        title="Simulated validation maintenance costs"
    )

    fig.update_layout(height=550)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        subset.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Interactive hypothetical cost calculator")

    lead = st.slider(
        "Warning lead time (cycles)",
        0, 60, 15
    )

    delay = st.slider(
        "Preparation time (cycles)",
        1, 20,
        int(assumptions["preparation_cycles"])
    )

    planned_cost = st.number_input(
        "Planned maintenance cost",
        min_value=0,
        value=int(assumptions["planned_cost"])
    )

    failure_cost = st.number_input(
        "Unplanned failure cost",
        min_value=1,
        value=int(assumptions["failure_cost"])
    )

    unused_cost = st.number_input(
        "Unused life cost per cycle",
        min_value=0,
        value=int(assumptions["unused_life_cost"])
    )

    prevented = lead > delay

    unused_life = (
        lead - delay if prevented else 0
    )

    total = (
        planned_cost + unused_life * unused_cost
        if prevented
        else failure_cost
    )

    savings = 100 * (
        failure_cost - total
    ) / failure_cost

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Simulated total cost",
        f"{total:,.0f}"
    )

    c2.metric(
        "Unused engine life",
        f"{unused_life} cycles"
    )

    c3.metric(
        "Simulated savings",
        f"{savings:.2f}%"
    )

    if prevented:

        st.success(
            "Failure prevented under the simulated assumptions."
        )

    else:

        st.error(
            "Maintenance cannot be completed before "
            "the assumed failure time."
        )

    st.warning(
        "Costs and intervention outcomes are hypothetical. "
        "Complete lifecycle savings cannot be evaluated "
        "on the truncated official test trajectories."
    )


# ==========================================
# 12. Sidebar navigation
# ==========================================

st.sidebar.title("⚙️ PredictAI")

st.sidebar.caption(
    "Intelligent Predictive Maintenance"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Engine Health Monitoring",
        "Live CSV Prediction",
        "Model Performance",
        "Explainable AI",
        "Anomaly Detection",
        "Maintenance Optimization"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("""
**Dataset:** NASA C-MAPSS FD001

**Primary system:** PredictAI-Net Ensemble

**Inference:** CPU

**Developer:** Deependra Soni
""")

st.sidebar.caption(
    "Research and portfolio demonstration"
)


# ==========================================
# 13. Route to selected page
# ==========================================

PAGES = {
    "Project Overview": overview,
    "Engine Health Monitoring": engine_monitoring,
    "Live CSV Prediction": live_prediction,
    "Model Performance": model_performance,
    "Explainable AI": explainability,
    "Anomaly Detection": anomaly_detection,
    "Maintenance Optimization": maintenance
}

PAGES[page]()
