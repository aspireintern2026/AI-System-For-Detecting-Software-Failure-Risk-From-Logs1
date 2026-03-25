"""
streamlit_dashboard.py
Monitoring dashboard for the AI Software Failure Detection System.
Run: streamlit run app/streamlit_dashboard.py
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

# Allow imports from src/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

# ─── Page config ─────────────────────────────
st.set_page_config(
    page_title="AI Log Failure Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ─────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252836);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #2d3148;
        text-align: center;
    }
    .risk-high   { color: #ff4b4b; font-weight: bold; font-size: 1.4em; }
    .risk-medium { color: #ffa500; font-weight: bold; font-size: 1.4em; }
    .risk-low    { color: #00c851; font-weight: bold; font-size: 1.4em; }
    .stTextArea textarea { font-family: monospace; }
</style>
""", unsafe_allow_html=True)


# ─── Load predictor (cached) ─────────────────
@st.cache_resource
def load_predictor():
    try:
        from predict import FailurePredictor
        model_path = os.path.join(ROOT, "models", "failure_model.pkl")
        fe_path    = os.path.join(ROOT, "models", "feature_engineer.pkl")
        return FailurePredictor(model_path=model_path, fe_path=fe_path)
    except Exception as e:
        return None, str(e)


# ─── Sidebar ─────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=80)
    st.title("⚙️ Settings")
    server_id = st.text_input("Server ID", value="S01")
    log_level = st.selectbox("Log Level", ["INFO", "WARNING", "ERROR", "CRITICAL"])

    st.markdown("---")
    st.markdown("### System Metrics")
    cpu    = st.slider("CPU Usage (%)",     0, 100, 50)
    memory = st.slider("Memory Usage (%)",  0, 100, 50)
    disk   = st.slider("Disk Usage (%)",    0, 100, 40)
    latency= st.slider("Network Latency (ms)", 1, 1000, 100)

    st.markdown("---")
    st.markdown("### About")
    st.info("AI-powered log analysis to predict software failure risk in real time.")


# ─── Header ──────────────────────────────────
st.markdown("# 🔍 AI Log Failure Detection System")
st.markdown("Analyze system logs to detect failure risk using machine learning.")
st.markdown("---")


# ─── Tabs ────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔬 Analyze Log", "📁 Batch Analysis", "📊 Dashboard"])


# ════════════════════════════════════════════════
# TAB 1 — Single log analysis
# ════════════════════════════════════════════════
with tab1:
    st.subheader("Paste a Log Message for Analysis")

    examples = {
        "Normal":   "INFO User authenticated successfully",
        "Warning":  "WARNING Disk usage at 92% capacity",
        "Error":    "ERROR Database connection timeout after 5000ms",
        "Critical": "CRITICAL Out of memory: killing process 4521",
    }

    col_ex1, col_ex2, col_ex3, col_ex4 = st.columns(4)
    for col, (label, msg) in zip([col_ex1, col_ex2, col_ex3, col_ex4], examples.items()):
        if col.button(f"Example: {label}"):
            st.session_state["log_input"] = msg

    log_input = st.text_area(
        "Log Message",
        value=st.session_state.get("log_input", ""),
        height=120,
        placeholder="Paste your log message here...",
    )

    if st.button("🚀 Analyze Log", type="primary", use_container_width=True):
        if not log_input.strip():
            st.warning("Please enter a log message.")
        else:
            predictor = load_predictor()
            if predictor is None:
                st.error("Model not found. Run `python src/train_model.py` first.")
            else:
                with st.spinner("Analyzing..."):
                    time.sleep(0.4)
                    result = predictor.predict_single(
                        log_message=log_input,
                        log_level=log_level,
                        cpu_usage=cpu,
                        memory_usage=memory,
                        disk_usage=disk,
                        network_latency=latency,
                        server_id=server_id,
                    )

                score = result["failure_risk_score"]
                level = result["risk_level"]
                css   = {"High": "risk-high", "Medium": "risk-medium", "Low": "risk-low"}[level]
                color = {"High": "#ff4b4b",   "Medium": "#ffa500",     "Low": "#00c851"}[level]

                st.markdown("---")
                c1, c2, c3 = st.columns(3)
                c1.metric("Server ID", result["server_id"])
                c2.metric("Risk Score", f"{score:.2%}")
                c3.markdown(f'<div class="metric-card"><span class="{css}">{level} RISK</span></div>', unsafe_allow_html=True)

                st.markdown(f"**Potential Issue:** `{result['potential_issue']}`")

                # Risk gauge (matplotlib)
                fig, ax = plt.subplots(figsize=(5, 2.5), facecolor="#1e2130")
                ax.set_facecolor("#1e2130")
                bar_colors = ["#00c851", "#ffa500", "#ff4b4b"]
                for i, (lo, hi, c) in enumerate([(0, .4, bar_colors[0]), (.4, .65, bar_colors[1]), (.65, 1, bar_colors[2])]):
                    ax.barh(0, hi - lo, left=lo, height=0.3, color=c, alpha=0.4)
                ax.barh(0, score, height=0.3, color=color, label=f"Score: {score:.3f}")
                ax.axvline(score, color="white", linewidth=2)
                ax.set_xlim(0, 1)
                ax.set_yticks([])
                ax.set_xlabel("Failure Risk Score", color="white")
                ax.tick_params(colors="white")
                ax.set_title("Risk Gauge", color="white")
                for spine in ax.spines.values():
                    spine.set_edgecolor("#2d3148")
                st.pyplot(fig)
                plt.close()

                # Raw output block
                with st.expander("📋 Raw Output"):
                    st.code(
                        f"Server ID: {result['server_id']}\n"
                        f"Failure Risk Score: {score}\n"
                        f"Risk Level: {level}\n\n"
                        f"Potential Issue:\n{result['potential_issue']}"
                    )


# ════════════════════════════════════════════════
# TAB 2 — Batch CSV analysis
# ════════════════════════════════════════════════
with tab2:
    st.subheader("Upload a CSV Log File for Batch Analysis")
    st.markdown("Expected columns: `log_level`, `message` (plus optional metric columns).")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        df_upload = pd.read_csv(uploaded)
        st.write(f"Loaded {len(df_upload)} records.")
        st.dataframe(df_upload.head(10))

        if st.button("🔍 Run Batch Analysis", type="primary"):
            predictor = load_predictor()
            if predictor is None:
                st.error("Model not found.")
            else:
                with st.spinner("Analyzing batch..."):
                    results = predictor.predict_batch(df_upload)

                st.success("Analysis complete!")
                risk_counts = results["risk_level"].value_counts()

                col1, col2, col3 = st.columns(3)
                col1.metric("🔴 High Risk",   int(risk_counts.get("High",   0)))
                col2.metric("🟡 Medium Risk", int(risk_counts.get("Medium", 0)))
                col3.metric("🟢 Low Risk",    int(risk_counts.get("Low",    0)))

                st.dataframe(
                    results[["log_level", "message", "failure_risk_score", "risk_level", "potential_issue"]],
                    use_container_width=True,
                )

                csv = results.to_csv(index=False).encode()
                st.download_button("⬇️ Download Results", csv, "batch_results.csv", "text/csv")


# ════════════════════════════════════════════════
# TAB 3 — Live dashboard (simulated)
# ════════════════════════════════════════════════
with tab3:
    st.subheader("System Health Dashboard")

    # Simulate metric time series
    n = 50
    t = np.arange(n)
    np.random.seed(42)
    cpu_ts     = np.clip(50 + np.cumsum(np.random.randn(n) * 2), 0, 100)
    memory_ts  = np.clip(60 + np.cumsum(np.random.randn(n) * 1.5), 0, 100)
    disk_ts    = np.clip(40 + np.arange(n) * 0.3, 0, 100)
    latency_ts = np.clip(100 + np.cumsum(np.random.randn(n) * 10), 1, 1000)

    fig, axes = plt.subplots(2, 2, figsize=(12, 6), facecolor="#1e2130")
    metrics_data = [
        (cpu_ts,     "CPU Usage (%)",         "#4cc9f0"),
        (memory_ts,  "Memory Usage (%)",       "#f72585"),
        (disk_ts,    "Disk Usage (%)",          "#7209b7"),
        (latency_ts, "Network Latency (ms)",    "#fb8500"),
    ]
    for ax, (data, title, color) in zip(axes.flat, metrics_data):
        ax.set_facecolor("#252836")
        ax.plot(t, data, color=color, linewidth=1.5)
        ax.fill_between(t, data, alpha=0.2, color=color)
        ax.set_title(title, color="white", fontsize=10)
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2d3148")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Simulated log risk timeline
    st.markdown("### Recent Log Risk Scores")
    sample_scores = np.random.beta(2, 5, 30)
    sample_levels = ["High" if s > .65 else ("Medium" if s > .4 else "Low") for s in sample_scores]
    color_map = {"High": "#ff4b4b", "Medium": "#ffa500", "Low": "#00c851"}
    bar_colors = [color_map[l] for l in sample_levels]

    fig2, ax2 = plt.subplots(figsize=(12, 3), facecolor="#1e2130")
    ax2.set_facecolor("#252836")
    ax2.bar(range(30), sample_scores, color=bar_colors, width=0.8)
    ax2.axhline(0.65, color="#ff4b4b", linestyle="--", linewidth=1, label="High threshold")
    ax2.axhline(0.40, color="#ffa500", linestyle="--", linewidth=1, label="Medium threshold")
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("Recent Logs", color="white")
    ax2.set_ylabel("Risk Score", color="white")
    ax2.tick_params(colors="white")
    ax2.legend(facecolor="#1e2130", labelcolor="white")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#2d3148")
    st.pyplot(fig2)
    plt.close()

st.markdown("---")
st.caption("AI Log Failure Detection System • Powered by Scikit-Learn & Streamlit")