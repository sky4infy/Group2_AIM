"""
Streamlit web interface for AI-Based Optimization of Injection Molding.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from optimize import find_optimal_settings
from predict import load_saved_models, predict_part_quality
from preprocessing import (
    DEFECT_COLS,
    DEFECT_NAMES,
    INPUT_COLS,
    PARAM_LIMITS,
    read_molding_data,
)

st.set_page_config(
    page_title="AI Injection Molding Optimizer",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .risk-badge {
        padding: 0.35rem 0.75rem;
        border-radius: 0.4rem;
        font-weight: 600;
        display: inline-block;
        font-size: 0.9rem;
    }
    .risk-low { background-color: #d1fae5; color: #065f46; border: 1px solid #34d399; }
    .risk-moderate { background-color: #fef3c7; color: #92400e; border: 1px solid #fbbf24; }
    .risk-high { background-color: #fee2e2; color: #991b1b; border: 1px solid #f87171; }
    .disclaimer-box {
        background-color: #f8fafc;
        border-left: 4px solid #3b82f6;
        padding: 0.75rem 1rem;
        border-radius: 0.25rem;
        font-size: 0.9rem;
        color: #334155;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def cached_dataset():
    return read_molding_data()


@st.cache_resource
def cached_models():
    return load_saved_models()


def make_badge(level):
    cls = {
        "Low": "risk-low",
        "Moderate": "risk-moderate",
        "High": "risk-high",
    }.get(level, "risk-moderate")
    return f'<span class="risk-badge {cls}">{level} Risk</span>'


def show_dashboard(molding_df):
    st.title("🏭 AI-Based Optimization of Injection Molding")
    st.caption("B.Tech Course Project (AI in Manufacturing) • Defect Prediction & Optimization")

    st.markdown(
        """
        <div class="disclaimer-box">
        <b>Prototype Notice:</b> This application uses a physically informed synthetic
        demonstration dataset and trained machine learning classifiers for educational
        decision-support. Recommendations must not be treated as validated industrial
        operating settings.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    n_runs = len(molding_df)
    any_def_pct = (
        (molding_df["warping"] == 1)
        | (molding_df["shrinkage"] == 1)
        | (molding_df["incomplete_filling"] == 1)
    ).mean() * 100.0
    clean_pct = 100.0 - any_def_pct

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Simulation Runs", f"{n_runs:,}")
    c2.metric("Defect-Free Rate", f"{clean_pct:.1f}%")
    c3.metric("Warping Rate", f"{molding_df['warping'].mean() * 100:.1f}%")
    c4.metric("Shrinkage Rate", f"{molding_df['shrinkage'].mean() * 100:.1f}%")
    c5.metric("Incomplete Filling", f"{molding_df['incomplete_filling'].mean() * 100:.1f}%")

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("Defect Occurrence Overview")
        rates_df = pd.DataFrame(
            {
                "Defect Type": [DEFECT_NAMES[d] for d in DEFECT_COLS],
                "Defect Count": [int(molding_df[d].sum()) for d in DEFECT_COLS],
                "Rate (%)": [round(molding_df[d].mean() * 100, 1) for d in DEFECT_COLS],
            }
        )
        fig = px.bar(
            rates_df,
            x="Defect Type",
            y="Rate (%)",
            text="Rate (%)",
            color="Defect Type",
            color_discrete_sequence=["#2563eb", "#0d9488", "#d97706"],
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(showlegend=False, yaxis_range=[0, 50], height=360, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Operating Parameter Ranges")
        rows = []
        for col in INPUT_COLS:
            meta = PARAM_LIMITS[col]
            rows.append(
                {
                    "Parameter": meta["label"],
                    "Min": round(float(molding_df[col].min()), 2),
                    "Mean": round(float(molding_df[col].mean()), 2),
                    "Max": round(float(molding_df[col].max()), 2),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("Preview Simulation Dataset (First 15 Rows)"):
        st.dataframe(molding_df.head(15), use_container_width=True, hide_index=True)


def show_prediction(bundle):
    st.title("🔍 Defect Prediction")
    st.write("Enter the five injection molding parameters to predict defect probabilities and part quality.")

    defaults = st.session_state.get(
        "saved_inputs",
        {col: float(PARAM_LIMITS[col]["default"]) for col in INPUT_COLS},
    )

    with st.form("pred_form"):
        c1, c2 = st.columns(2)
        inputs = {}
        for i, col in enumerate(INPUT_COLS):
            meta = PARAM_LIMITS[col]
            with (c1 if i % 2 == 0 else c2):
                inputs[col] = st.number_input(
                    label=str(meta["label"]),
                    min_value=float(meta["min"]),
                    max_value=float(meta["max"]),
                    value=float(defaults[col]),
                    step=float(meta["step"]),
                    help=f"Allowed range: {meta['min']} to {meta['max']} {meta['unit']}",
                )
        go_btn = st.form_submit_button("Predict Defect Risks", type="primary")

    if go_btn:
        try:
            out = predict_part_quality(inputs, bundle=bundle)
            st.session_state["saved_inputs"] = out["parameters"]
            st.session_state["saved_pred"] = out
        except ValueError as err:
            st.error(f"Input validation error: {err}")
            return
        except Exception as err:
            st.error(f"Prediction failed: {err}")
            return

    if "saved_pred" in st.session_state:
        out = st.session_state["saved_pred"]
        st.divider()

        q1, q2 = st.columns([2, 1])
        with q1:
            qual = out["overall_quality"]
            if "Good" in qual:
                st.success(f"**Overall Quality Classification:** {qual}")
            elif "Moderate" in qual:
                st.warning(f"**Overall Quality Classification:** {qual}")
            else:
                st.error(f"**Overall Quality Classification:** {qual}")
        with q2:
            st.metric("Combined Defect Risk", f"{out['combined_risk'] * 100:.1f}%")

        st.subheader("Individual Defect Probabilities")
        cols = st.columns(3)
        for i, defect in enumerate(DEFECT_COLS):
            d_info = out["defects"][defect]
            with cols[i]:
                st.metric(
                    label=f"{d_info['label']} ({d_info['model_used']})",
                    value=f"{d_info['probability'] * 100:.1f}%",
                )
                st.markdown(make_badge(d_info["risk_level"]), unsafe_allow_html=True)

        bar_df = pd.DataFrame(
            {
                "Defect": [out["defects"][d]["label"] for d in DEFECT_COLS],
                "Probability (%)": [round(out["defects"][d]["probability"] * 100, 2) for d in DEFECT_COLS],
                "Risk Level": [out["defects"][d]["risk_level"] for d in DEFECT_COLS],
            }
        )
        fig = px.bar(
            bar_df,
            x="Defect",
            y="Probability (%)",
            color="Risk Level",
            text="Probability (%)",
            color_discrete_map={"Low": "#10b981", "Moderate": "#f59e0b", "High": "#ef4444"},
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(yaxis_range=[0, 105], height=340, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)


def show_optimization(bundle):
    st.title("⚙️ Parameter Optimization")
    st.write(
        "Uses SciPy bounded optimization (`differential_evolution`) within operating "
        "constraints to minimize the predicted combined defect risk."
    )

    defaults = st.session_state.get(
        "saved_inputs",
        {col: float(PARAM_LIMITS[col]["default"]) for col in INPUT_COLS},
    )

    with st.form("opt_form"):
        st.subheader("Starting Manufacturing Parameters")
        c1, c2 = st.columns(2)
        start_vals = {}
        for i, col in enumerate(INPUT_COLS):
            meta = PARAM_LIMITS[col]
            with (c1 if i % 2 == 0 else c2):
                start_vals[col] = st.number_input(
                    label=str(meta["label"]),
                    min_value=float(meta["min"]),
                    max_value=float(meta["max"]),
                    value=float(defaults[col]),
                    step=float(meta["step"]),
                    key=f"opt_{col}",
                )
        run_btn = st.form_submit_button("Optimize Parameters", type="primary")

    if run_btn:
        try:
            with st.spinner("Running bounded SciPy optimization..."):
                opt_out = find_optimal_settings(start_vals, bundle=bundle)
            st.session_state["saved_opt"] = opt_out
        except ValueError as err:
            st.error(f"Input validation error: {err}")
            return
        except Exception as err:
            st.error(f"Optimization failed: {err}")
            return

    if "saved_opt" in st.session_state:
        opt_out = st.session_state["saved_opt"]
        before = opt_out["before"]
        after = opt_out["after"]

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Combined Risk (Before)", f"{before['combined_risk'] * 100:.1f}%")
        m2.metric(
            "Combined Risk (After)",
            f"{after['combined_risk'] * 100:.1f}%",
            delta=f"{-opt_out['risk_reduction_abs'] * 100:.1f}%",
            delta_color="inverse",
        )
        m3.metric("Relative Risk Reduction", f"{opt_out['risk_reduction_pct']:.1f}%")

        st.write(f"**Quality Before:** {before['overall_quality']}  →  **Quality After:** {after['overall_quality']}")

        st.subheader("Original vs. Optimized Parameters")
        table_rows = []
        for col in INPUT_COLS:
            meta = PARAM_LIMITS[col]
            v0 = opt_out["original_parameters"][col]
            v1 = opt_out["optimized_parameters"][col]
            table_rows.append(
                {
                    "Parameter": meta["label"],
                    "Operating Bounds": f"[{meta['min']}, {meta['max']}] {meta['unit']}",
                    "Original": round(v0, 2),
                    "Optimized": round(v1, 2),
                    "Change": round(v1 - v0, 2),
                }
            )
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        st.subheader("Defect Probability Comparison (Before vs. After)")
        comp_rows = []
        for defect in DEFECT_COLS:
            name = DEFECT_NAMES[defect]
            comp_rows.append({"Defect": name, "Stage": "Before Optimization", "Probability (%)": round(before["defects"][defect]["probability"] * 100, 2)})
            comp_rows.append({"Defect": name, "Stage": "After Optimization", "Probability (%)": round(after["defects"][defect]["probability"] * 100, 2)})
        fig = px.bar(
            pd.DataFrame(comp_rows),
            x="Defect",
            y="Probability (%)",
            color="Stage",
            barmode="group",
            text="Probability (%)",
            color_discrete_map={"Before Optimization": "#94a3b8", "After Optimization": "#2563eb"},
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(yaxis_range=[0, 105], height=360, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

        st.info(
            "Note: Recommended settings are generated by optimizing over trained ML surrogate "
            "models on a synthetic dataset and are for educational decision-support only."
        )


def show_evaluation(eval_summary):
    st.title("📊 Model Evaluation")
    if not eval_summary or "targets" not in eval_summary:
        st.warning("Evaluation results not found. Run `python train.py` first.")
        return

    st.write(
        f"Models were trained on an 80/20 stratified split of "
        f"**{eval_summary.get('dataset_rows', 0):,}** simulation records without data leakage."
    )

    rows = []
    for defect in DEFECT_COLS:
        t_info = eval_summary["targets"][defect]
        for algo, metrics in t_info["models"].items():
            rows.append(
                {
                    "Defect": t_info["label"],
                    "Algorithm": algo,
                    "Selected": "✅ Yes" if algo == t_info["selected_model"] else "No",
                    "Accuracy": metrics["accuracy"],
                    "Precision": metrics["precision"],
                    "Recall": metrics["recall"],
                    "F1-Score": metrics["f1_score"],
                }
            )
    summary_df = pd.DataFrame(rows)
    st.subheader("Model Comparison Summary")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    fig_f1 = px.bar(
        summary_df,
        x="Defect",
        y="F1-Score",
        color="Algorithm",
        barmode="group",
        text="F1-Score",
        color_discrete_map={"Random Forest": "#0d9488", "XGBoost": "#2563eb"},
    )
    fig_f1.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig_f1.update_layout(yaxis_range=[0, 1.05], height=340, margin=dict(t=20, b=20))
    st.plotly_chart(fig_f1, use_container_width=True)

    st.divider()
    chosen = st.selectbox(
        "Inspect Detailed Metrics & Feature Importance for:",
        options=DEFECT_COLS,
        format_func=lambda d: DEFECT_NAMES[d],
    )

    t_data = eval_summary["targets"][chosen]
    st.write(f"**Selected Production Model:** {t_data['selected_model']}")

    c1, c2 = st.columns(2)
    for i, algo in enumerate(["Random Forest", "XGBoost"]):
        m_data = t_data["models"][algo]
        with (c1 if i == 0 else c2):
            st.subheader(f"{algo} — Confusion Matrix")
            cm = m_data["confusion_matrix"]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Predicted 0 (No Defect)", "Predicted 1 (Defect)"],
                    y=["Actual 0 (No Defect)", "Actual 1 (Defect)"],
                    text=cm,
                    texttemplate="%{text}",
                    colorscale="Blues",
                    showscale=False,
                )
            )
            fig_cm.update_layout(height=300, margin=dict(t=20, b=20, l=20, r=20), yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_cm, use_container_width=True)

            st.subheader(f"{algo} — Feature Importance")
            imp = m_data.get("feature_importance", {})
            imp_df = pd.DataFrame(
                {
                    "Feature": [PARAM_LIMITS[f]["label"] for f in imp.keys()],
                    "Importance": list(imp.values()),
                }
            ).sort_values("Importance", ascending=True)
            fig_imp = px.bar(
                imp_df,
                x="Importance",
                y="Feature",
                orientation="h",
                color_discrete_sequence=["#2563eb" if algo == "XGBoost" else "#0d9488"],
            )
            fig_imp.update_layout(height=280, margin=dict(t=10, b=20, l=10, r=20))
            st.plotly_chart(fig_imp, use_container_width=True)


def show_about():
    st.title("ℹ️ About Project")
    st.subheader("1. Problem Statement")
    st.write(
        "Injection molding part quality depends on process parameters such as melt temperature, "
        "mold temperature, injection pressure, injection speed, and cooling time. Poor settings "
        "can cause warping, shrinkage, and incomplete filling."
    )
    st.subheader("2. Objectives")
    st.markdown(
        """
        - Predict the probability of **Warping**, **Shrinkage**, and **Incomplete Filling** from five process parameters.
        - Compare **Random Forest** and **XGBoost** classifiers using Accuracy, Precision, Recall, F1-score, and confusion matrices.
        - Recommend improved operating parameters within documented bounds using **SciPy** optimization.
        """
    )
    st.subheader("3. Methodology & Dataset")
    st.markdown(
        """
        - **Dataset:** Synthetic demonstration dataset (`dataset/injection_molding.csv`, 2,000 rows) generated using physically informed relationships.
        - **Preprocessing:** Stratified 80/20 train-test split per target with `StandardScaler` fit strictly on the training split.
        - **Modeling:** Separate binary classifiers trained per defect (`train.py`), selecting the higher-F1 model.
        - **Optimization:** Bounded search (`scipy.optimize.differential_evolution`) minimizing combined defect risk within operating bounds.
        """
    )
    st.subheader("4. Technologies Used")
    st.markdown("Python, Streamlit, Pandas, NumPy, Scikit-learn, XGBoost, Plotly, SciPy, Joblib.")
    st.subheader("5. Limitations & Disclaimer")
    st.warning(
        "This project is a B.Tech course prototype built on synthetic data for educational decision-support. "
        "Recommendations must not be used as validated industrial operating settings."
    )


def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Dashboard", "Prediction", "Optimization", "Model Evaluation", "About Project"],
    )
    st.sidebar.divider()
    st.sidebar.caption("AI-Based Injection Molding Optimizer\nAI in Manufacturing Project")

    try:
        molding_df = cached_dataset()
    except Exception as err:
        st.error(f"Failed to load dataset: {err}")
        return

    try:
        bundle = cached_models()
        _, _, eval_summary = bundle
    except FileNotFoundError as err:
        st.error(str(err))
        st.info("Run `python train.py` in the project directory, then refresh this page.")
        if page == "Dashboard":
            show_dashboard(molding_df)
        elif page == "About Project":
            show_about()
        return

    if page == "Dashboard":
        show_dashboard(molding_df)
    elif page == "Prediction":
        show_prediction(bundle)
    elif page == "Optimization":
        show_optimization(bundle)
    elif page == "Model Evaluation":
        show_evaluation(eval_summary)
    elif page == "About Project":
        show_about()


if __name__ == "__main__":
    main()
