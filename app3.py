"""
Online Shopping Intention Analysis — Frontend / UI Layer Only
----------------------------------------------------------------
This file contains ONLY the Streamlit UI/UX. All machine learning
logic (model loading, preprocessing, prediction, evaluation) has been
intentionally removed and replaced with clearly marked integration
points so you can plug in your own `shopping_model.pkl` pipeline.

Look for the following markers throughout the file:
    # LOAD MY MODEL HERE
    # PREPROCESS INPUT HERE
    # RUN PREDICTION HERE
    # DISPLAY RESULTS HERE

Run with:  streamlit run app.py
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
@st.cache_resource
def load_model():
    return joblib.load("shopping_model.pkl")
# =====================================================================
# PAGE CONFIG
# =====================================================================
st.set_page_config(
    page_title="Online Shopping Intention Analysis",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed",
)
# ---------------------------------------------------------------------
# Column schema — kept so form fields / CSV validation stay in sync
# with whatever feature set your model expects. Edit if your model's
# feature set differs.
# ---------------------------------------------------------------------
CATEGORICAL_COLS = ["Month", "VisitorType", "Weekend"]
NUMERIC_COLS = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
    "OperatingSystems", "Browser", "Region", "TrafficType",
]
FEATURE_COLUMNS = NUMERIC_COLS + CATEGORICAL_COLS
REQUIRED_COLUMNS = FEATURE_COLUMNS.copy()

MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_TYPES = ["Returning_Visitor", "New_Visitor", "Other"]

# =====================================================================
# CUSTOM CSS  —  DARK THEME / PORTFOLIO STYLE
# =====================================================================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"]  {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: radial-gradient(circle at 10% 0%, #16192b 0%, #0b0d17 45%, #0a0b12 100%);
    color: #EAEAF0;
}

#MainMenu, footer, header {visibility: hidden;}

/* ---------- Titles ---------- */
.hero-title {
    text-align: center;
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #7F5AF0, #2CB67D, #00C2FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
    padding-top: 0.4rem;
}
.hero-subtitle {
    text-align: center;
    color: #A0A3B1;
    font-size: 1.1rem;
    font-weight: 400;
    max-width: 780px;
    margin: 0 auto 1.8rem auto;
    line-height: 1.6;
}

.section-title {
    font-size: 1.4rem;
    font-weight: 700;
    color: #EAEAF0;
    border-left: 5px solid #7F5AF0;
    padding-left: 12px;
    margin: 1.6rem 0 1rem 0;
}

/* ---------- Metric Cards ---------- */
.metric-card {
    background: linear-gradient(145deg, #171a2b, #12141f);
    border: 1px solid rgba(127, 90, 240, 0.25);
    border-radius: 18px;
    padding: 1.4rem 1rem;
    text-align: center;
    transition: all 0.3s ease;
    box-shadow: 0 4px 14px rgba(0,0,0,0.35);
}
.metric-card:hover {
    transform: translateY(-6px);
    border-color: #7F5AF0;
    box-shadow: 0 10px 25px rgba(127, 90, 240, 0.25);
}
.metric-value {
    font-size: 2.1rem;
    font-weight: 800;
    background: linear-gradient(90deg, #7F5AF0, #00C2FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.metric-label {
    color: #A0A3B1;
    font-size: 0.9rem;
    font-weight: 500;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    margin-top: 0.3rem;
}

/* ---------- Navigation Cards ---------- */
.nav-card {
    background: linear-gradient(160deg, #181c2f 0%, #10121c 100%);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 22px;
    padding: 2rem 1.8rem 1.2rem 1.8rem;
    min-height: 230px;
    transition: all 0.35s ease;
    box-shadow: 0 6px 20px rgba(0,0,0,0.4);
}
.nav-card:hover {
    transform: translateY(-8px) scale(1.01);
    border-color: #7F5AF0;
    box-shadow: 0 16px 40px rgba(127, 90, 240, 0.3);
}
.nav-card-icon {
    font-size: 2.4rem;
    margin-bottom: 0.4rem;
}
.nav-card-title {
    font-size: 1.35rem;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 0.5rem;
}
.nav-card-desc {
    color: #A0A3B1;
    font-size: 0.95rem;
    line-height: 1.55;
    min-height: 70px;
}

/* ---------- Buttons ---------- */
div.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #7F5AF0, #6246EA);
    color: white;
    font-weight: 600;
    border-radius: 12px;
    padding: 0.6rem 1rem;
    border: none;
    transition: all 0.25s ease;
    box-shadow: 0 4px 14px rgba(127, 90, 240, 0.35);
}
div.stButton > button:hover {
    background: linear-gradient(90deg, #6246EA, #2CB67D);
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(44, 182, 125, 0.35);
    color: white;
}

/* ---------- Prediction Badge ---------- */
.badge-buyer {
    background: linear-gradient(90deg, #2CB67D, #1a8f5a);
    color: white;
    padding: 0.9rem 1.4rem;
    border-radius: 14px;
    text-align: center;
    font-size: 1.4rem;
    font-weight: 800;
    box-shadow: 0 6px 20px rgba(44, 182, 125, 0.35);
}
.badge-nonbuyer {
    background: linear-gradient(90deg, #EF4565, #b3294a);
    color: white;
    padding: 0.9rem 1.4rem;
    border-radius: 14px;
    text-align: center;
    font-size: 1.4rem;
    font-weight: 800;
    box-shadow: 0 6px 20px rgba(239, 69, 101, 0.35);
}

/* ---------- Info / Panel Boxes ---------- */
.panel {
    background: linear-gradient(160deg, #161a2c 0%, #11131e 100%);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}

hr {
    border-color: rgba(255,255,255,0.08);
}

section[data-testid="stFileUploaderDropzone"] {
    background: #12141f;
    border: 1.5px dashed #7F5AF0 !important;
    border-radius: 14px;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =====================================================================
# SESSION STATE / NAVIGATION
# =====================================================================
if "page" not in st.session_state:
    st.session_state.page = "home"


def go_to(page_name: str):
    st.session_state.page = page_name


# =====================================================================
# PAGE: HOME
# =====================================================================
def home_page():
    st.markdown('<div class="hero-title">🛒 Online Shopping Intention Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero-subtitle">
        A Machine Learning powered dashboard that predicts <b>customer purchase intent</b>
        from real-time browsing behaviour. Powered by a pre-trained <b>XGBoost</b> classification
        model, the system analyzes visitor activity — page engagement, session duration, bounce &amp;
        exit rates, and traffic patterns — to identify potential buyers before they leave the site,
        enabling smarter, data-driven marketing decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- Model performance cards ----------------
    # NOTE: These are static display values. Replace with your model's
    # actual evaluation metrics if desired.
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="metric-card"><div class="metric-value">88%</div>'
            '<div class="metric-label">Accuracy</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="metric-card"><div class="metric-value">76%</div>'
            '<div class="metric-label">Buyer Recall</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="metric-card"><div class="metric-value">XGBoost</div>'
            '<div class="metric-label">Model</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Choose a Workflow</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown(
            """
            <div class="nav-card">
                <div class="nav-card-icon">🎯</div>
                <div class="nav-card-title">Manual Input</div>
                <div class="nav-card-desc">
                    Enter visitor browsing behaviour manually and receive an
                    instant purchase prediction with probability score.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Start Prediction", key="btn_manual"):
            go_to("manual")
            st.rerun()

    with col2:
        st.markdown(
            """
            <div class="nav-card">
                <div class="nav-card-icon">📊</div>
                <div class="nav-card-title">Upload Dataset</div>
                <div class="nav-card-desc">
                    Upload a CSV dataset and analyze multiple visitors at once
                    using batch prediction across your entire traffic log.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Analyze Dataset", key="btn_dataset"):
            go_to("dataset")
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    c = st.columns([1, 1, 1])
    with c[1]:
        if st.button("📈 View Model Insights", key="btn_insights"):
            go_to("insights")
            st.rerun()


# =====================================================================
# PAGE: MANUAL INPUT
# =====================================================================
def manual_input_page():
    top_l, top_r = st.columns([5, 1])
    with top_l:
        st.markdown('<div class="section-title">🎯 Manual Purchase Prediction</div>', unsafe_allow_html=True)
    with top_r:
        if st.button("⬅ Home", key="back_home_manual"):
            go_to("home")
            st.rerun()

    st.write("Fill in the visitor's session details below to generate an instant prediction.")

    with st.form("manual_input_form"):
        st.markdown('<div class="panel"><b>🖱️ Visitor Activity</b></div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            administrative = st.number_input("Administrative (pages)", 0, 30, 2)
            administrative_duration = st.number_input("Administrative Duration (sec)", 0.0, 5000.0, 80.0)
        with c2:
            informational = st.number_input("Informational (pages)", 0, 30, 0)
            informational_duration = st.number_input("Informational Duration (sec)", 0.0, 5000.0, 20.0)
        with c3:
            product_related = st.number_input("Product Related (pages)", 0, 700, 30)
            product_related_duration = st.number_input("Product Related Duration (sec)", 0.0, 30000.0, 1200.0)

        st.markdown('<div class="panel"><b>📈 Engagement Metrics</b></div>', unsafe_allow_html=True)
        c4, c5, c6, c7 = st.columns(4)
        with c4:
            bounce_rates = st.slider("Bounce Rate", 0.0, 1.0, 0.02, 0.01)
        with c5:
            exit_rates = st.slider("Exit Rate", 0.0, 1.0, 0.04, 0.01)
        with c6:
            page_values = st.number_input("Page Values", 0.0, 400.0, 5.0)
        with c7:
            special_day = st.select_slider("Special Day Closeness", options=[0, 0.2, 0.4, 0.6, 0.8, 1.0], value=0.0)

        st.markdown('<div class="panel"><b>💻 Visitor Information</b></div>', unsafe_allow_html=True)
        c8, c9, c10, c11 = st.columns(4)
        with c8:
            operating_systems = st.selectbox("Operating System", list(range(1, 9)))
            weekend = st.selectbox("Weekend Session?", [False, True])
        with c9:
            browser = st.selectbox("Browser", list(range(1, 14)))
            visitor_type = st.selectbox("Visitor Type", VISITOR_TYPES)
        with c10:
            region = st.selectbox("Region", list(range(1, 10)))
            month = st.selectbox("Month", MONTHS, index=2)
        with c11:
            traffic_type = st.selectbox("Traffic Type", list(range(1, 21)))

        submitted = st.form_submit_button("🔮 Predict Purchase Intention")

    if submitted:
        # Collect the raw form input into a single-row DataFrame that
        # matches FEATURE_COLUMNS. This is what your pipeline should
        # consume downstream.
        input_row = pd.DataFrame([{
            "Administrative": administrative,
            "Administrative_Duration": administrative_duration,
            "Informational": informational,
            "Informational_Duration": informational_duration,
            "ProductRelated": product_related,
            "ProductRelated_Duration": product_related_duration,
            "BounceRates": bounce_rates,
            "ExitRates": exit_rates,
            "PageValues": page_values,
            "SpecialDay": special_day,
            "OperatingSystems": operating_systems,
            "Browser": browser,
            "Region": region,
            "TrafficType": traffic_type,
            "Month": month,
            "VisitorType": visitor_type,
            "Weekend": weekend,
        }])

        with st.spinner("Running model inference..."):
            # -----------------------------------------------------------
            # LOAD MY MODEL HERE
            # e.g. model = pickle.load(open("shopping_model.pkl", "rb"))
            # -----------------------------------------------------------
            bundle = load_model()

            model = bundle["model"]
            encoders = bundle["encoders"]
            feature_columns = bundle["feature_columns"]

            # -----------------------------------------------------------
            # PREPROCESS INPUT HERE
            # e.g. encode categoricals, scale numerics, reorder columns
            # to match what shopping_model.pkl expects: input_row -> X
            # -----------------------------------------------------------
            input_df = pd.DataFrame([{
                "Administrative": administrative,
                "Administrative_Duration": administrative_duration,
                "Informational": informational,
                "Informational_Duration": informational_duration,
                "ProductRelated": product_related,
                "ProductRelated_Duration": product_related_duration,
                "BounceRates": bounce_rates,
                "ExitRates": exit_rates,
                "PageValues": page_values,
                "SpecialDay": special_day,
                "OperatingSystems": operating_systems,
                "Browser": browser,
                "Region": region,
                "TrafficType": traffic_type,
                "Month": month,
                "VisitorType": visitor_type,
                "Weekend": weekend
            }])
            input_df["Month"] = encoders["Month"].transform(input_df["Month"])

            input_df["VisitorType"] = encoders["VisitorType"].transform(
                input_df["VisitorType"]
            )

            input_df["Weekend"] = input_df["Weekend"].astype(str)
            input_df["Weekend"] = encoders["Weekend"].transform(
                input_df["Weekend"]
            )
            input_df = input_df[feature_columns]
            # -----------------------------------------------------------
            # RUN PREDICTION HERE
            # e.g. proba = model.predict_proba(X)[0][1]
            #      prediction = int(proba >= 0.5)
            # -----------------------------------------------------------
            proba = model.predict_proba(input_df)[0][1]
            prediction = int(proba >= 0.5)

            # Placeholder values so the UI renders — replace with the
            # real outputs from your model.

        # -----------------------------------------------------------
        # DISPLAY RESULTS HERE
        # -----------------------------------------------------------
        st.success("Prediction complete ✅")
        st.markdown("<br>", unsafe_allow_html=True)

        r1, r2 = st.columns([1, 1])
        with r1:
            if prediction == 1:
                st.markdown('<div class="badge-buyer">✅ Likely Buyer</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="badge-nonbuyer">❌ Unlikely Buyer</div>', unsafe_allow_html=True)
        with r2:
            confidence = proba if prediction == 1 else (1 - proba)
            st.markdown(
                f"""
                <div class="panel">
                    <b>Purchase Probability:</b> {proba*100:.2f}%<br>
                    <b>Confidence Score:</b> {confidence*100:.2f}%
                </div>
                """,
                unsafe_allow_html=True,
            )

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=proba * 100,
            title={"text": "Purchase Probability (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#7F5AF0"},
                "steps": [
                    {"range": [0, 40], "color": "#2a1626"},
                    {"range": [40, 70], "color": "#2a2416"},
                    {"range": [70, 100], "color": "#16291c"},
                ],
                "threshold": {
                    "line": {"color": "#EAEAF0", "width": 3},
                    "thickness": 0.8,
                    "value": 50,
                },
            },
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "#EAEAF0"},
            height=320,
            margin=dict(l=30, r=30, t=60, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)


# =====================================================================
# PAGE: DATASET ANALYSIS
# =====================================================================
def dataset_analysis_page():
    top_l, top_r = st.columns([5, 1])
    with top_l:
        st.markdown('<div class="section-title">📊 Batch Dataset Analysis</div>', unsafe_allow_html=True)
    with top_r:
        if st.button("⬅ Home", key="back_home_dataset"):
            go_to("home")
            st.rerun()

    st.write("Upload a CSV file containing visitor sessions to run batch predictions.")

    uploaded_file = st.file_uploader("📁 Upload CSV Dataset", type=["csv"])

    if uploaded_file is None:
        st.info("Waiting for a CSV upload. Required columns:\n\n" + ", ".join(REQUIRED_COLUMNS))
        return

    try:
        with st.spinner("Reading dataset..."):
            df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"❌ Could not read the file: {e}")
        return

    st.markdown('<div class="section-title">🔍 Dataset Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(10), use_container_width=True)
    st.caption(f"Dataset dimensions: **{df.shape[0]} rows × {df.shape[1]} columns**")

    # ---------------- Validation ----------------
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        st.error(f"❌ Missing required columns: {', '.join(missing_cols)}")
        st.stop()
    else:
        st.success("✅ Dataset validated — all required columns are present.")

    if st.button("🚀 Run Batch Prediction"):
        with st.spinner("Generating predictions for all visitors..."):

        # Load bundle
            bundle = load_model()

            model = bundle["model"]
            encoders = bundle["encoders"]
            feature_columns = bundle["feature_columns"]

            # Use already uploaded dataframe
            X = df.copy()

            # Encode categorical columns exactly as during training
            X["Month"] = encoders["Month"].transform(X["Month"])
            X["VisitorType"] = encoders["VisitorType"].transform(X["VisitorType"])

            X["Weekend"] = X["Weekend"].astype(str)
            X["Weekend"] = encoders["Weekend"].transform(X["Weekend"])

            # Keep only training columns in correct order
            X = X[feature_columns]

            # Predictions
            proba = model.predict_proba(X)[:, 1]
            pred = (proba >= 0.5).astype(int)

            # Results dataframe
            results = df.copy()
            results["Purchase_Probability"] = np.round(proba * 100, 2)
            results["Prediction"] = np.where(
                pred == 1,
                "Likely Buyer",
                "Unlikely Buyer"
            )

            st.session_state["batch_results"] = results

        st.success("✅ Batch prediction completed successfully!")

    if "batch_results" in st.session_state:
        results = st.session_state["batch_results"]

        total = len(results)
        buyers = int((results["Prediction"] == "Likely Buyer").sum())
        non_buyers = total - buyers
        conv_rate = (buyers / total * 100) if total else 0

        st.markdown('<div class="section-title">📈 Analytics Dashboard</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{total}</div>'
                        f'<div class="metric-label">Total Visitors</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{buyers}</div>'
                        f'<div class="metric-label">Predicted Buyers</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{non_buyers}</div>'
                        f'<div class="metric-label">Predicted Non-Buyers</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{conv_rate:.1f}%</div>'
                        f'<div class="metric-label">Conversion Rate</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ---------------- Visualizations ----------------
        plot_theme = dict(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#EAEAF0"},
        )

        v1, v2 = st.columns(2)
        with v1:
            pie_df = results["Prediction"].value_counts().reset_index()
            pie_df.columns = ["Prediction", "Count"]
            fig_pie = px.pie(
                pie_df, names="Prediction", values="Count",
                title="Buyer vs Non-Buyer Distribution",
                color="Prediction",
                color_discrete_map={"Likely Buyer": "#2CB67D", "Unlikely Buyer": "#EF4565"},
                hole=0.45,
            )
            fig_pie.update_layout(**plot_theme)
            st.plotly_chart(fig_pie, use_container_width=True)

        with v2:
            bins = pd.cut(results["Purchase_Probability"], bins=[0, 20, 40, 60, 80, 100])
            bar_df = bins.value_counts().sort_index().reset_index()
            bar_df.columns = ["Probability_Range", "Count"]
            bar_df["Probability_Range"] = bar_df["Probability_Range"].astype(str)
            fig_bar = px.bar(
                bar_df, x="Probability_Range", y="Count",
                title="Purchase Probability Distribution",
                color="Count", color_continuous_scale="Purples",
            )
            fig_bar.update_layout(**plot_theme)
            st.plotly_chart(fig_bar, use_container_width=True)

        v3, v4 = st.columns(2)
        with v3:
            if "Month" in results.columns:
                month_df = results["Month"].value_counts().reset_index()
                month_df.columns = ["Month", "Visitors"]
                fig_month = px.bar(
                    month_df, x="Month", y="Visitors",
                    title="Monthly Visitor Distribution",
                    color="Visitors", color_continuous_scale="Teal",
                )
                fig_month.update_layout(**plot_theme)
                st.plotly_chart(fig_month, use_container_width=True)
            else:
                st.info("No 'Month' column available for monthly distribution.")

        with v4:
            # -----------------------------------------------------------
            # Feature importance chart — plug in your model's real
            # feature_importances_ (or SHAP values, coefficients, etc.)
            # here. Placeholder data shown below so the layout renders.
            # -----------------------------------------------------------
            placeholder_importance = pd.DataFrame({
                "Feature": FEATURE_COLUMNS,
                "Importance": np.zeros(len(FEATURE_COLUMNS)),
            })
            fig_imp = px.bar(
                placeholder_importance, x="Importance", y="Feature",
                orientation="h", title="Feature Importance (placeholder)",
                color="Importance", color_continuous_scale="Purples",
            )
            fig_imp.update_layout(**plot_theme, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_imp, use_container_width=True)

        # ---------------- Download ----------------
        st.markdown('<div class="section-title">⬇️ Download Results</div>', unsafe_allow_html=True)
        csv_bytes = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Predictions as CSV",
            data=csv_bytes,
            file_name="purchase_predictions.csv",
            mime="text/csv",
        )
        st.dataframe(results.head(20), use_container_width=True)


# =====================================================================
# PAGE: MODEL INSIGHTS (static project-information page)
# =====================================================================
def model_insights_page():
    top_l, top_r = st.columns([5, 1])
    with top_l:
        st.markdown('<div class="section-title">🧠 Model Insights</div>', unsafe_allow_html=True)
    with top_r:
        if st.button("⬅ Home", key="back_home_insights"):
            go_to("home")
            st.rerun()

    st.markdown(
        """
        <div class="panel">
        This page describes the Machine Learning model powering this application.
        Once <code>shopping_model.pkl</code> is connected, replace this static content
        with live metrics (accuracy, precision, recall, F1, confusion matrix, and
        feature importance) computed from your model's evaluation results.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">📌 Project Overview</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="panel">
        <b>Online Shopping Intention Analysis</b> is a Machine Learning system that predicts
        whether a website visitor is likely to complete a purchase, based on their browsing
        behaviour during a session. The model considers signals such as pages visited,
        time spent per page category, bounce/exit rates, page values, and traffic source
        to estimate purchase intent — enabling e-commerce teams to identify high-value
        visitors in real time and act on that insight (e.g. targeted offers, retargeting,
        or UX interventions).
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">⚙️ Model Details</div>', unsafe_allow_html=True)
    d1, d2, d3 = st.columns(3)
    with d1:
        st.markdown(
            '<div class="metric-card"><div class="metric-value">XGBoost</div>'
            '<div class="metric-label">Algorithm</div></div>',
            unsafe_allow_html=True,
        )
    with d2:
        st.markdown(
            '<div class="metric-card"><div class="metric-value">17</div>'
            '<div class="metric-label">Input Features</div></div>',
            unsafe_allow_html=True,
        )
    with d3:
        st.markdown(
            '<div class="metric-card"><div class="metric-value">Binary</div>'
            '<div class="metric-label">Classification Task</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">🧾 Feature Set</div>', unsafe_allow_html=True)
    feat_col1, feat_col2, feat_col3 = st.columns(3)
    with feat_col1:
        st.markdown(
            """
            <div class="panel">
            <b>Visitor Activity</b><br>
            Administrative, Administrative_Duration,<br>
            Informational, Informational_Duration,<br>
            ProductRelated, ProductRelated_Duration
            </div>
            """,
            unsafe_allow_html=True,
        )
    with feat_col2:
        st.markdown(
            """
            <div class="panel">
            <b>Engagement Metrics</b><br>
            BounceRates, ExitRates,<br>
            PageValues, SpecialDay
            </div>
            """,
            unsafe_allow_html=True,
        )
    with feat_col3:
        st.markdown(
            """
            <div class="panel">
            <b>Visitor Information</b><br>
            OperatingSystems, Browser, Region,<br>
            TrafficType, Weekend, VisitorType, Month
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">📈 Evaluation Metrics</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="panel">
        Live accuracy, precision, recall, F1 score, and confusion matrix will be
        displayed here once connected to <code>shopping_model.pkl</code>'s evaluation
        results.
        <br><br>
        <i>Integration point:</i>
        <pre style="color:#A0A3B1;">
# LOAD MY MODEL HERE
# RUN EVALUATION HERE (using a held-out test set)
# DISPLAY RESULTS HERE (metrics + confusion matrix)
        </pre>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">🏆 Feature Importance</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="panel">
        Feature importance ranking (from <code>model.feature_importances_</code> or SHAP
        values) will be displayed here once connected to your trained model.
        </div>
        """,
        unsafe_allow_html=True,
    )


# =====================================================================
# ROUTER
# =====================================================================
def main():
    page = st.session_state.page
    if page == "home":
        home_page()
    elif page == "manual":
        manual_input_page()
    elif page == "dataset":
        dataset_analysis_page()
    elif page == "insights":
        model_insights_page()
    else:
        home_page()


if __name__ == "__main__":
    main()