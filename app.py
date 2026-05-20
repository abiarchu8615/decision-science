import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Hybrid AI MLOps + Decision Science Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Hybrid AI MLOps + Decision Science Dashboard")
st.caption("Converted Streamlit starter app from your Jupyter notebook.")

OUTPUT_DIR = Path("mlops_outputs")
DECISION_DIR = OUTPUT_DIR / "decision_science"

st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Choose section",
    [
        "Overview",
        "Upload / Input Data",
        "Decision Science",
        "Transportation Optimization",
        "Inventory Optimization",
        "Notebook Export"
    ]
)

def read_csv_if_exists(path):
    path = Path(path)
    if path.exists():
        return pd.read_csv(path)
    return None

if page == "Overview":
    st.subheader("Project Overview")
    st.write(
        """
        This app is a Streamlit shell for your Hybrid AI, MLOps, and Decision Science notebook.
        Move reusable notebook logic into functions, then call those functions from this app.
        """
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("MLOps Pipeline", "Ready")
    col2.metric("Decision Science", "Ready")
    col3.metric("Streamlit App", "Starter")

elif page == "Upload / Input Data":
    st.subheader("Upload Dataset")
    uploaded = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])

    if uploaded:
        if uploaded.name.endswith(".csv"):
            df = pd.read_csv(uploaded)
        else:
            df = pd.read_excel(uploaded)

        st.success(f"Loaded {uploaded.name}")
        st.dataframe(df, use_container_width=True)
        st.write("Shape:", df.shape)

elif page == "Decision Science":
    st.subheader("Decision Science Outputs")

    st.info(
        "Place output CSV files from your notebook inside mlops_outputs/decision_science, "
        "then load and visualize them here."
    )

    decision_files = list(DECISION_DIR.glob("*.csv")) if DECISION_DIR.exists() else []
    if decision_files:
        selected = st.selectbox("Choose output file", decision_files, format_func=lambda p: p.name)
        df = pd.read_csv(selected)
        st.dataframe(df, use_container_width=True)

        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if numeric_cols:
            y_col = st.selectbox("Numeric column to chart", numeric_cols)
            fig = px.histogram(df, x=y_col, title=f"Distribution of {y_col}")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No decision-science CSV outputs found yet.")

elif page == "Transportation Optimization":
    st.subheader("Transportation Optimization")
    st.write("Add your linear-programming transportation model function here.")

    sources = st.number_input("Number of sources", min_value=1, value=3)
    destinations = st.number_input("Number of destinations", min_value=1, value=4)
    st.write(f"Model setup: {sources} sources → {destinations} destinations")

elif page == "Inventory Optimization":
    st.subheader("Inventory Optimization")

    demand = st.number_input("Annual demand", min_value=1.0, value=12000.0)
    order_cost = st.number_input("Order cost", min_value=1.0, value=100.0)
    holding_cost = st.number_input("Holding cost per unit", min_value=0.01, value=2.0)

    eoq = np.sqrt((2 * demand * order_cost) / holding_cost)
    st.metric("EOQ", f"{eoq:,.2f}")

elif page == "Notebook Export":
    st.subheader("Exported Notebook Code")
    st.write(
        "The original notebook code has been exported to `notebook_export.py`. "
        "Refactor repeated logic from that file into reusable functions."
    )

    with st.expander("Recommended refactor pattern"):
        st.code(
            """
            # src/model_pipeline.py
            def train_model(data):
                ...
                return model, metrics

            # app.py
            from src.model_pipeline import train_model
            model, metrics = train_model(df)
            """,
            language="python"
        )
