import streamlit as st
import base64
import os
import joblib
import pandas as pd
import plotly.express as px
import numpy as np
import plotly.graph_objects as go
from utils.alerts import get_alerts
from datetime import datetime, timedelta
from pandas.api.types import is_datetime64_any_dtype as is_datetime

def _ensure_time_dtype(df: pd.DataFrame) -> pd.DataFrame:

    if 'Time' not in df.columns:
        return df

    s = df['Time']
    if is_datetime(s):
        return df

    # Try string-like datetime parsing first
    ts = pd.to_datetime(s, errors='coerce', infer_datetime_format=True)
    if ts.notna().sum() >= max(1, int(0.8 * len(s))):  # mostly parseable as strings
        df['Time'] = ts
        return df

    #numeric interpretation
    num = pd.to_numeric(s, errors='coerce')
    if num.notna().any():
        vmax = float(num.max())
        # Heuristics for unit
        if vmax > 1e12:  # probably ms since epoch
            df['Time'] = pd.to_datetime(num, unit='ms', errors='coerce')
        elif vmax > 1e9:  # probably seconds since epoch
            df['Time'] = pd.to_datetime(num, unit='s', errors='coerce')
        else:
            # Likely "seconds from start" (creditcard.csv style)
            base = pd.Timestamp('2013-01-01')
            df['Time'] = base + pd.to_timedelta(num.fillna(0), unit='s')
        return df

    df['Time'] = pd.to_datetime(s, errors='coerce')
    return df


@st.cache_data
def load_dataset(path):
    try:
        df = pd.read_csv(path)
        df = _ensure_time_dtype(df)
        return df
    except FileNotFoundError:
        st.error("Dataset not found.")
        return pd.DataFrame()


def get_base64_of_image(image_path):
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except FileNotFoundError:
        return None


def setup_custom_css():

    abs_path = os.getenv("AFFD_DASHBOARD_BG_PATH") or os.getenv(
        "DASHBOARD_BG_PATH",
        r"D:\Zidio\AFFD\deco\Dashboard.jpeg"
    )
    if os.path.exists(abs_path):
        img_base64 = get_base64_of_image(abs_path)
        mime = "image/jpeg"
        bg_url = f"url('data:{mime};base64,{img_base64}')"
    else:
        bg_url = "linear-gradient(135deg, #667eea 0%, #764ba2 100%)"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: linear-gradient(135deg, rgba(102,126,234,0.75) 0%, rgba(118,75,162,0.75) 100%),
                        {bg_url};
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        .metric-card {{
            background: rgba(255, 255, 255, 0.1);
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            transition: all 0.3s ease;
        }}
        .metric-card:hover {{
            transform: translateY(-5px);
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.15);
        }}
        .filter-section {{
            background: rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 20px;
        }}
        .chart-container {{
            background: rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 20px;
        }}
        h1, h2, h3, h4, h5, h6 {{
            color: white !important;
        }}
        .glass-card {{
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 20px;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

def render_header():
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<h1 style='text-align: center;'>Advanced Fraud Detection Dashboard</h1>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: #e2e8f0;'>Real-time monitoring and analysis of financial transactions</p>", unsafe_allow_html=True)

def render_filters(data):
    if 'filters' not in st.session_state:
        st.session_state.filters = {}

    st.markdown("<div class='filter-section'>", unsafe_allow_html=True)
    st.markdown("<h2>🔍 Filter Transactions</h2>", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if 'Amount' in data.columns and pd.api.types.is_numeric_dtype(data['Amount']):
            min_amt, max_amt = int(float(data['Amount'].min())), int(float(data['Amount'].max()))
            if min_amt == max_amt:
                min_amt, max_amt = 0, max(100, int(max_amt))
        else:
            min_amt, max_amt = 0, 1000
        st.session_state.filters['amount_range'] = st.slider("Amount Range ($)", min_amt, max_amt, (min_amt, max_amt), step=max(1, (max_amt - min_amt)//50 or 1))
    with col2:
        class_options = ["All Transactions"]
        if 'Class' in data.columns:
            class_options += ["Non-Fraud (0)", "Fraud (1)"]
        st.session_state.filters['class_filter'] = st.selectbox("Transaction Class", class_options)
    with col3:
        time_opts = ["All Time", "Last 24 Hours", "Last 7 Days", "Last 30 Days"]
        st.session_state.filters['time_range'] = st.selectbox("Time Range", time_opts)
    with col4:
        st.session_state.filters['risk_threshold'] = st.slider("Risk Threshold (%)", 0, 100, 70, step=5)

    col1, col2 = st.columns([1, 6])
    with col1:
        apply_btn = st.button("Apply Filters")
    with col2:
        reset_btn = st.button("Reset Filters")

    st.markdown("</div>", unsafe_allow_html=True)

    if reset_btn:
        st.session_state.filters = {}
        try:
            st.rerun()
        except Exception:
            st.experimental_rerun()

    return apply_btn


def apply_filters(data):
    f = st.session_state.filters
    filtered = data.copy()

    # Amount filter
    if 'Amount' in filtered.columns and pd.api.types.is_numeric_dtype(filtered['Amount']):
        filtered = filtered[(filtered['Amount'] >= f['amount_range'][0]) & (filtered['Amount'] <= f['amount_range'][1])]

    # class filter
    if 'Class' in filtered.columns:
        if f.get('class_filter') == "Non-Fraud (0)":
            filtered = filtered[filtered['Class'] == 0]
        elif f.get('class_filter') == "Fraud (1)":
            filtered = filtered[filtered['Class'] == 1]

    if 'Time' in filtered.columns and is_datetime(filtered['Time']):
        now = datetime.now()
        tr = f.get('time_range', 'All Time')
        if tr == "Last 24 Hours":
            filtered = filtered[filtered['Time'] >= now - timedelta(days=1)]
        elif tr == "Last 7 Days":
            filtered = filtered[filtered['Time'] >= now - timedelta(days=7)]
        elif tr == "Last 30 Days":
            filtered = filtered[filtered['Time'] >= now - timedelta(days=30)]
        # "All Time" → no filtering
    return filtered

def render_kpi_metrics(data):
    st.markdown("<div style='margin-bottom: 20px;'>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Transactions", f"{len(data):,}")
    with col2:
        fraud_count = int(data['Class'].sum()) if 'Class' in data.columns and pd.api.types.is_numeric_dtype(data['Class']) else 0
        fraud_rate = (fraud_count / len(data) * 100) if len(data) else 0
        st.metric("Fraudulent Transactions", f"{fraud_count:,}", delta=f"{fraud_rate:.2f}%")
    with col3:
        total_amt = float(data['Amount'].sum()) if 'Amount' in data.columns and pd.api.types.is_numeric_dtype(data['Amount']) else 0.0
        avg_fraud = (total_amt / max(fraud_count, 1))
        st.metric("Total Amount", f"${total_amt:,.0f}", delta=f"Avg ${avg_fraud:,.0f}/case")
    with col4:
        if 'Risk_Score' in data.columns and 'Amount' in data.columns:
            try:
                risk_exposure = data['Amount'].astype(float).multiply(pd.to_numeric(data['Risk_Score'], errors='coerce').fillna(0)/100).sum()
            except Exception:
                risk_exposure = 0.0
        else:
            risk_exposure = 0.0
        st.metric("Risk Exposure", f"${risk_exposure:,.0f}")
    st.markdown("</div>", unsafe_allow_html=True)

def render_fraud_pie_chart(data):
    if 'Class' not in data.columns:
        fig = px.pie(pd.DataFrame({'Category':['All'], 'Count':[len(data)]}), names='Category', values='Count', hole=0.4, title="Fraud Split (Class missing)")
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white')
        return fig
    fraud_count = int(pd.to_numeric(data['Class'], errors='coerce').fillna(0).sum())
    non_fraud_count = len(data) - fraud_count
    df = pd.DataFrame({'Category':['Non-Fraud','Fraud'], 'Count':[non_fraud_count, fraud_count]})
    fig = px.pie(df, names='Category', values='Count', hole=0.4)
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white')
    return fig


def render_amount_histogram(data):
    if 'Amount' not in data.columns or not pd.api.types.is_numeric_dtype(data['Amount']):
        fig = go.Figure()
        fig.update_layout(title="Amount column missing/non-numeric",
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white')
        return fig
    fig = px.histogram(data, x='Amount', nbins=40, title="Transaction Amount Distribution")
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white', yaxis_title="Count")
    fig.update_xaxes(title="Amount ($)")
    return fig


def render_time_series_chart(data):
    if 'Time' not in data.columns:
        fig = go.Figure()
        fig.update_layout(title="Time column not found",
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white')
        return fig

    df = data.copy()

    if not is_datetime(df['Time']):
        df = _ensure_time_dtype(df)

    if not is_datetime(df['Time']):
        fig = go.Figure()
        fig.update_layout(title="Unable to parse Time as datetime",
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white')
        return fig

    df['Hour'] = df['Time'].dt.hour
    if 'Class' not in df.columns:
        df['Class'] = 0
    hourly_fraud = df.groupby('Hour')['Class'].sum().reset_index()
    fig = px.line(hourly_fraud, x='Hour', y='Class', title="Fraud Cases per Hour")
    fig.update_traces(mode='lines+markers')
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white', yaxis_title="Fraud Cases")
    return fig


def render_feature_importance(model_name="RandomForest"):
    try:
        fi = joblib.load(f"models/{model_name}_feature_importance.pkl")
        df = pd.DataFrame({'Feature': fi['features'], 'Importance': fi['importance']}).sort_values('Importance', ascending=True)
        fig = px.bar(df, x='Importance', y='Feature', orientation='h', title=f"Feature Importance ({model_name})")
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white', showlegend=False)
        return fig
    except Exception:
        # fallback placeholder
        features = ['V17', 'V14', 'V12', 'V10', 'V16']
        importance = [0.15, 0.12, 0.11, 0.09, 0.08]
        fig = px.bar(x=importance, y=features, orientation='h', title="Feature Importance (Placeholder)")
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white', showlegend=False)
        return fig

def render_high_risk_table(data):
    df = data.copy()
    if 'Risk_Score' not in df.columns:
        np.random.seed(42)
        df['Risk_Score'] = np.random.randint(50, 100, size=len(df))
    if 'Class' not in df.columns:
        df['Class'] = 0

    threshold = st.session_state.filters.get('risk_threshold', 70)
    high_risk = df[pd.to_numeric(df['Risk_Score'], errors='coerce').fillna(0) >= threshold].copy()


    if 'Amount' in high_risk.columns and pd.api.types.is_numeric_dtype(high_risk['Amount']):
        high_risk['Amount'] = high_risk['Amount'].apply(lambda x: f"${x:,.2f}")

    high_risk['Status'] = high_risk['Class'].apply(lambda x: 'Fraud' if str(x) == '1' or x == 1 else 'Suspicious')

    cols = []
    for c in ['Time', 'Amount', 'V1', 'V2', 'Risk_Score', 'Status', 'Class']:
        if c in high_risk.columns:
            cols.append(c)
    if not cols:
        return high_risk  # fallback
    return high_risk[cols]

#model performance
def render_model_performance():
    st.markdown("## 📊 Model Performance")
    model_options = ["LogisticRegression", "RandomForest", "XGBoost", "Ensemble"]
    selected_model = st.selectbox("Select Model", model_options)
    metrics_file = f"models/{selected_model}_metrics.pkl"
    try:
        metrics = joblib.load(metrics_file)
        col1, col2, col3, col4 = st.columns(4)
        if "accuracy" in metrics: col1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
        if "precision" in metrics: col2.metric("Precision", f"{metrics['precision']*100:.2f}%")
        if "recall" in metrics: col3.metric("Recall", f"{metrics['recall']*100:.2f}%")
        if "f1" in metrics: col4.metric("F1 Score", f"{metrics['f1']*100:.2f}%")

        if "confusion_matrix" in metrics:
            cm_df = pd.DataFrame(metrics["confusion_matrix"],
                                 index=["Actual Non-Fraud","Actual Fraud"],
                                 columns=["Predicted Non-Fraud","Predicted Fraud"])
            fig = px.imshow(cm_df, text_auto=True, color_continuous_scale="Blues")
            st.plotly_chart(fig, use_container_width=True)
    except FileNotFoundError:
        st.warning(f"Metrics not found for {selected_model}. Train the model first.")
    except Exception as e:
        st.warning(f"Unable to load metrics for {selected_model}: {e}")

#alerts panel
def render_alerts_panel():
    st.markdown("## 🚨 Alerts Log")
    try:
        df_alerts = get_alerts(limit=500)
    except Exception:
        df_alerts = None

    if df_alerts is None or df_alerts.empty:
        st.info("No alerts logged yet.")
    else:
        # 🔹 Normalize column naming: always use Risk_Score (no spaces)
        if "Risk Score" in df_alerts.columns and "Risk_Score" not in df_alerts.columns:
            df_alerts = df_alerts.rename(columns={"Risk Score": "Risk_Score"})

        if "Risk_Score" in df_alerts.columns:
            try:
                threshold = st.session_state.get("filters", {}).get("risk_threshold", 70)
                df_alerts["High Risk"] = (
                    pd.to_numeric(df_alerts["Risk_Score"], errors="coerce").fillna(0).astype(int) >= threshold
                )
                st.dataframe(
                    df_alerts.style.apply(
                        lambda row: [
                            "background-color:red;color:white" if row["High Risk"] else "" for _ in row
                        ],
                        axis=1,
                    ),
                    use_container_width=True,
                )
            except Exception:
                st.dataframe(df_alerts, use_container_width=True)
        else:
            st.dataframe(df_alerts, use_container_width=True)

        try:

            st.download_button(
                "Download Alerts CSV",
                df_alerts.to_csv(index=False).encode("utf-8"),
                "alerts.csv",
                "text/csv",
            )
        except Exception:
            pass


#main dashboard
def render_dashboard(data: pd.DataFrame):
    setup_custom_css()
    render_header()

    if 'Time' in data.columns and not is_datetime(data['Time']):
        data = _ensure_time_dtype(data)

    apply_btn = render_filters(data)

    filtered_data = data.copy()
    if apply_btn:
        filtered_data = apply_filters(data)
        st.success("Filters applied successfully!")

    render_kpi_metrics(filtered_data)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        st.plotly_chart(render_fraud_pie_chart(filtered_data), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        st.plotly_chart(render_amount_histogram(filtered_data), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        st.plotly_chart(render_time_series_chart(filtered_data), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with col4:
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        st.plotly_chart(render_feature_importance(), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<h2>🚨 High Risk Transactions</h2>", unsafe_allow_html=True)
    high_risk_df = render_high_risk_table(filtered_data)
    try:
        st.dataframe(
            high_risk_df.style.applymap(
                lambda x: 'background-color:red;color:white' if 'Fraud' in str(x) else '',
                subset=['Status']
            ),
            use_container_width=True
        )
    except Exception:
        st.dataframe(high_risk_df, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    render_model_performance()
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    render_alerts_panel()
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='text-align:center;color:#9ca3af;margin-top:40px;'><p>Advanced Financial Fraud Detection System • Powered by Machine Learning</p><p style='font-size:0.9em;'>Real-time monitoring • Secure • Reliable</p></div>", unsafe_allow_html=True)

if __name__ == "__main__":
    data_path = r"data/transactions.csv"  # Update to your CSV
    data = load_dataset(data_path)
    if not data.empty:
        render_dashboard(data)
