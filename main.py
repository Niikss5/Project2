import os
import base64
import json
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from utils.preprocessing import (
    load_data,
    preprocess,
    feature_engineering,
    add_behavioral_features,
)
from utils.model_training import train_model
from utils import unsupervised_models as us
from dashboard import render_dashboard
from utils.alerts import send_email_alert, log_alert
import utils.rules as rules


st.set_page_config(page_title="Advanced Fraud Detection", layout="wide")
load_dotenv()


#sidebar

options = ["Home", "EDA", "Train / Load Model", "Predict Transaction", "Dashboard"]
choice = st.sidebar.radio("Navigation", options)
use_spark_data = st.sidebar.checkbox("Use PySpark for Data Loading?", False)

st.sidebar.markdown("### ⚙️ Risk & Alerts")
ml_weight = st.sidebar.slider("ML weight", 0.0, 1.0, 0.7)
rule_weight = 1.0 - ml_weight
alert_threshold = st.sidebar.slider("Alert threshold (Hybrid %)", 0, 100, 70, step=1)
recipient_default = st.sidebar.text_input(
    "Alert recipient email", os.getenv("ALERT_RECIPIENT", "security@company.com")
)


# load & feature eng 'for EDA/demo data only'

@st.cache_data(show_spinner=True)
def load_and_prepare_data(path="data/creditcard.csv", use_spark=False):
    df = load_data(path, use_spark=use_spark)
    df = feature_engineering(df)
    df = add_behavioral_features(df)
    return df

data = load_and_prepare_data(use_spark=use_spark_data)


def load_unsupervised_models():
    iso_path = "models/IsolationForest_model.pkl"
    oc_path = "models/OneClassSVM_model.pkl"
    oc_scaler_path = oc_path.replace("_model.pkl", "_scaler.pkl")
    iso_feats_path = iso_path.replace("_model.pkl", "_features.pkl")
    oc_feats_path = oc_path.replace("_model.pkl", "_features.pkl")

    iso = joblib.load(iso_path) if os.path.exists(iso_path) else None
    oc = joblib.load(oc_path) if os.path.exists(oc_path) else None
    oc_scaler = joblib.load(oc_scaler_path) if os.path.exists(oc_scaler_path) else None
    iso_features = joblib.load(iso_feats_path) if os.path.exists(iso_feats_path) else None
    oc_features = joblib.load(oc_feats_path) if os.path.exists(oc_feats_path) else None
    return iso, oc, oc_scaler, iso_features, oc_features

def safe_align_columns(df_in: pd.DataFrame, required_cols):

    X = df_in.copy()
    for c in required_cols:
        if c not in X.columns:
            X[c] = 0.0
    return X[required_cols].copy()

def try_ocsvm_score(oc_model, X, scaler=None):

    try:
        return us.ocsvm_to_score(oc_model, X, scaler=scaler)
    except TypeError:
        try:
            return us.ocsvm_to_score(oc_model, X, scaler) if scaler is not None else us.ocsvm_to_score(oc_model, X)
        except Exception:
            preds = oc_model.predict(X)
            return np.where(preds == -1, 1.0, 0.0)  # 1.0 anomaly, 0.0 normal

def add_bg_from_local(image_file):
    if not os.path.exists(image_file):
        return
    with open(image_file, "rb") as f:
        data_img = f.read()
    b64 = base64.b64encode(data_img).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{b64}");
            background-size: cover;
            background-attachment: fixed;
            color: white;
            animation: fadeIn 1.0s ease-in-out;
        }}
        @keyframes fadeIn {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
        .feature-card {{
            background: rgba(255, 255, 255, 0.12);
            border-radius: 20px;
            padding: 20px;
            text-align: center;
            transition: transform 0.3s ease, background 0.3s ease;
            backdrop-filter: blur(10px);
        }}
        .feature-card:hover {{ transform: scale(1.05); background: rgba(255, 255, 255, 0.2); }}
        </style>
        """,
        unsafe_allow_html=True,
    )

def engineer_like_training(df: pd.DataFrame) -> pd.DataFrame:

    df2 = feature_engineering(df.copy())
    df2 = add_behavioral_features(df2)
    return df2

def prepare_inference_frame(raw_df: pd.DataFrame, train_features: list) -> pd.DataFrame:

    df_eng = engineer_like_training(raw_df)
    # drop if present
    df_eng = df_eng.drop(columns=["Class"], errors="ignore")
    # align to training features 'order + fill missing'
    X = safe_align_columns(df_eng, train_features)
    # replace non-numeric/inf with 0
    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X

def apply_scaler_if_compatible(scaler, X: pd.DataFrame) -> pd.DataFrame:

    if scaler is None:
        return X
    try:

        if hasattr(scaler, "n_features_in_") and scaler.n_features_in_ != X.shape[1]:
            st.warning(
                f"Scaler expects {getattr(scaler, 'n_features_in_', 'N/A')} features, "
                f"but got {X.shape[1]}. Skipping scaling."
            )
            return X
        X_scaled = scaler.transform(X.values)
        return pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    except Exception as e:
        st.warning(f"Scaler transform failed: {e}. Continuing without scaling.")
        return X

def load_model_artifacts(load_path: str):

    scaler_path = load_path.replace("_model.pkl", "_scaler.pkl")
    features_path = load_path.replace("_model.pkl", "_features.pkl")
    meta_path = load_path.replace("_model.pkl", "_meta.json")

    sup_model, sup_scaler, train_features, meta = None, None, None, {}
    try:
        sup_model = joblib.load(load_path)
    except Exception as e:
        st.error(
            "❌ Failed to load the model. This often happens when models are pickled with "
            "different library versions than your runtime. Please retrain and save again.\n\n"
            f"Details: {e}"
        )
        return None, None, None, None

    if os.path.exists(scaler_path):
        try:
            sup_scaler = joblib.load(scaler_path)
        except Exception as e:
            st.warning(f"Could not load scaler: {e}. Will proceed without scaling.")

    if os.path.exists(features_path):
        try:
            train_features = joblib.load(features_path)
        except Exception as e:
            st.error(f"Failed to load training feature list: {e}")

    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}

    return sup_model, sup_scaler, train_features, meta

def pick_tree_model_for_shap(model):


    if hasattr(model, "predict_proba") and hasattr(model, "feature_importances_"):
        return model

    if hasattr(model, "estimators_"):
        for est in model.estimators_:
            if hasattr(est, "feature_importances_") and hasattr(est, "predict_proba"):
                return est
    return None


#home page

if choice == "Home":
    add_bg_from_local(os.getenv("HOME_BG_PATH", "D:/Zidio/AFFD/deco/home.jpg"))
    st.markdown(
        "<h1 style='text-align:center; color:white;'>💳 Advanced Financial Fraud Detection System</h1>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="text-align:center; font-size:18px; line-height:1.8;">
        🚀 Welcome to the <b>Advanced Financial Fraud Detection System</b><br><br>
        This platform uses <b>Machine Learning</b> & <b>Artificial Intelligence</b>
        to analyze transactions and detect fraudulent activities in <b>real time</b>.<br><br>
        🔒 Ensuring <b>secure</b>, <b>transparent</b>, and <b>efficient</b> financial operations.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.markdown(
        "<div class='feature-card'><h3>📊 Fraud Detection</h3><p>Identifies suspicious transactions using ML & rules.</p></div>",
        unsafe_allow_html=True,
    )
    col2.markdown(
        "<div class='feature-card'><h3>⚡ Real-time Prediction</h3><p>Predict if a transaction is legit or fraudulent.</p></div>",
        unsafe_allow_html=True,
    )
    col3.markdown(
        "<div class='feature-card'><h3>📈 Model Performance</h3><p>Track accuracy, recall, ROC-AUC and more.</p></div>",
        unsafe_allow_html=True,
    )

# EDA
elif choice == "EDA":
    if st.checkbox("Show raw data"):
        st.dataframe(data.head(), use_container_width=True)

    st.subheader("Fraud Distribution")
    if "Class" in data.columns:
        vc = data["Class"].value_counts()
        fig = px.pie(names=vc.index.astype(str), values=vc.values, title="Fraud vs Non-Fraud")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No 'Class' column found in dataset.")

    if st.checkbox("Show Correlation Heatmap"):
        corr = data.corr(numeric_only=True)
        fig2, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(corr, cmap="coolwarm", ax=ax)
        st.pyplot(fig2)


#train / load / compare models logic

elif choice == "Train / Load Model":
    model_type = st.selectbox(
        "Select Model",
        ["RandomForest", "LogisticRegression", "XGBoost", "Ensemble", "IsolationForest", "OneClassSVM"],
    )
    action = st.radio("Choose Action", ["Train New Model", "Load Saved Model", "Compare All Saved Models"])

    model_path = f"models/{model_type}_model.pkl"
    metrics_path = f"models/{model_type}_metrics.pkl"
    scaler_path = f"models/{model_type}_scaler.pkl"
    features_path = f"models/{model_type}_features.pkl"
    meta_path = f"models/{model_type}_meta.json"
    os.makedirs("models", exist_ok=True)


    uploaded_train_file = None
    if action == "Train New Model":
        uploaded_train_file = st.file_uploader("📂 Upload CSV to Train New Model", type=["csv"])

    if action == "Train New Model":
        if st.button("Train"):
            # Base df
            train_df = data
            if uploaded_train_file:
                try:
                    train_df = pd.read_csv(uploaded_train_file)
                    st.success("✅ Uploaded CSV loaded successfully!")
                    st.dataframe(train_df.head(), use_container_width=True)
                except Exception as e:
                    st.error(f"Failed to read uploaded CSV: {e}")
                    st.stop()

            train_df = engineer_like_training(train_df)

            used_features = train_df.select_dtypes(include=[np.number]).drop(columns=["Class"], errors="ignore").columns.tolist()

            if model_type in ["IsolationForest", "OneClassSVM"]:
                if model_type == "IsolationForest":
                    contamination = st.sidebar.number_input(
                        "IsolationForest contamination", 0.001, 0.5, 0.05, step=0.001
                    )
                    model = us.train_isolation_forest(
                        train_df[used_features].values, contamination=contamination, n_estimators=100, model_path=model_path, save=True
                    )
                    st.success("IsolationForest trained and saved.")
                else:
                    nu = st.sidebar.number_input("OneClassSVM nu", 0.001, 0.5, 0.05, step=0.001)
                    model, scaler = us.train_oneclass_svm(
                        train_df[used_features].values, nu=nu, kernel="rbf", gamma="scale", model_path=model_path, scale=True, save=True
                    )
                    st.success("OneClassSVM trained and saved (scaler saved).")

                joblib.dump(used_features, features_path)
            else:

                X, y, scaler = preprocess(train_df, scale=True, smote=True)

                # train the model
                model, metrics = train_model(
                    X,
                    y,
                    model_type=model_type,
                    use_smote=False,
                    scale=True
                )

                # Save artifacts separately
                joblib.dump(model, model_path)
                if scaler:
                    joblib.dump(scaler, scaler_path)
                joblib.dump(X.columns.tolist(), features_path)
                joblib.dump(metrics, metrics_path)

                st.session_state["active_model_path"] = model_path
                st.success(f"{model_type} trained and saved successfully!")
                if "classification_report" in metrics:
                    st.text(metrics["classification_report"])
                if "confusion_matrix" in metrics:
                    cm = metrics["confusion_matrix"]
                    fig_cm, ax = plt.subplots()
                    sns.heatmap(cm, annot=True, fmt="d", ax=ax)
                    st.pyplot(fig_cm)
                if "roc_auc" in metrics:
                    st.metric("ROC-AUC", round(metrics["roc_auc"], 4))

    elif action == "Load Saved Model":
        if st.button("Load"):
            if os.path.exists(model_path):
                model = joblib.load(model_path)
                st.session_state["active_model_path"] = model_path
                st.success(f"{model_type} loaded successfully!")
            else:
                st.error(f"No saved {model_type} model found. Please train it first.")

    elif action == "Compare All Saved Models":
        if st.button("Compare"):
            rows = []
            files = [f for f in os.listdir("models") if f.endswith("_metrics.pkl")]
            if not files:
                st.error("No saved model metrics found in /models. Train some models first.")
            else:
                for f in files:
                    try:
                        metrics = joblib.load(os.path.join("models", f))
                        cm = np.array(metrics["confusion_matrix"])
                        tn, fp, fn, tp = cm.ravel()
                        total = cm.sum()
                        acc = (tn + tp) / total if total else 0.0
                        prec = tp / (tp + fp) if (tp + fp) else 0.0
                        rec = tp / (tp + fn) if (tp + fn) else 0.0
                        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
                        model_name = f.replace("_metrics.pkl", "")
                        rows.append(
                            {
                                "Model": model_name,
                                "Accuracy": round(acc, 4),
                                "Precision (Fraud=1)": round(prec, 4),
                                "Recall (Fraud=1)": round(rec, 4),
                                "F1 (Fraud=1)": round(f1, 4),
                                "ROC-AUC": round(float(metrics.get("roc_auc", 0.0)), 4),
                            }
                        )
                    except Exception as e:
                        st.warning(f"Skipping {f} due to error: {e}")
                if rows:
                    comp_df = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
                    st.subheader("📊 Saved Models Comparison")
                    st.dataframe(comp_df, use_container_width=True)
                    chart = px.bar(comp_df, x="Model", y="ROC-AUC", text="ROC-AUC", title="ROC-AUC Comparison")
                    st.plotly_chart(chart, use_container_width=True)
                    st.success(f"🏆 Best overall: {comp_df.iloc[0]['Model']} (ROC-AUC={comp_df.iloc[0]['ROC-AUC']})")
                    best_recall = comp_df.sort_values("Recall (Fraud=1)", ascending=False).iloc[0]
                    st.info(f"🔎 Highest fraud recall: {best_recall['Model']} (Recall={best_recall['Recall (Fraud=1)']})")
                else:
                    st.warning("No comparable metrics available.")


#predict transaction

elif choice == "Predict Transaction":
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)
    st.subheader("Select Model Type for Prediction")
    model_type_option = st.radio("Choose:", ["Supervised", "Unsupervised"])

    uploaded_file = st.file_uploader("Upload CSV for Prediction", type=["csv"])
    if uploaded_file:

        df_raw = pd.read_csv(uploaded_file)
        st.success("✅ Data uploaded successfully")
        st.dataframe(df_raw.head(), use_container_width=True)

        raw_for_rules = df_raw.copy()

        df_eng = engineer_like_training(df_raw)

        #supervised logic
        probas = None
        iso_scores = np.zeros(len(df_eng))
        oc_scores = np.zeros(len(df_eng))

        if model_type_option == "Supervised":
            available_models = [
                f
                for f in os.listdir(model_dir)
                if f.endswith("_model.pkl") and not f.startswith(("IsolationForest", "OneClassSVM"))
            ]
            if not available_models:
                st.warning("⚠️ No supervised models found. Please train one.")
                st.stop()
            selected_model = st.selectbox("Choose Supervised Model", available_models)
            load_path = os.path.join(model_dir, selected_model)

            sup_model, sup_scaler, train_features, meta = load_model_artifacts(load_path)
            if sup_model is None or train_features is None:
                st.stop()


            X_infer = prepare_inference_frame(df_raw, train_features)
            X_infer = apply_scaler_if_compatible(sup_scaler, X_infer)

            try:
                preds = sup_model.predict(X_infer)
                probas = (
                    sup_model.predict_proba(X_infer)[:, 1]
                    if hasattr(sup_model, "predict_proba")
                    else preds.astype(float)
                )
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.stop()


            iso_model, oc_model, oc_scaler, iso_feats, oc_feats = load_unsupervised_models()
            if iso_model is not None:
                Xi = prepare_inference_frame(df_raw, iso_feats) if iso_feats else (
                    df_eng.select_dtypes(include=[np.number]).drop(columns=['Class'], errors='ignore').fillna(0)
                )
                try:
                    iso_scores = us.iso_to_score(iso_model, Xi.values)
                except Exception as e:
                    st.warning(f"IsolationForest scoring failed: {e}")
            if oc_model is not None:
                Xo = prepare_inference_frame(df_raw, oc_feats) if oc_feats else (
                    df_eng.select_dtypes(include=[np.number]).drop(columns=['Class'], errors='ignore').fillna(0)
                )
                try:
                    oc_scores = try_ocsvm_score(oc_model, Xo.values, scaler=oc_scaler)
                except Exception as e:
                    st.warning(f"OneClassSVM scoring failed: {e}")

            if iso_scores.max() <= 1.0:
                iso_scores = iso_scores * 100.0
            if oc_scores.max() <= 1.0:
                oc_scores = oc_scores * 100.0

        #unsupervised logic
        else:
            available_models = [
                f for f in os.listdir(model_dir) if f.endswith("_model.pkl") and f.startswith(("IsolationForest", "OneClassSVM"))
            ]
            if not available_models:
                st.warning("⚠️ No unsupervised models found. Please train one.")
                st.stop()
            selected_model = st.selectbox("Choose Unsupervised Model", available_models)
            load_path = os.path.join(model_dir, selected_model)


            try:
                unsup_model = joblib.load(load_path)
            except Exception as e:
                st.error(f"❌ Failed to load unsupervised model: {e}")
                st.stop()
            unsup_scaler_path = load_path.replace("_model.pkl", "_scaler.pkl")
            unsup_features_path = load_path.replace("_model.pkl", "_features.pkl")
            unsup_scaler = joblib.load(unsup_scaler_path) if os.path.exists(unsup_scaler_path) else None
            unsup_features = joblib.load(unsup_features_path) if os.path.exists(unsup_features_path) else None


            if unsup_features is not None:
                X_unsup = prepare_inference_frame(df_raw, unsup_features)
            else:
                X_unsup = df_eng.select_dtypes(include=[np.number]).drop(columns=["Class"], errors="ignore").fillna(0)

            # Scale if there is scaler file
            if unsup_scaler is not None:
                try:
                    X_unsup = pd.DataFrame(unsup_scaler.transform(X_unsup.values), columns=X_unsup.columns)
                except Exception as e:
                    st.warning(f"Scaler transform failed: {e}. Filling NaNs and continuing.")
                    X_unsup = pd.DataFrame(np.nan_to_num(X_unsup.values), columns=X_unsup.columns)

            # score for the chosen unsupervised model
            if "IsolationForest" in selected_model:
                try:
                    iso_raw = us.iso_to_score(unsup_model, X_unsup.values)
                    iso_scores = iso_raw * (100.0 if iso_raw.max() <= 1.0 else 1.0)
                except Exception as e:
                    st.error(f"IsolationForest scoring failed: {e}")
                probas = np.zeros(len(df_eng))
            else:
                try:
                    oc_raw = try_ocsvm_score(unsup_model, X_unsup.values, scaler=None)
                    oc_scores = oc_raw * (100.0 if oc_raw.max() <= 1.0 else 1.0)
                except Exception as e:
                    st.error(f"OneClassSVM scoring failed: {e}")
                probas = np.zeros(len(df_eng))


            iso_model, oc_model, oc_scaler, iso_feats, oc_feats = load_unsupervised_models()
            if "IsolationForest" in selected_model and oc_model is not None:
                Xo = prepare_inference_frame(df_raw, oc_feats) if oc_feats else (
                    df_eng.select_dtypes(include=[np.number]).drop(columns=['Class'], errors='ignore').fillna(0)
                )
                try:
                    tmp = try_ocsvm_score(oc_model, Xo.values, scaler=oc_scaler)
                    oc_scores = tmp * (100.0 if tmp.max() <= 1.0 else 1.0)
                except Exception as e:
                    st.warning(f"OCSVM add-on scoring failed: {e}")
            if "OneClassSVM" in selected_model and iso_model is not None:
                Xi = prepare_inference_frame(df_raw, iso_feats) if iso_feats else (
                    df_eng.select_dtypes(include=[np.number]).drop(columns=['Class'], errors='ignore').fillna(0)
                )
                try:
                    tmp = us.iso_to_score(iso_model, Xi.values)
                    iso_scores = tmp * (100.0 if tmp.max() <= 1.0 else 1.0)
                except Exception as e:
                    st.warning(f"IsolationForest add-on scoring failed: {e}")

        #rule scoring
        rule_scores, details_list = [], []
        for _, rowx in raw_for_rules.iterrows():
            total, details = rules.rule_contributions(rowx.to_dict())
            rule_scores.append(total)
            details_list.append(details)

        #hybrid scoring
        iso_weight = st.sidebar.slider("IsolationForest weight", 0.0, 1.0, 0.1, 0.05)
        oc_weight = st.sidebar.slider("OneClassSVM weight", 0.0, 1.0, 0.1, 0.05)

        supervised_contrib = (np.array(probas) * 100.0) * ml_weight if probas is not None else 0.0
        iso_contrib = np.array(iso_scores) * iso_weight
        oc_contrib = np.array(oc_scores) * oc_weight
        rule_contrib = np.array(rule_scores) * rule_weight

        combined = np.clip(supervised_contrib + rule_contrib + iso_contrib + oc_contrib, 0, 100)

        out = df_raw.copy()
        out["ML_Prob"] = np.array(probas) if probas is not None else np.zeros(len(df_raw))
        out["Rule_Score"] = rule_scores
        out["Iso_Score"] = iso_scores if "iso_scores" in locals() else np.zeros(len(df_raw))
        out["OC_Score"] = oc_scores if "oc_scores" in locals() else np.zeros(len(df_raw))
        out["Hybrid_Score"] = combined
        out["Prediction"] = (out["Hybrid_Score"] >= alert_threshold).astype(int)

        st.subheader("🔎 Prediction Results (first 20 rows)")
        st.dataframe(out.head(20), use_container_width=True)

        #visuals
        if st.button("📊 Show Visuals"):
            if "ML_Prob" in out.columns:
                fig1 = px.histogram(
                    out, x="ML_Prob", nbins=50, color=out["Prediction"].astype(str), title="Fraud Probability Distribution"
                )
                st.plotly_chart(fig1, use_container_width=True)
            counts = out["Prediction"].value_counts().reset_index()
            counts.columns = ["Class", "Count"]
            fig2 = px.bar(counts, x="Class", y="Count", title="Predicted Counts (Hybrid≥threshold)")
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("### 🕵️ Drill-down a Transaction")
        idx = st.number_input("Row index", min_value=0, max_value=len(out) - 1, value=0, step=1)
        row = out.iloc[int(idx)]
        st.write(row)

        with st.expander("Rules triggered & contributions"):
            d = details_list[int(idx)]
            if not d:
                st.info("No rules fired.")
            else:
                st.dataframe(pd.DataFrame(d, columns=["Rule", "Points"]), use_container_width=True)

        with st.expander("SHAP explanation"):
            try:

                if model_type_option == "Supervised" and "sup_model" in locals():
                    tree_model = pick_tree_model_for_shap(sup_model)
                    if tree_model is not None and hasattr(tree_model, "predict_proba"):
                        # Recreate exact vector used for prediction
                        X_vec = prepare_inference_frame(df_raw, train_features)
                        X_vec = apply_scaler_if_compatible(sup_scaler, X_vec)
                        vec = X_vec.iloc[[int(idx)]]

                        try:

                            explainer = shap.Explainer(tree_model, X_vec)
                            sv = explainer(vec)
                            shap.plots.waterfall(sv[0], show=False)
                            st.pyplot(plt.gcf(), clear_figure=True)
                            plt.clf()
                        except Exception as e:

                            explainer = shap.TreeExplainer(tree_model)
                            sv = explainer.shap_values(vec)
                            shap.plots._waterfall.waterfall_legacy(
                                explainer.expected_value,
                                sv[0],
                                feature_names=vec.columns,
                            )
                            st.pyplot(plt.gcf(), clear_figure=True)
                            plt.clf()
                    else:
                        st.info("SHAP available only for tree-based models with predict_proba.")
                else:
                    st.info("SHAP is only available for supervised tree-based models.")
            except Exception as e:
                st.warning(f"Unable to render SHAP: {e}")

        st.markdown("### ✉️ Send alert (if Hybrid ≥ threshold)")
        recipient = st.text_input("Recipient", value=recipient_default)
        if st.button("Send Email Alert for This Row"):
            txn_id = row.get("TransactionID", idx)
            hybrid = float(row["Hybrid_Score"])
            ml_prob = float(row.get("ML_Prob", 0.0))
            rule_score = float(row["Rule_Score"])
            iso_s = float(row.get("Iso_Score", 0.0))
            oc_s = float(row.get("OC_Score", 0.0))
            level = "HIGH" if hybrid >= 85 else "MEDIUM" if hybrid >= alert_threshold else "LOW"

            body = (
                f"Fraud Alert ({level})\n\n"
                f"Transaction ID: {txn_id}\n"
                f"Hybrid Risk: {hybrid:.2f}% (threshold={alert_threshold}%)\n"
                f"ML Probability: {ml_prob:.4f}\n"
                f"Rule Score: {rule_score:.2f}\n"
                f"IsolationForest score: {iso_s:.4f}\n"
                f"OCSVM score: {oc_s:.4f}\n"
                f"Model: {selected_model if 'selected_model' in locals() else 'N/A'}\n\n"
                f"Row Data:\n{row.to_dict()}"
            )
            ok, err = send_email_alert(body, recipient_email=recipient)
            try:
                log_alert(
                    transaction_id=txn_id,
                    rule_triggered=", ".join([r for r, _ in details_list[int(idx)]]),
                    alert_level=level,
                    risk_score=hybrid,
                    ml_prob=ml_prob,
                    rule_score=rule_score,
                    recipient=recipient,
                    sent=1 if ok else 0,
                    error=err,
                )
            except Exception:
                pass
            st.success("Alert sent ✅") if ok else st.error(f"Alert failed (logged): {err}")

        csv = out.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download Predictions as CSV", csv, "predictions_with_scores.csv", "text/csv")


#dashboard module

elif choice == "Dashboard":
    render_dashboard(data)
