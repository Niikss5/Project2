# smoke_test.py — quick health check for AFFD with colored output

import os
import sys
import pandas as pd
from dotenv import load_dotenv

# --- Fix Python path so 'utils' can be imported ---
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Load environment variables
load_dotenv(os.path.join(ROOT_DIR, ".env"))

from utils.alerts import log_alert, get_alerts, send_email_alert
from utils.model_training import train_model

# ANSI color codes for console
GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"

def test_db_and_logging():
    print("\n[1] Testing DB init + logging...")
    try:
        log_alert(
            "TXN-TEST",      # transaction_id
            "Amount>1000",   # rule_triggered
            "HIGH",          # alert_level
            95.0,            # risk_score
            0.9,             # ml_prob
            30.0,            # rule_score
            "me@test.com",   # recipient
            sent=1,
            status="SENT",
            error=""
        )
        alerts_df = get_alerts(5)
        print(alerts_df.head())
        return True, ""
    except Exception as e:
        return False, str(e)

def test_email():
    print("\n[2] Testing email sending...")
    try:
        recipient = os.getenv("AFFD_ALERT_RECIPIENT", "you@test.com")
        ok, err = send_email_alert("Smoke Test Email", recipient_email=recipient)
        print("Email result:", ok, err)
        return ok, err
    except Exception as e:
        return False, str(e)

def test_model_training():
    print("\n[3] Testing model training...")
    try:
        data_path = os.getenv("DATA_PATH", "data/creditcard.csv")
        if not os.path.exists(data_path):
            return False, f"Dataset not found at {data_path}"

        df = pd.read_csv(data_path)
        df_sample = df.groupby("Class", group_keys=False).apply(
            lambda x: x.sample(min(len(x), 500), random_state=42)
        )
        X = df_sample.drop("Class", axis=1)
        y = df_sample["Class"]

        model, scaler, metrics, feature_names = train_model(
            X, y,
            model_type="RandomForest",
            test_size=0.2,
            save=True
        )
        print("Training metrics:", metrics)
        return True, ""
    except Exception as e:
        return False, str(e)

if __name__ == "__main__":
    results = {}

    results["DB+Logging"] = test_db_and_logging()
    results["Email"] = test_email()
    results["Model Training"] = test_model_training()

    print("\n=== Smoke Test Results ===")
    for name, (ok, err) in results.items():
        color = GREEN if ok else RED
        status = "PASS" if ok else "FAIL"
        print(f"{name}: {color}{status}{RESET} {err}")
