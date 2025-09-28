import os
import smtplib
import sqlite3
import time
from email.mime.text import MIMEText
from email.utils import formatdate
from datetime import datetime
from dotenv import load_dotenv
import logging

load_dotenv()

DB_PATH = os.getenv("ALERTS_DB_PATH", "alerts.db")
EMAIL_USER = os.getenv("AFFD_EMAIL_USER") or os.getenv("EMAIL_USER")
EMAIL_PASS = os.getenv("AFFD_EMAIL_PASS") or os.getenv("EMAIL_PASS")
SMTP_HOST = os.getenv("AFFD_SMTP_HOST") or os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("AFFD_SMTP_PORT") or os.getenv("SMTP_PORT", 587))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _init_db():
    with sqlite3.connect(DB_PATH) as conn:
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT,
                rule_triggered TEXT,
                alert_level TEXT,
                risk_score REAL,
                ml_prob REAL,
                rule_score REAL,
                recipient TEXT,
                sent INTEGER DEFAULT 0,
                status TEXT DEFAULT 'PENDING', -- PENDING / SENT / FAILED
                error TEXT,
                created_at TEXT
            )
        """)

        c.execute("CREATE INDEX IF NOT EXISTS idx_alerts_created_at ON alerts (created_at)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_alerts_transaction ON alerts (transaction_id)")
        conn.commit()

_init_db()

def log_alert(transaction_id, rule_triggered, alert_level, risk_score, ml_prob, rule_score,
              recipient, sent=0, status="PENDING", error=""):
    try:
        with sqlite3.connect(DB_PATH) as conn:
            c = conn.cursor()
            c.execute("""
                INSERT INTO alerts (transaction_id, rule_triggered, alert_level, risk_score,
                                    ml_prob, rule_score, recipient, sent, status, error, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                str(transaction_id),
                str(rule_triggered or ""),
                str(alert_level or ""),
                float(risk_score or 0.0),
                float(ml_prob or 0.0),
                float(rule_score or 0.0),
                str(recipient or ""),
                int(1 if sent else 0),
                str(status or ("SENT" if sent else "FAILED")),
                str(error or ""),
                datetime.utcnow().isoformat()
            ))
            conn.commit()
    except Exception as e:
        logger.exception("Failed to log alert")

def get_alerts(limit=200):
    import pandas as pd
    try:
        with sqlite3.connect(DB_PATH) as conn:
            df = pd.read_sql_query(
                "SELECT * FROM alerts ORDER BY id DESC LIMIT ?",
                conn,
                params=(limit,)
            )
        return df
    except Exception:
        logger.exception("Failed to fetch alerts")
        return pd.DataFrame()

def send_email_alert(transaction_details,
                     recipient_email,
                     subject="Fraud Alert",
                     sender_email=None,
                     sender_pass=None,
                     smtp_host=None,
                     smtp_port=None,
                     use_tls=True,
                     use_ssl=False,
                     retries=3,
                     retry_backoff=2.0,
                     timeout=20):
    sender_email = sender_email or EMAIL_USER
    sender_pass  = sender_pass or EMAIL_PASS
    smtp_host    = smtp_host or SMTP_HOST
    smtp_port    = int(smtp_port or SMTP_PORT)

    if not sender_email or not sender_pass:
        return False, "Missing EMAIL_USER or EMAIL_PASS env vars"

    msg = MIMEText(str(transaction_details), "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = sender_email
    msg["To"] = recipient_email
    msg["Date"] = formatdate(localtime=True)

    for attempt in range(1, retries + 1):
        try:
            if use_ssl:
                server = smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=timeout)
            else:
                server = smtplib.SMTP(smtp_host, smtp_port, timeout=timeout)
            with server:
                if use_tls and not use_ssl:
                    server.starttls()
                server.login(sender_email, sender_pass)
                server.sendmail(sender_email, [recipient_email], msg.as_string())
            return True, ""
        except Exception as e:
            logger.warning(f"Email send attempt {attempt} failed: {e}")
            if attempt < retries:
                time.sleep(retry_backoff * attempt)
            else:
                return False, str(e)
