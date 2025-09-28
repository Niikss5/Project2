import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import logging

# spark support for optonal if dataset is longer
try:
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import col
    _SPARK_AVAILABLE = True
except Exception:
    _SPARK_AVAILABLE = False

# setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_spark():
    if not _SPARK_AVAILABLE:
        raise RuntimeError("PySpark not installed/available.")
    return SparkSession.builder.appName("FraudDetection").getOrCreate()

def load_data(file_path: str, use_spark: bool=False, keep_spark: bool=False):

    logging.info(f"Loading data from {file_path} (use_spark={use_spark})")
    if use_spark:
        spark = get_spark()
        df_sp = spark.read.csv(file_path, header=True, inferSchema=True)
        if keep_spark:
            return df_sp
        return df_sp.toPandas()
    else:
        return pd.read_csv(file_path)

def feature_engineering(df: pd.DataFrame):

    df = df.copy()
    if 'Amount' in df.columns and 'Time' in df.columns:
        df['Amount_per_hour'] = df['Amount'] / (df['Time']/3600.0 + 1.0)
        df['Log_Amount'] = np.log1p(df['Amount'])
    return df

def add_behavioral_features(df: pd.DataFrame):

    df = df.copy()
    if 'User_ID' in df.columns:
        if 'Amount' in df.columns:
            df['Avg_Amount_User'] = df.groupby('User_ID')['Amount'].transform('mean')
        if 'Time' in df.columns:
            # Approximate transactions per user (simple count)
            df['Trans_last_hour'] = df.groupby('User_ID')['Time'].transform('count')
        else:
            df['Trans_last_hour'] = df.groupby('User_ID')['Amount'].transform('count')
    else:
        df['Trans_last_hour'] = 1
    return df

def preprocess(df: pd.DataFrame, scale=True, smote=True, return_scaler=True):
    df = df.copy()
    y = df['Class'] if 'Class' in df.columns else None
    X = df.drop(columns=['Class'], errors='ignore')

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    scaler = None
    if scale and numeric_cols:
        logging.info(f"Scaling numeric columns: {numeric_cols}")
        scaler = StandardScaler()
        X[numeric_cols] = scaler.fit_transform(X[numeric_cols].astype(float))

    if categorical_cols:
        logging.info(f"Encoding categorical columns: {categorical_cols}")
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)


    X = X.reindex(sorted(X.columns), axis=1)

    if smote and y is not None:
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X, y)
        X = pd.DataFrame(X_res, columns=X.columns)
        y = pd.Series(y_res)
    else:
        # ensure proper types
        X = pd.DataFrame(X, columns=X.columns)
        y = pd.Series(y) if y is not None else None

    if return_scaler:
        return X, y, scaler
    return X, y

def validate_data(df: pd.DataFrame):

    logging.info(f"Dataset shape: {df.shape}")
    missing = df.isnull().sum().sum()
    duplicates = df.duplicated().sum()
    logging.info(f"Missing values: {missing}, Duplicates: {duplicates}")
    return missing, duplicates

if __name__ == "__main__":
    df = load_data("transactions.csv")
    validate_data(df)
    df = feature_engineering(df)
    df = add_behavioral_features(df)
    X, y, scaler = preprocess(df)
    logging.info(f"Final feature matrix shape: {X.shape}")
