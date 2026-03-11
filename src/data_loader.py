import pandas as pd
import yaml
import os


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_data(config: dict) -> pd.DataFrame:
    file_path = config["data"]["file_path"]
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset not found at: {file_path}\n"
            "Please place your 'phising.csv' file inside the 'data/' folder."
        )
    df = pd.read_csv(file_path)
    print(f"[INFO] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def preprocess(df: pd.DataFrame, target_column: str):
    df = df.dropna().copy()
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Convert labels: -1=legitimate→0, 1=phishing→1
    if set(y.unique()).issubset({-1, 1}):
        y = y.map({-1: 0, 1: 1})

    print(f"[INFO] Legitimate: {(y==0).sum()}, Phishing: {(y==1).sum()}")
    return X, y
