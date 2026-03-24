import os
from sklearn.model_selection import train_test_split

from src.data_loader import load_config, load_data, preprocess
from src.trainer import (
    get_scaler,
    train_xgboost,
    train_mlp,
    evaluate_model,
    save_artifacts,
)


def run_pipeline(config_path: str = "config.yaml"):
    config = load_config(config_path)

    print("=" * 60)
    print("   Phishing Website Detection — Training Pipeline")
    print("=" * 60)

    # Load and preprocess data
    df = load_data(config)
    X, y = preprocess(df, config["data"]["target_column"])

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=y,
    )

    print(f"[INFO] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # Scaling
    scaler = get_scaler(config)
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # =========================
    # Train XGBoost
    # =========================
    print("\n[INFO] Training XGBoost...")
    xgb = train_xgboost(X_train_s, y_train, config)
    evaluate_model(xgb, X_test_s, y_test, "XGBoost")

    # =========================
    # Train ANN (MLP)
    # =========================
    print("\n[INFO] Training ANN (MLP)...")
    ann = train_mlp(X_train_s, y_train, config)
    evaluate_model(ann, X_test_s, y_test, "ANN (MLP)")

    # =========================
    # Save models
    # =========================
    print("\n[INFO] Saving models to artifacts/...")

    os.makedirs("artifacts", exist_ok=True)
    save_artifacts(scaler, xgb, ann, config)

    print("\n" + "=" * 60)
    print("   Pipeline completed successfully!")
    print("=" * 60)
