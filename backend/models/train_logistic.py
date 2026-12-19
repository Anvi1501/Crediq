import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline

from backend.models.preprocessing import build_preprocessor, load_and_prepare_data


def calculate_ks_statistic(y_true, y_prob) -> float:
    """Calculate Kolmogorov-Smirnov (KS) statistic: max(TPR - FPR)."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def train_logistic_regression(
    data_path: str = "data/processed/cleaned_credit_data.csv",
    model_output_path: str = "models/logistic_regression.joblib",
):
    """Train, evaluate, and save the baseline Logistic Regression pipeline."""
    X_train, X_test, y_train, y_test = load_and_prepare_data(data_path)
    preprocessor = build_preprocessor(X_train)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )

    pipeline.fit(X_train, y_train)

    # Predict probabilities (PD) and class labels
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)

    roc_auc = roc_auc_score(y_test, y_prob)
    ks_stat = calculate_ks_statistic(y_test, y_prob)

    print("\n=== Logistic Regression (Baseline) Evaluation ===")
    print(f"ROC-AUC Score : {roc_auc:.4f}")
    print(f"KS Statistic  : {ks_stat:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Non-Default (0)", "Default (1)"]))

    # Save trained pipeline artifact
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    joblib.dump(pipeline, model_output_path)
    print(f"Saved model to: {model_output_path}")

    return pipeline, {"roc_auc": roc_auc, "ks": ks_stat}


if __name__ == "__main__":
    train_logistic_regression()