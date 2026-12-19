import os
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from backend.models.preprocessing import load_and_prepare_data
from backend.models.train_logistic import calculate_ks_statistic

MODEL_PATHS = {
    "Logistic Regression": "models/logistic_regression.joblib",
    "Random Forest": "models/random_forest.joblib",
    "XGBoost": "models/xgboost.joblib",
}


def evaluate_all_models(
    data_path: str = "data/processed/cleaned_credit_data.csv",
    reports_dir: str = "reports",
) -> pd.DataFrame:
    """Load all trained models, compare metrics, and save ROC & confusion matrix plots."""
    os.makedirs(reports_dir, exist_ok=True)
    _, X_test, _, y_test = load_and_prepare_data(data_path)

    results = []
    roc_data = {}
    cm_data = {}

    for name, path in MODEL_PATHS.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}. Run training scripts first.")

        pipeline = joblib.load(path)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = pipeline.predict(X_test)

        roc_auc = roc_auc_score(y_test, y_prob)
        ks_stat = calculate_ks_statistic(y_test, y_prob)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        results.append(
            {
                "Model": name,
                "ROC-AUC": round(roc_auc, 4),
                "KS Statistic": round(ks_stat, 4),
                "Default Precision": round(precision, 4),
                "Default Recall": round(recall, 4),
                "Default F1": round(f1, 4),
            }
        )

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, roc_auc)
        cm_data[name] = confusion_matrix(y_test, y_pred)

    # 1. Save comparison table
    comparison_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
    csv_path = os.path.join(reports_dir, "model_comparison.csv")
    comparison_df.to_csv(csv_path, index=False)

    print("\n=== CREDIQ Model Comparison Summary ===")
    print(comparison_df.to_string(index=False))
    print(f"\nSaved comparison table to: {csv_path}")

    # 2. Plot combined ROC curves
    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("CREDIQ — ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    roc_path = os.path.join(reports_dir, "roc_curves.png")
    plt.savefig(roc_path, dpi=150)
    plt.close()
    print(f"Saved ROC curve plot to: {roc_path}")

    # 3. Plot side-by-side confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, cm) in zip(axes, cm_data.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Non-Default", "Default"],
            yticklabels=["Non-Default", "Default"],
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.suptitle("CREDIQ — Confusion Matrix Comparison", fontsize=14, y=1.02)
    plt.tight_layout()
    cm_path = os.path.join(reports_dir, "confusion_matrices.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrices to: {cm_path}")

    return comparison_df


if __name__ == "__main__":
    evaluate_all_models()