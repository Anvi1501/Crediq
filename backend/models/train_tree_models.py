import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from backend.models.preprocessing import build_preprocessor, load_and_prepare_data
from backend.models.train_logistic import calculate_ks_statistic


def evaluate_and_save(name: str, pipeline: Pipeline, X_test, y_test, output_path: str) -> dict:
    """Evaluate a trained pipeline on test data and save it to disk."""
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)

    roc_auc = roc_auc_score(y_test, y_prob)
    ks_stat = calculate_ks_statistic(y_test, y_prob)

    print(f"\n=== {name} Evaluation ===")
    print(f"ROC-AUC Score : {roc_auc:.4f}")
    print(f"KS Statistic  : {ks_stat:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Non-Default (0)", "Default (1)"]))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(pipeline, output_path)
    print(f"Saved model to: {output_path}")

    return {"model": name, "roc_auc": roc_auc, "ks": ks_stat}


def train_tree_models(data_path: str = "data/processed/cleaned_credit_data.csv"):
    """Train, evaluate, and save Random Forest and XGBoost pipelines."""
    X_train, X_test, y_train, y_test = load_and_prepare_data(data_path)

    # 1. Random Forest Pipeline
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X_train)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipeline.fit(X_train, y_train)
    rf_metrics = evaluate_and_save(
        "Random Forest", rf_pipeline, X_test, y_test, "models/random_forest.joblib"
    )

    # 2. XGBoost Pipeline
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = float(neg_count / pos_count)

    xgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X_train)),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    xgb_pipeline.fit(X_train, y_train)
    xgb_metrics = evaluate_and_save(
        "XGBoost", xgb_pipeline, X_test, y_test, "models/xgboost.joblib"
    )

    return [rf_metrics, xgb_metrics]


if __name__ == "__main__":
    train_tree_models()