import os
import joblib
import numpy as np
import pandas as pd

from backend.feature_engineering.features import add_financial_features
from backend.models.preprocessing import DROP_COLS

DEFAULT_MODEL_PATH = "models/xgboost.joblib"
DEFAULT_LGD = 0.45  # Standard Loss Given Default (45%) for unsecured loans


def pd_to_credit_score(
    pd_prob: float,
    base_score: float = 650.0,
    base_odds: float = 20.0,
    pdo: float = 40.0,
    min_score: int = 300,
    max_score: int = 900,
) -> int:
    """
    Convert Probability of Default (PD) to a 300-900 credit score using log-odds scaling.
    Higher score = lower default risk.
    """
    clipped_pd = float(np.clip(pd_prob, 1e-5, 1.0 - 1e-5))
    odds = (1.0 - clipped_pd) / clipped_pd

    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)

    raw_score = offset + factor * np.log(odds)
    return int(np.clip(round(raw_score), min_score, max_score))


def assign_risk_tier(pd_prob: float) -> tuple[str, str]:
    """Map Probability of Default (PD) to a Risk Tier and Loan Decision."""
    if pd_prob < 0.15:
        return "Low Risk", "Approve"
    elif pd_prob < 0.35:
        return "Medium Risk", "Manual Review"
    elif pd_prob < 0.60:
        return "High Risk", "Manual Review (High Scrutiny)"
    else:
        return "Very High Risk", "Reject"


def calculate_expected_loss(pd_prob: float, loan_amnt: float, lgd: float = DEFAULT_LGD) -> float:
    """Calculate Expected Loss: EL = PD * LGD * EAD."""
    return round(float(pd_prob) * float(lgd) * float(loan_amnt), 2)


class CreditRiskScorer:
    """End-to-end scoring engine using the Champion XGBoost pipeline."""

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH, lgd: float = DEFAULT_LGD):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Champion model not found at: {model_path}")
        self.model = joblib.load(model_path)
        self.lgd = lgd

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply engineered features and drop redundant columns."""
        df_feat = add_financial_features(df.copy())
        cols_to_drop = [c for c in DROP_COLS + ["loan_status"] if c in df_feat.columns]
        return df_feat.drop(columns=cols_to_drop)

    def score_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score a DataFrame of borrowers and return results with PD, Score, Tier, Decision, and EL."""
        X = self._prepare_features(df)
        pd_probs = self.model.predict_proba(X)[:, 1]

        results = df.copy()
        results["pd_probability"] = np.round(pd_probs, 4)
        results["credit_score"] = [pd_to_credit_score(p) for p in pd_probs]

        tiers_decisions = [assign_risk_tier(p) for p in pd_probs]
        results["risk_tier"] = [td[0] for td in tiers_decisions]
        results["decision"] = [td[1] for td in tiers_decisions]
        results["expected_loss"] = [
            calculate_expected_loss(p, amt, self.lgd)
            for p, amt in zip(pd_probs, results["loan_amnt"])
        ]
        return results

    def score_single(self, applicant: dict) -> dict:
        """Score a single borrower dictionary and return a structured result."""
        df_single = pd.DataFrame([applicant])
        scored_df = self.score_batch(df_single)
        row = scored_df.iloc[0]

        return {
            "pd_probability": float(row["pd_probability"]),
            "pd_percent": round(float(row["pd_probability"]) * 100, 2),
            "credit_score": int(row["credit_score"]),
            "risk_tier": str(row["risk_tier"]),
            "decision": str(row["decision"]),
            "expected_loss": float(row["expected_loss"]),
        }


if __name__ == "__main__":
    df_sample = pd.read_csv("data/processed/cleaned_credit_data.csv").head(5)
    scorer = CreditRiskScorer()
    scored = scorer.score_batch(df_sample)

    display_cols = [
        "person_income",
        "loan_amnt",
        "loan_grade",
        "pd_probability",
        "credit_score",
        "risk_tier",
        "decision",
        "expected_loss",
    ]
    print("\n=== CREDIQ Sample Risk Scoring Output ===")
    print(scored[display_cols].to_string(index=False))