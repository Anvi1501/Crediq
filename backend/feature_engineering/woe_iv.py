import numpy as np
import pandas as pd
from backend.feature_engineering.features import add_financial_features


def calculate_woe_iv(
    df: pd.DataFrame,
    feature: str,
    target: str = "loan_status",
    bins: int = 5,
) -> tuple[pd.DataFrame, float]:
    """
    Calculate Weight of Evidence (WOE) and Information Value (IV) for a single feature.
    Numerical features are grouped into quantile bins; categorical features use their categories.
    """
    temp = df[[feature, target]].copy()

    # Bin numerical features with many unique values
    if pd.api.types.is_numeric_dtype(temp[feature]) and temp[feature].nunique() > 10:
        temp["bin"] = pd.qcut(temp[feature], q=bins, duplicates="drop")
    else:
        temp["bin"] = temp[feature].astype(str)

    # Count non-defaults (0) and defaults (1) per bin
    grouped = temp.groupby("bin", observed=False)[target].agg(["count", "sum"])
    grouped = grouped.rename(columns={"count": "total", "sum": "defaults"})
    grouped["non_defaults"] = grouped["total"] - grouped["defaults"]

    total_defaults = grouped["defaults"].sum()
    total_non_defaults = grouped["non_defaults"].sum()

    # Small smoothing constant (0.5) prevents division by zero or log(0)
    eps = 0.5
    grouped["dist_non_default"] = (grouped["non_defaults"] + eps) / (
        total_non_defaults + eps * len(grouped)
    )
    grouped["dist_default"] = (grouped["defaults"] + eps) / (
        total_defaults + eps * len(grouped)
    )

    grouped["woe"] = np.log(grouped["dist_non_default"] / grouped["dist_default"])
    grouped["iv"] = (grouped["dist_non_default"] - grouped["dist_default"]) * grouped["woe"]

    iv_total = float(grouped["iv"].sum())
    return grouped[["total", "non_defaults", "defaults", "woe", "iv"]], iv_total


def compute_iv_summary(
    df: pd.DataFrame,
    target: str = "loan_status",
    bins: int = 5,
) -> pd.DataFrame:
    """Compute IV for all features and return a ranked summary table."""
    features = [col for col in df.columns if col != target]
    results = []

    for col in features:
        _, iv = calculate_woe_iv(df, col, target=target, bins=bins)
        if iv < 0.02:
            strength = "Useless"
        elif iv < 0.10:
            strength = "Weak"
        elif iv < 0.30:
            strength = "Medium"
        elif iv < 0.50:
            strength = "Strong"
        else:
            strength = "Suspicious / Very Strong"

        results.append({"feature": col, "iv": round(iv, 4), "predictive_power": strength})

    return pd.DataFrame(results).sort_values(by="iv", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    df = pd.read_csv("data/processed/cleaned_credit_data.csv")
    df = add_financial_features(df)
    iv_table = compute_iv_summary(df)
    print("\n=== CREDIQ Information Value (IV) Summary ===")
    print(iv_table.to_string(index=False))