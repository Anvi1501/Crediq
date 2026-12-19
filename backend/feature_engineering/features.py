import numpy as np
import pandas as pd


def add_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer domain-specific credit risk ratio features.
    """
    df = df.copy()

    # Avoid division by zero with np.where or small epsilon
    income_safe = df["person_income"].replace(0, np.nan)
    age_safe = df["person_age"].replace(0, np.nan)

    # 1. Loan-to-income ratio
    df["loan_to_income_ratio"] = df["loan_amnt"] / income_safe

    # 2. Annual interest burden relative to income
    df["interest_burden"] = (df["loan_amnt"] * (df["loan_int_rate"] / 100.0)) / income_safe

    # 3. Employment stability relative to age
    df["emp_to_age_ratio"] = df["person_emp_length"] / age_safe

    # 4. Credit history maturity relative to age
    df["credit_history_to_age_ratio"] = df["cb_person_cred_hist_length"] / age_safe

    return df