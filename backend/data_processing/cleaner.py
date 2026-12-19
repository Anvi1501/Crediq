import os
import pandas as pd


def load_raw_data(filepath: str) -> pd.DataFrame:
    """Load raw credit risk dataset from CSV."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Raw data file not found at: {filepath}")
    return pd.read_csv(filepath)


def clean_credit_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the credit risk dataset:
    1. Drop exact duplicate rows.
    2. Remove impossible age and employment length outliers.
    3. Impute missing numerical values using median.
    4. Standardize categorical text formatting.
    """
    df = df.copy()
    initial_rows = len(df)

    # 1. Remove exact duplicates
    df = df.drop_duplicates()

    # 2. Remove impossible outliers
    df = df[df["person_age"] <= 100]
    df = df[(df["person_emp_length"].isna()) | (df["person_emp_length"] <= 60)]

    # 3. Median imputation for missing numerical columns
    emp_median = df["person_emp_length"].median()
    rate_median = df["loan_int_rate"].median()

    df["person_emp_length"] = df["person_emp_length"].fillna(emp_median)
    df["loan_int_rate"] = df["loan_int_rate"].fillna(rate_median)

    # 4. Clean string whitespace in categorical columns
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        df[col] = df[col].str.strip()

    # Reset index cleanly
    df = df.reset_index(drop=True)

    removed_rows = initial_rows - len(df)
    print(f"Cleaning complete: {initial_rows} -> {len(df)} rows ({removed_rows} removed).")
    print(f"Remaining missing values: {df.isnull().sum().sum()}")

    return df


def run_cleaning_pipeline(
    raw_path: str = "data/raw/credit_risk_dataset.csv",
    output_path: str = "data/processed/cleaned_credit_data.csv",
) -> pd.DataFrame:
    """End-to-end cleaning pipeline: load, clean, and save processed CSV."""
    df_raw = load_raw_data(raw_path)
    df_clean = clean_credit_data(df_raw)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_clean.to_csv(output_path, index=False)
    print(f"Saved cleaned dataset to: {output_path}")
    return df_clean


if __name__ == "__main__":
    run_cleaning_pipeline()