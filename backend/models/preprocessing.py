import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from backend.feature_engineering.features import add_financial_features

TARGET_COL = "loan_status"
DROP_COLS = ["loan_percent_income"]  # Redundant with engineered loan_to_income_ratio


def load_and_prepare_data(
    filepath: str = "data/processed/cleaned_credit_data.csv",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Load cleaned data, add engineered features, and return stratified train/test splits."""
    df = pd.read_csv(filepath)
    df = add_financial_features(df)

    X = df.drop(columns=[TARGET_COL] + [c for c in DROP_COLS if c in df.columns])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a ColumnTransformer that scales numericals and one-hot encodes categoricals."""
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols),
        ]
    )
    return preprocessor