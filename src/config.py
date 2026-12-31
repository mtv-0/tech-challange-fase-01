"""Constantes do projeto: caminhos, seed e listas de features."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Fatia da base que a equipe de retenção consegue contatar por campanha.
CONTACT_RATE = 0.2

TARGET_COL = "Churn"
ID_COL = "customerID"

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telco_clean.csv"
BASELINE_MODEL_PATH = PROJECT_ROOT / "models" / "baseline_logreg.joblib"
BASELINE_METRICS_PATH = PROJECT_ROOT / "models" / "baseline_metrics.json"
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
COMPARISON_PATH = PROJECT_ROOT / "models" / "comparacao_modelos.csv"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
RETURN_CURVE_PATH = PROJECT_ROOT / "models" / "curva_retorno.csv"
GROUP_ERRORS_PATH = PROJECT_ROOT / "models" / "erros_por_grupo.csv"
FIGURES_DIR = PROJECT_ROOT / "notebooks" / "figures"

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATA_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
