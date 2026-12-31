"""Métricas técnicas e de negócio, medidas por validação cruzada."""

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import CONTACT_RATE, CV_FOLDS, RANDOM_STATE


def churn_capture_rate(y_true, y_score, contact_rate=CONTACT_RATE) -> float:
    """Fração dos cancelamentos que está entre os clientes de maior risco.

    Parameters
    ----------
    y_true : array-like
        Alvo real, com 1 para quem cancelou.
    y_score : array-like
        Risco previsto; quanto maior, mais provável o cancelamento.
    contact_rate : float
        Fatia da base que será contatada, maior que 0 e até 1.
    """
    if not 0 < contact_rate <= 1:
        raise ValueError("contact_rate deve ser maior que 0 e no máximo 1.")

    y_true = np.asarray(y_true)
    if y_true.sum() == 0:
        raise ValueError("Não há cancelamentos em y_true.")

    n_contacts = int(np.ceil(len(y_true) * contact_rate))
    highest_risk = np.argsort(-np.asarray(y_score), kind="stable")[:n_contacts]
    return float(y_true[highest_risk].sum() / y_true.sum())


SCORING = {
    "AUC-ROC": "roc_auc",
    "PR-AUC": "average_precision",
    "F1": "f1",
    "Recall": "recall",
    "Precisão": "precision",
    "Acurácia": "accuracy",
    "Captura nos 20%": make_scorer(
        churn_capture_rate, response_method="predict_proba"
    ),
}


def group_errors(y_true, probabilities, threshold: float, groups) -> pd.DataFrame:
    """Compara os erros do modelo entre grupos de clientes.

    Parameters
    ----------
    y_true, probabilities : array-like
        Alvo real e risco previsto.
    threshold : float
        Corte a partir do qual o cliente é contatado.
    groups : array-like
        Grupo de cada cliente, na mesma ordem.
    """
    data = pd.DataFrame(
        {
            "grupo": np.asarray(groups),
            "real": np.asarray(y_true),
            "risco": np.asarray(probabilities),
        }
    )
    data["contatado"] = data["risco"] >= threshold

    rows = []
    for name, group in data.groupby("grupo"):
        churned = group["real"] == 1
        rows.append(
            {
                "Grupo": name,
                "Clientes": len(group),
                "Churn real": churned.mean(),
                "Risco médio previsto": group["risco"].mean(),
                "Recall": group.loc[churned, "contatado"].mean(),
                "Falsos positivos": group.loc[~churned, "contatado"].mean(),
                "Precisão": group.loc[group["contatado"], "real"].mean(),
            }
        )
    return pd.DataFrame(rows)


def cross_validate_model(model, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Avalia um modelo e devolve média e desvio de cada métrica."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(model, X, y, cv=cv, scoring=SCORING)
    return pd.DataFrame(
        {
            name: {
                "média": scores[f"test_{name}"].mean(),
                "desvio": scores[f"test_{name}"].std(),
            }
            for name in SCORING
        }
    ).T
