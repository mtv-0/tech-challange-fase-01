"""Carga do modelo e previsão para um cliente."""
import json
from dataclasses import dataclass
from functools import lru_cache

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import METADATA_PATH, MODEL_PATH
from src.explain import suggest_action, top_reasons


@dataclass(frozen=True)
class ChurnModel:
    """Pipeline treinado e as informações gravadas junto dele."""

    pipeline: Pipeline
    threshold: float
    averages: dict


@lru_cache(maxsize=1)
def load_model():
    """Lê o modelo do disco uma única vez e o mantém em memória."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return ChurnModel(
        pipeline=joblib.load(MODEL_PATH),
        threshold=metadata["corte"],
        averages=metadata["contribuicoes_medias"],
    )


def predict_customer(model, customer):
    """Calcula o risco de um cliente e explica o resultado.

    Parameters
    ----------
    model : ChurnModel
        Modelo devolvido por ``load_model``.
    customer : dict
        Dados do cliente, com as mesmas colunas usadas no treino.
    """
    X = pd.DataFrame([customer])
    probability = float(model.pipeline.predict_proba(X)[0, 1])
    churn = probability >= model.threshold
    reasons = top_reasons(model.pipeline, X, model.averages)
    return {
        "churn": churn,
        "probabilidade": round(probability, 4),
        "limiar": model.threshold,
        "motivos": [description for _, description in reasons],
        "acao_sugerida": suggest_action(reasons, churn),
    }
