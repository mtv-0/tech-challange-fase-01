"""Testes das métricas e da escolha do campeão."""

import joblib
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, MODEL_PATH
from src.evaluate import churn_capture_rate, group_errors
from src.train import choose_champion


def test_captura_conta_os_clientes_de_maior_risco():
    y_true = [1, 0, 0, 1, 0]
    y_score = [0.9, 0.1, 0.2, 0.3, 0.4]
    assert churn_capture_rate(y_true, y_score, contact_rate=0.2) == 0.5
    assert churn_capture_rate(y_true, y_score, contact_rate=1) == 1.0


@pytest.mark.parametrize("contact_rate", [0, 1.5])
def test_captura_rejeita_fatia_invalida(contact_rate):
    with pytest.raises(ValueError, match="contact_rate"):
        churn_capture_rate([1, 0], [0.9, 0.1], contact_rate)


def test_captura_rejeita_base_sem_cancelamentos():
    with pytest.raises(ValueError, match="cancelamentos"):
        churn_capture_rate([0, 0], [0.9, 0.1])


def test_erros_por_grupo_separa_recall_e_falsos_positivos():
    errors = group_errors(
        [1, 1, 0, 0], [0.9, 0.1, 0.8, 0.2], 0.5, ["A", "A", "B", "A"]
    ).set_index("Grupo")
    assert errors.loc["A", "Recall"] == 0.5
    assert errors.loc["A", "Falsos positivos"] == 0
    assert errors.loc["B", "Falsos positivos"] == 1


@pytest.mark.parametrize(
    ("auc_simples", "campeao"), [(0.84, "simples"), (0.80, "complexo")]
)
def test_campeao_e_o_mais_simples_em_empate(auc_simples, campeao):
    results = pd.DataFrame(
        {
            "Modelo": ["simples", "complexo"],
            "AUC-ROC": [auc_simples, 0.85],
            "Desvio AUC-ROC": [0.01, 0.01],
        }
    )
    assert choose_champion(results) == campeao


def test_modelo_salvo_usa_as_colunas_do_projeto():
    model = joblib.load(MODEL_PATH)
    assert set(model.feature_names_in_) == set(FEATURE_COLUMNS)
