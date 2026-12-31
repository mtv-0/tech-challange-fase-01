"""Testes da decisão em reais."""

import json

import numpy as np
import pytest

from src.business import (
    CampaignAssumptions,
    best_threshold,
    campaign_return,
    return_curve,
)
from src.config import METADATA_PATH
from src.train import evaluate_on_test

ASSUMPTIONS = CampaignAssumptions(contact_cost=50, success_rate=0.2, months_preserved=12)


def test_retorno_soma_ganho_e_desconta_todos_os_contatos():
    # Ganho: 100 x 12 meses x 20% = 240. Custo: 2 contatos x 50 = 100.
    result = campaign_return([1, 0, 1], [True, True, False], [100, 80, 90], ASSUMPTIONS)
    assert result == pytest.approx(140)


def test_corte_separa_quem_vale_a_pena_contatar():
    curve = return_curve([1, 1, 0, 0], [0.8, 0.6, 0.3, 0.1], [100] * 4, ASSUMPTIONS)
    assert best_threshold(curve) == 0.6


def test_avaliacao_final_conta_acertos_e_erros():
    metrics = evaluate_on_test(
        np.array([0.9, 0.2, 0.8, 0.7, 0.1]), np.array([1, 1, 0, 0, 0]), [100] * 5, 0.5
    )
    assert metrics["matriz_confusao"] == {
        "ficou_sem_alerta": 1,
        "ficou_com_alerta": 2,
        "cancelou_sem_alerta": 1,
        "cancelou_com_alerta": 1,
    }


def test_corte_salvo_e_uma_probabilidade():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    assert 0 < metadata["corte"] < 1
