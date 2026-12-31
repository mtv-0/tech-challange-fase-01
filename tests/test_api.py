"""Testes da API com o modelo salvo em models/."""
import json

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.config import METADATA_PATH
from src.explain import NO_ACTION
from src.schemas import CLIENTE_FICTICIA, INTERNET_EXTRAS

SEM_INTERNET = {
    "InternetService": "No", **dict.fromkeys(INTERNET_EXTRAS, "No internet service")}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_explica_o_risco_e_sugere_acao(client):
    response = client.post("/predict", json=CLIENTE_FICTICIA)
    body = response.json()

    assert response.status_code == 200
    assert body["churn"] is True
    assert body["limiar"] <= body["probabilidade"] <= 1
    assert body["motivos"][0] == "Cliente há 3 meses"
    assert body["acao_sugerida"] != NO_ACTION


def test_predict_nao_sugere_contato_para_cliente_de_baixo_risco(client):
    loyal = {**CLIENTE_FICTICIA, "Contract": "Two year", "tenure": 60,
             "TotalCharges": 4794.0}
    body = client.post("/predict", json=loyal).json()

    assert body["churn"] is False
    assert body["acao_sugerida"] == NO_ACTION
    assert not any("Contrato" in reason for reason in body["motivos"])


@pytest.mark.parametrize("change", [
    {"Contract": "Semanal"}, {"tenure": -1}, {"tenure": 73}, {"campo_extra": 1},
    {"PhoneService": "No", "MultipleLines": "Yes"},
    {"MultipleLines": "No phone service"},
    {"InternetService": "No"},
    {"StreamingTV": "No internet service"},
    {**SEM_INTERNET, "PhoneService": "No", "MultipleLines": "No phone service"},
    {"tenure": 0, "TotalCharges": 100},
])
def test_predict_rejeita_dados_invalidos(client, change):
    response = client.post("/predict", json={**CLIENTE_FICTICIA, **change})
    assert response.status_code == 422


@pytest.mark.parametrize("change", [
    SEM_INTERNET,
    {"PhoneService": "No", "MultipleLines": "No phone service"},
    {"tenure": 0, "TotalCharges": 0},
    {"tenure": 72, "TotalCharges": 5752.8},
])
def test_predict_aceita_combinacoes_que_existem_na_base(client, change):
    response = client.post("/predict", json={**CLIENTE_FICTICIA, **change})
    assert response.status_code == 200


def test_modelo_salvo_tem_qualidade_minima():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    assert metadata["teste"]["auc_roc"] >= 0.80
