"""Testes da limpeza e do download da base, sem usar a internet."""

import hashlib

import pandas as pd
import pytest

from src.data import clean_data, download_raw_data, split_features_target

CONTENT = b"customerID,Churn\nA,No\n"
SHA256 = hashlib.sha256(CONTENT).hexdigest()


@pytest.fixture
def raw_data():
    return pd.DataFrame(
        {
            "customerID": ["A", "B"],
            "tenure": [0, 10],
            "TotalCharges": [" ", "500.5"],
            "Churn": ["No", "Yes"],
        }
    )


@pytest.fixture
def source_url(tmp_path):
    source = tmp_path / "origem.csv"
    source.write_bytes(CONTENT)
    return source.as_uri()


def test_clean_data_corrige_cobranca_vazia_e_alvo(raw_data):
    cleaned = clean_data(raw_data)
    assert cleaned["TotalCharges"].tolist() == [0.0, 500.5]
    assert cleaned["Churn"].tolist() == [0, 1]


def test_clean_data_nao_altera_a_entrada(raw_data):
    original = raw_data.copy()
    clean_data(raw_data)
    pd.testing.assert_frame_equal(raw_data, original)


def test_clean_data_rejeita_cobranca_vazia_de_cliente_antigo(raw_data):
    raw_data.loc[1, "TotalCharges"] = " "
    with pytest.raises(ValueError, match="TotalCharges"):
        clean_data(raw_data)


@pytest.mark.parametrize("value", ["yes", "Talvez", None])
def test_clean_data_rejeita_alvo_desconhecido(raw_data, value):
    raw_data.loc[1, "Churn"] = value
    with pytest.raises(ValueError, match="Churn"):
        clean_data(raw_data)


def test_split_remove_o_identificador_e_o_alvo(raw_data):
    features, target = split_features_target(clean_data(raw_data))
    assert features.columns.tolist() == ["tenure", "TotalCharges"]
    assert target.tolist() == [0, 1]


def test_download_grava_a_base_conferida(tmp_path, source_url):
    path = download_raw_data(tmp_path / "raw" / "base.csv", source_url, SHA256)
    assert path.read_bytes() == CONTENT


def test_download_nao_grava_arquivo_diferente_do_esperado(tmp_path, source_url):
    path = tmp_path / "base.csv"
    with pytest.raises(ValueError, match="Checksum"):
        download_raw_data(path, source_url, "0" * 64)
    assert not path.exists()


def test_download_confere_mas_nao_substitui_arquivo_existente(tmp_path, source_url):
    path = tmp_path / "base.csv"
    path.write_bytes(b"outro")
    with pytest.raises(ValueError, match="Checksum"):
        download_raw_data(path, source_url, SHA256)
    assert path.read_bytes() == b"outro"
