"""Compara os três modelos exigidos, escolhe o campeão e o corte, e salva tudo.

Uso:  python -m src.train
"""

import json
from dataclasses import asdict

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.business import (
    DEFAULT_ASSUMPTIONS,
    best_threshold,
    campaign_return,
    return_curve,
)
from src.config import (
    COMPARISON_PATH,
    CV_FOLDS,
    GROUP_ERRORS_PATH,
    METADATA_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    RETURN_CURVE_PATH,
    TEST_SIZE,
)
from src.data import clean_data, load_raw_data, split_features_target
from src.evaluate import churn_capture_rate, cross_validate_model, group_errors
from src.explain import average_contributions
from src.preprocess import build_preprocessor


def get_models() -> dict:
    """Os três modelos pedidos no enunciado, do mais simples ao mais complexo.

    Nenhum usa pesos de classe, para que as probabilidades sejam comparáveis e
    reflitam o churn real. A floresta e a rede são contidas contra sobreajuste.
    """
    return {
        "Regressão Logística": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "MLPClassifier": MLPClassifier(
            hidden_layer_sizes=(16,),
            alpha=1.0,
            early_stopping=True,
            max_iter=500,
            random_state=RANDOM_STATE,
        ),
    }


def build_pipeline(model) -> Pipeline:
    """Junta o pré-processamento e o modelo em um só objeto."""
    return Pipeline([("preprocess", build_preprocessor()), ("model", model)])


def split_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Lê, limpa e separa os dados com o mesmo corte do baseline."""
    X, y = split_features_target(clean_data(load_raw_data()))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test


def compare_models(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Validação cruzada estratificada, com as mesmas partes para todos."""
    rows = []
    for name, model in get_models().items():
        scores = cross_validate_model(build_pipeline(model), X, y)
        rows.append(
            {
                "Modelo": name,
                **scores["média"],
                "Desvio AUC-ROC": scores.loc["AUC-ROC", "desvio"],
            }
        )
    return pd.DataFrame(rows)


def choose_champion(results: pd.DataFrame) -> str:
    """Modelo mais simples a até 1 desvio-padrão da maior AUC-ROC.

    ``results`` deve estar ordenado do modelo mais simples ao mais complexo.
    """
    best = results.loc[results["AUC-ROC"].idxmax()]
    minimum = best["AUC-ROC"] - best["Desvio AUC-ROC"]
    return results.loc[results["AUC-ROC"] >= minimum, "Modelo"].iloc[0]


def validation_probabilities(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series):
    """Risco de cada cliente previsto por um modelo que não o viu no treino."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]


def evaluate_on_test(probabilities, y_test, monthly_charges, threshold: float) -> dict:
    """Métricas finais no conjunto de teste, com o corte já escolhido."""
    contacted = probabilities >= threshold
    true_neg, false_pos, false_neg, true_pos = (
        confusion_matrix(y_test, contacted).ravel().tolist()
    )
    return {
        "auc_roc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
        "f1": f1_score(y_test, contacted),
        "recall": recall_score(y_test, contacted),
        "precisao": precision_score(y_test, contacted),
        "captura_20": churn_capture_rate(y_test, probabilities),
        "clientes": len(y_test),
        "contatos": int(contacted.sum()),
        "matriz_confusao": {
            "ficou_sem_alerta": true_neg,
            "ficou_com_alerta": false_pos,
            "cancelou_sem_alerta": false_neg,
            "cancelou_com_alerta": true_pos,
        },
        "retorno": campaign_return(y_test, contacted, monthly_charges),
        "retorno_corte_050": campaign_return(
            y_test, probabilities >= 0.5, monthly_charges
        ),
        "retorno_contatar_todos": campaign_return(
            y_test, probabilities >= 0, monthly_charges
        ),
    }


def errors_by_age_and_gender(
    X: pd.DataFrame, y: pd.Series, probabilities, threshold: float
) -> pd.DataFrame:
    """Erros por idade e gênero, para o Model Card."""
    age = X["SeniorCitizen"].map({0: "Não idosos", 1: "Idosos"})
    gender = X["gender"].map({"Female": "Mulheres", "Male": "Homens"})
    return pd.concat(
        [group_errors(y, probabilities, threshold, groups) for groups in (age, gender)],
        ignore_index=True,
    )


def main() -> None:
    """Escolhe modelo e corte só com o treino, avalia no teste e grava tudo."""
    X_train, X_test, y_train, y_test = split_data()

    results = compare_models(X_train, y_train)
    champion = choose_champion(results)
    print(results.round(3).to_string(index=False))
    print(f"\nCampeão: {champion}")

    pipeline = build_pipeline(get_models()[champion])
    validation = validation_probabilities(pipeline, X_train, y_train)
    curve = return_curve(y_train, validation, X_train["MonthlyCharges"])
    threshold = best_threshold(curve)

    pipeline.fit(X_train, y_train)
    test_probabilities = pipeline.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_on_test(
        test_probabilities, y_test, X_test["MonthlyCharges"], threshold
    )
    print(f"Corte de maior retorno na validação: {threshold:.2f}")
    print(json.dumps(test_metrics, indent=2))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    results.to_csv(COMPARISON_PATH, index=False, lineterminator="\n")
    curve.round(2).to_csv(RETURN_CURVE_PATH, index=False, lineterminator="\n")
    errors_by_age_and_gender(X_test, y_test, test_probabilities, threshold).to_csv(
        GROUP_ERRORS_PATH, index=False, lineterminator="\n"
    )
    metadata = {
        "modelo": champion,
        "corte": threshold,
        "hipoteses": asdict(DEFAULT_ASSUMPTIONS),
        "teste": test_metrics,
        "contribuicoes_medias": average_contributions(pipeline, X_train),
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Modelo salvo em {MODEL_PATH}")


if __name__ == "__main__":
    main()
