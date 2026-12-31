"""Gera o notebook da Etapa 1 (EDA + baseline)."""

from pathlib import Path

import nbformat as nbf

NOTEBOOK_PATH = (
    Path(__file__).resolve().parents[1] / "notebooks" / "01_eda_e_baseline.ipynb"
)


def md(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(source.strip() + "\n")


def code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip() + "\n")


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    nb["cells"] = [
        md(
            """
# Etapa 1 — EDA e baseline de churn

Este notebook cobre o entendimento do problema, a análise exploratória, a definição de métricas e o baseline de **Regressão Logística**.

O código produtivo de carga, limpeza e pré-processamento fica em `src/`. Aqui o foco é experimentação e interpretação.
"""
        ),
        code(
            """
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FIGURES_DIR, RANDOM_STATE, TEST_SIZE
from src.data import clean_data, load_raw_data, split_features_target
from src.preprocess import build_preprocessor

np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", palette="deep")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_columns", 50)

print(f"Seed fixada: {RANDOM_STATE}")
print(f"Pasta do projeto: {ROOT.name}")
"""
        ),
        md(
            """
## 1. Problema de negócio

A operadora precisa classificar clientes com risco de cancelamento. O modelo deve ranquear a base para a equipe de retenção agir antes do churn.

- **Tarefa:** classificação binária (`Churn`)
- **Métrica técnica principal:** AUC-ROC
- **Métrica de negócio:** recall de churners
- Detalhes: `docs/ml_canvas.md` e `docs/metricas.md`
"""
        ),
        md("## 2. Carga e visão geral"),
        code(
            """
raw = load_raw_data()
print(f"Linhas: {raw.shape[0]:,} | Colunas: {raw.shape[1]}")
raw.head()
"""
        ),
        code(
            """
resumo = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "nulos": raw.isna().sum(),
    "unicos": raw.nunique(),
    "exemplo": [raw[c].iloc[0] for c in raw.columns],
})
resumo
"""
        ),
        md(
            """
### Qualidade dos dados

Não há nulos explícitos, mas `TotalCharges` veio como texto. Os 11 valores em branco pertencem a clientes com `tenure = 0` (ainda não completaram o primeiro ciclo de cobrança).
"""
        ),
        code(
            """
total_charges_num = pd.to_numeric(raw["TotalCharges"], errors="coerce")
problemas = raw.loc[total_charges_num.isna(), ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]]
print(f"TotalCharges não numéricos: {len(problemas)}")
print(f"customerID duplicados: {raw['customerID'].duplicated().sum()}")
print(f"linhas duplicadas: {raw.duplicated().sum()}")
problemas
"""
        ),
        md("## 3. Variável alvo"),
        code(
            """
churn_counts = raw["Churn"].value_counts()
churn_rate = (raw["Churn"] == "Yes").mean()
print(churn_counts)
print(f"Taxa de churn: {churn_rate:.1%}")

fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(data=raw, x="Churn", ax=ax)
ax.set_title("Distribuição de Churn")
ax.set_xlabel("Cancelou?")
ax.set_ylabel("Clientes")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "churn_distribuicao.png", dpi=120)
plt.show()
"""
        ),
        md(
            """
A base é desbalanceada: cerca de **26,5%** cancelaram. Um modelo que sempre prevê "não cancela" teria acurácia próxima de 73,5% e recall zero na classe de interesse. Por isso a acurácia não será a métrica principal.
"""
        ),
        code(
            """
df = clean_data(raw)
mensalidades = df["MonthlyCharges"]
cancelou = df["Churn"] == 1
total = mensalidades.sum()
perdido = mensalidades[cancelou].sum()
print(f"Cobranças mensais de todos os clientes: {total:,.0f}".replace(",", "."))
print(f"Cobranças mensais de quem cancelou: {perdido:,.0f}".replace(",", "."), f"({perdido / total:.1%})")
print(f"Mensalidade média de quem cancelou: {mensalidades[cancelou].mean():.2f}")
"""
        ),
        md(
            """
Quem cancelou era 26,5% dos clientes, mas **30,5% das cobranças mensais**: 139 mil de 456 mil. Cada um pagava em média 74,44 por mês. A base não informa a moeda.
"""
        ),
        md("## 4. Variáveis numéricas"),
        code(
            """
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
df[num_cols].describe().T
"""
        ),
        code(
            """
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, num_cols):
    sns.histplot(data=df, x=col, hue="Churn", bins=30, kde=True, ax=ax, stat="density", common_norm=False)
    ax.set_title(col)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "numericas_por_churn.png", dpi=120)
plt.show()

df.groupby("Churn")[num_cols].median().rename(index={0: "Não", 1: "Sim"})
"""
        ),
        md(
            """
Clientes que cancelam têm **tenure bem menor** (mediana 10 meses contra 38) e **mensalidade maior**. `TotalCharges` acompanha o tempo de casa, então não deve ser lido isoladamente.
"""
        ),
        code(
            """
df[num_cols].corr().round(2)
"""
        ),
        md(
            """
A correlação confirma: `TotalCharges` anda junto com `tenure` (0,83). Essa repetição pouco atrapalha a previsão, mas torna arriscado interpretar sozinho o coeficiente de cada uma.
"""
        ),
        md("## 5. Variáveis categóricas e taxa de churn"),
        code(
            """
def taxa_churn(coluna: str) -> pd.DataFrame:
    tabela = (
        raw.groupby(coluna)["Churn"]
        .apply(lambda s: (s == "Yes").mean())
        .rename("taxa_churn")
        .to_frame()
    )
    tabela["clientes"] = raw[coluna].value_counts()
    return tabela.sort_values("taxa_churn", ascending=False)

for coluna in ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity"]:
    print(f"\\n=== {coluna} ===")
    display(taxa_churn(coluna).style.format({"taxa_churn": "{:.1%}"}))
"""
        ),
        code(
            """
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
pares = [
    ("Contract", axes[0, 0]),
    ("InternetService", axes[0, 1]),
    ("PaymentMethod", axes[1, 0]),
    ("tenure_bin", axes[1, 1]),
]
plot_df = raw.copy()
plot_df["tenure_bin"] = pd.cut(
    plot_df["tenure"],
    bins=[-1, 6, 12, 24, 48, 72],
    labels=["0-6", "7-12", "13-24", "25-48", "49-72"],
)
plot_df["Churn_flag"] = (plot_df["Churn"] == "Yes").astype(int)

for coluna, ax in pares:
    ordem = (
        plot_df.groupby(coluna, observed=False)["Churn_flag"].mean().sort_values(ascending=False).index
    )
    sns.barplot(data=plot_df, x=coluna, y="Churn_flag", order=ordem, ax=ax, errorbar=None)
    ax.set_title(f"Taxa de churn por {coluna}")
    ax.set_ylabel("Taxa de churn")
    ax.tick_params(axis="x", rotation=20)

fig.tight_layout()
fig.savefig(FIGURES_DIR / "taxa_churn_categoricas.png", dpi=120)
plt.show()
"""
        ),
        md(
            """
### Quais variáveis mais separam os clientes

Para cada variável categórica, a tabela compara o grupo que menos cancela com o que mais cancela.
"""
        ),
        code(
            """
categoricas = [c for c in df.columns if c not in num_cols + ["customerID", "Churn"]]
taxas = {c: df.groupby(c)["Churn"].mean().mul(100) for c in categoricas}
separacao = pd.DataFrame({
    "menor taxa (%)": {c: t.min() for c, t in taxas.items()},
    "maior taxa (%)": {c: t.max() for c, t in taxas.items()},
})
separacao["diferença (pontos)"] = separacao["maior taxa (%)"] - separacao["menor taxa (%)"]
separacao.sort_values("diferença (pontos)", ascending=False).round(1)
"""
        ),
        md(
            """
A tabela olha uma variável de cada vez, então parte da diferença pode vir de outra que anda junto. São associações: não provam que mudar o contrato ou o pagamento evitaria a saída.
"""
        ),
        md(
            """
### Principais achados da EDA

- Contrato **mês a mês**: churn ~42,7%; contrato de **2 anos**: ~2,8%
- **Fibra óptica**: churn ~41,9%; clientes sem internet: ~7,4%
- **Electronic check**: churn ~45,3%
- Sem **TechSupport** ou **OnlineSecurity**: churn ~42%
- Tenure **0–6 meses**: churn ~52,9%; **49–72 meses**: ~9,5%
- `gender` e `PhoneService` quase não separam as classes
- Idosos (`SeniorCitizen = 1`) cancelam mais (~41,7% vs ~23,6%)
"""
        ),
        md("## 6. Preparação para o baseline"),
        code(
            """
X, y = split_features_target(df)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print(f"Treino: {X_train.shape} | Teste: {X_test.shape}")
print(f"Churn treino: {y_train.mean():.1%} | Churn teste: {y_test.mean():.1%}")
X.head()
"""
        ),
        md(
            """
## 7. Baseline — Regressão Logística

O pipeline aplica `StandardScaler` nas numéricas, one-hot nas categóricas e `LogisticRegression` com `class_weight="balanced"` e seed 42.
"""
        ),
        code(
            """
baseline = Pipeline(
    steps=[
        ("preprocess", build_preprocessor()),
        (
            "model",
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
                class_weight="balanced",
            ),
        ),
    ]
)
baseline.fit(X_train, y_train)

y_proba = baseline.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.5).astype(int)

metricas = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall": recall_score(y_test, y_pred),
    "f1": f1_score(y_test, y_pred),
    "roc_auc": roc_auc_score(y_test, y_proba),
    "pr_auc": average_precision_score(y_test, y_proba),
}
pd.Series(metricas).map(lambda v: round(v, 4))
"""
        ),
        code(
            """
print(classification_report(y_test, y_pred, target_names=["Não churn", "Churn"], digits=3))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Não churn", "Churn"], ax=axes[0], colorbar=False
)
axes[0].set_title("Matriz de confusão — baseline")
RocCurveDisplay.from_predictions(y_test, y_proba, ax=axes[1])
axes[1].set_title("Curva ROC — baseline")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "baseline_avaliacao.png", dpi=120)
plt.show()
"""
        ),
        code(
            """
feature_names = baseline.named_steps["preprocess"].get_feature_names_out()
coefs = pd.Series(baseline.named_steps["model"].coef_[0], index=feature_names).sort_values()

fig, ax = plt.subplots(figsize=(8, 6))
extremos = pd.concat([coefs.head(8), coefs.tail(8)])
extremos.plot(kind="barh", ax=ax, color=["#4C78A8" if v < 0 else "#E45756" for v in extremos])
ax.set_title("Coeficientes mais influentes — Regressão Logística")
ax.set_xlabel("Coeficiente (após padronização / one-hot)")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "baseline_coeficientes.png", dpi=120)
plt.show()

print("Reduzem o score de churn:")
print(coefs.head(8).round(3))
print("\\nAumentam o score de churn:")
print(coefs.tail(8).round(3))
"""
        ),
        md(
            """
## 8. Leitura do baseline

No teste estratificado, o baseline ficou em torno de:

- **AUC-ROC ≈ 0,84** — ranking razoável para um primeiro modelo linear
- **Recall ≈ 0,78** — encontra a maior parte dos churners
- **Precision ≈ 0,50** — metade dos alertas são falsos positivos
- **F1 ≈ 0,61**

Isso é coerente com o objetivo de negócio: preferimos capturar quem vai cancelar, aceitando uma fila de retenção maior. Os coeficientes reforçam a EDA: tenure alto e contrato longo reduzem o risco; fibra e contrato mensal aumentam.

A Etapa 2 deve repetir o mesmo protocolo com Random Forest e MLP e comparar as métricas definidas em `docs/metricas.md`.
"""
        ),
        md(
            """
## 9. Como reproduzir

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/train_baseline.py
```
"""
        ),
    ]
    return nb


def main() -> None:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build(), NOTEBOOK_PATH)
    print(f"Notebook gerado em {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
