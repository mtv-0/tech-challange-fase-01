"""Explica o risco de um cliente pelos coeficientes da Regressão Logística.

A contribuição de cada variável é comparada com a média dos clientes de treino.
Positiva, ela aumenta o risco; negativa, diminui. Os motivos mostram associação
aprendida pelo modelo, não a causa do cancelamento.
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Variáveis que andam juntas são somadas, porque o coeficiente isolado de cada
# uma pode enganar (multicolinearidade).
GROUPS = {
    "contrato": ["Contract"],
    "tempo_de_casa": ["tenure", "TotalCharges"],
    "internet_e_mensalidade": [
        "InternetService", "MonthlyCharges", "StreamingTV", "StreamingMovies"],
    "protecao_e_suporte": [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"],
    "pagamento": ["PaymentMethod", "PaperlessBilling"],
    "telefone": ["PhoneService", "MultipleLines"],
}
# gender, SeniorCitizen, Partner e Dependents influem na previsão, mas não são
# mostrados como motivo: a abordagem não deve se basear no perfil da pessoa.

ACTIONS = {
    "contrato": "Oferecer um plano anual com benefício de fidelidade.",
    "tempo_de_casa": "Fazer um contato de boas-vindas e tirar dúvidas do início.",
    "internet_e_mensalidade": "Revisar o plano e a mensalidade com o cliente.",
    "protecao_e_suporte": "Oferecer um período de teste de suporte e segurança.",
    "pagamento": "Apresentar as formas de pagamento automático.",
    "telefone": "Revisar o plano de telefone com o cliente.",
}
NO_ACTION = "Nenhum contato prioritário agora."


def _contributions(pipeline, X):
    """Soma coeficiente x valor por grupo de variáveis, para cada cliente."""
    model = pipeline.named_steps["model"]
    if not isinstance(model, LogisticRegression):
        raise TypeError("A explicação só funciona com Regressão Logística.")

    prep = pipeline.named_steps["preprocess"]
    transformed = prep.transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    parts = pd.DataFrame(
        transformed * model.coef_[0], columns=prep.get_feature_names_out())

    result = pd.DataFrame(index=parts.index)
    for group, columns in GROUPS.items():
        prefixes = tuple(f"cat__{column}_" for column in columns)
        numeric = {f"num__{column}" for column in columns}
        selected = [name for name in parts.columns
                    if name in numeric or name.startswith(prefixes)]
        result[group] = parts[selected].sum(axis=1)
    return result


def average_contributions(pipeline, X):
    """Contribuição média de cada grupo, usada como ponto de comparação."""
    return _contributions(pipeline, X).mean().to_dict()


def _describe(group, customer):
    """Frase curta sobre a situação do cliente em um grupo de variáveis."""
    if group == "contrato":
        names = {"Month-to-month": "mensal", "One year": "de um ano",
                 "Two year": "de dois anos"}
        return f"Contrato {names[customer['Contract']]}"
    if group == "tempo_de_casa":
        months = customer["tenure"]
        return f"Cliente há {months} {'mês' if months == 1 else 'meses'}"
    if group == "internet_e_mensalidade":
        names = {"Fiber optic": "Internet por fibra", "DSL": "Internet DSL",
                 "No": "Sem internet"}
        price = f"{customer['MonthlyCharges']:.2f}".replace(".", ",")
        return f"{names[customer['InternetService']]}, com mensalidade de {price}"
    if group == "protecao_e_suporte":
        names = {"OnlineSecurity": "segurança online", "OnlineBackup": "backup",
                 "DeviceProtection": "proteção do aparelho",
                 "TechSupport": "suporte técnico"}
        missing = [label for column, label in names.items()
                   if customer[column] == "No"]
        if missing:
            return "Sem " + ", ".join(missing)
        return "Combinação de serviços de proteção e suporte"
    if group == "pagamento":
        names = {"Electronic check": "cheque eletrônico",
                 "Mailed check": "cheque pelo correio",
                 "Bank transfer (automatic)": "transferência automática",
                 "Credit card (automatic)": "cartão de crédito automático"}
        return f"Pagamento por {names[customer['PaymentMethod']]}"
    return "Combinação de serviços de telefone"


def top_reasons(pipeline, X, averages, limit=3):
    """Principais motivos que aumentam o risco de um único cliente.

    Returns
    -------
    list of tuple
        Pares (grupo, descrição), do motivo mais forte ao mais fraco. Fica
        vazia se nada deixar o cliente acima da média.
    """
    difference = _contributions(pipeline, X).iloc[0] - pd.Series(averages)
    # Diferenças muito pequenas não mudam a previsão e não viram motivo.
    strongest = difference[difference > 0.05].sort_values(ascending=False)
    customer = X.iloc[0]
    return [(group, _describe(group, customer)) for group in strongest.index[:limit]]


def suggest_action(reasons, should_contact):
    """Ação ligada ao motivo mais forte, só para quem deve ser contatado."""
    if not should_contact:
        return NO_ACTION
    if not reasons:
        return "Entrar em contato para entender a satisfação do cliente."
    return ACTIONS[reasons[0][0]]
