"""Contrato de entrada e saída da API, validado pelo Pydantic."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

YesNo = Literal["Yes", "No"]
InternetExtra = Literal["Yes", "No", "No internet service"]
INTERNET_EXTRAS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies"]

# Maior tempo de casa na base. Acima disso, o modelo não tem exemplos.
MAX_TENURE = 72

# Cliente fictícia usada no /docs, nos testes e no roteiro do vídeo.
CLIENTE_FICTICIA = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 79.9,
    "TotalCharges": 239.7,
}


class Cliente(BaseModel):
    """Dados do cliente, com os mesmos nomes e valores da base Telco."""

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"examples": [CLIENTE_FICTICIA]})

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(
        ge=0, le=MAX_TENURE, description="Meses como cliente, até o máximo da base")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetExtra
    OnlineBackup: InternetExtra
    DeviceProtection: InternetExtra
    TechSupport: InternetExtra
    StreamingTV: InternetExtra
    StreamingMovies: InternetExtra
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0, allow_inf_nan=False)
    TotalCharges: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def recusa_dados_contraditorios(self):
        """Recusa combinações que não existem na base nem fazem sentido."""
        if self.PhoneService == "No" and self.InternetService == "No":
            raise ValueError("O cliente precisa ter telefone ou internet.")

        if (self.PhoneService == "No") != (self.MultipleLines == "No phone service"):
            raise ValueError("MultipleLines não combina com PhoneService.")

        for extra in INTERNET_EXTRAS:
            without_internet = getattr(self, extra) == "No internet service"
            if (self.InternetService == "No") != without_internet:
                raise ValueError(f"{extra} não combina com InternetService.")

        if self.tenure == 0 and self.TotalCharges > 0:
            raise ValueError("Cliente com tenure 0 ainda não tem TotalCharges.")
        return self


class PrevisaoChurn(BaseModel):
    """Risco previsto, explicação e sugestão para a equipe de retenção."""

    churn: bool = Field(description="Verdadeiro se vale a pena contatar o cliente")
    probabilidade: float = Field(description="Probabilidade de cancelamento, de 0 a 1")
    limiar: float = Field(description="Corte de maior retorno, escolhido no treino")
    motivos: list[str] = Field(description="O que mais aumenta o risco, em ordem")
    acao_sugerida: str
