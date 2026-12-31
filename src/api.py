"""API de previsão de churn.

Uso:  python -m uvicorn src.api:app
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.predict import load_model, predict_customer
from src.schemas import Cliente, PrevisaoChurn


@asynccontextmanager
async def lifespan(app):
    """Carrega o modelo na subida; se ele faltar, a API nem inicia."""
    load_model()
    yield


app = FastAPI(
    title="Previsão de churn em telecom",
    description="Calcula o risco de cancelamento, explica os motivos e sugere uma ação.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    """Informa que a API está no ar."""
    return {"status": "ok"}


@app.post("/predict")
def predict(cliente: Cliente) -> PrevisaoChurn:
    """Prevê o risco de um cliente, com os motivos e a ação sugerida."""
    return PrevisaoChurn(**predict_customer(load_model(), cliente.model_dump()))
