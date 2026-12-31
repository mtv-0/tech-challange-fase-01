"""Decisão em reais: retorno de uma campanha de retenção."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CampaignAssumptions:
    """Hipóteses do grupo. Nenhum destes valores vem da base ou do enunciado.

    A base não informa a moeda; as mensalidades são tratadas como reais.
    """

    contact_cost: float = 50.0
    success_rate: float = 0.20
    months_preserved: int = 12


DEFAULT_ASSUMPTIONS = CampaignAssumptions()


def campaign_return(
    y_true, contacted, monthly_charges, assumptions=DEFAULT_ASSUMPTIONS
) -> float:
    """Retorno esperado, em reais, de contatar um grupo de clientes.

    O ganho vem dos clientes que cancelariam e aceitam ficar. O custo é pago
    por todos os contatos, inclusive os de clientes que ficariam de qualquer forma.
    """
    y_true = np.asarray(y_true)
    contacted = np.asarray(contacted, dtype=bool)
    reached_churn = contacted & (y_true == 1)
    revenue_at_risk = np.asarray(monthly_charges)[reached_churn].sum()
    gain = revenue_at_risk * assumptions.months_preserved * assumptions.success_rate
    return float(gain - contacted.sum() * assumptions.contact_cost)


def return_curve(
    y_true, probabilities, monthly_charges, assumptions=DEFAULT_ASSUMPTIONS
) -> pd.DataFrame:
    """Retorno da campanha para cada corte entre 0,01 e 0,99."""
    probabilities = np.asarray(probabilities)
    rows = []
    for threshold in np.round(np.arange(0.01, 1.0, 0.01), 2):
        contacted = probabilities >= threshold
        rows.append(
            {
                "corte": threshold,
                "contatos": int(contacted.sum()),
                "retorno": campaign_return(
                    y_true, contacted, monthly_charges, assumptions
                ),
            }
        )
    return pd.DataFrame(rows)


def best_threshold(curve: pd.DataFrame) -> float:
    """Corte de maior retorno. Em empate, fica o maior, que contata menos gente."""
    best = curve[curve["retorno"] == curve["retorno"].max()]
    return float(best["corte"].max())
