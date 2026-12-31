# Métricas técnicas e de negócio

## Contexto

No dataset, cerca de **26,5%** dos clientes cancelaram (`Churn = Yes`). A base é desbalanceada: prever sempre "não cancela" gera acurácia alta e utilidade zero para retenção.

## Métrica técnica principal: AUC-ROC

A AUC-ROC mede se o modelo atribui scores maiores aos clientes que de fato cancelaram. Ela é adequada porque:

- não depende de um limiar fixo de 0,5
- permite comparar Regressão Logística, Random Forest e MLP na Etapa 2
- combina bem com uma operação que vai ranquear clientes para uma campanha

**Referência do baseline (Etapa 1):** ver `models/baseline_metrics.json`.

## Métricas técnicas de apoio

| Métrica | Interpretação neste problema |
|---|---|
| **Recall** | Dos clientes que cancelaram, quantos o modelo encontrou |
| **Precision** | Dos clientes marcados como risco, quantos realmente cancelaram |
| **F1** | Equilíbrio entre precision e recall na classe churn |
| **PR-AUC** | Qualidade do ranking na classe minoritária |
| **Acurácia** | Apenas acompanhamento; não decide o campeão |

## Métricas de negócio

1. **Captura nos 20% (principal)**  
   De todos os cancelamentos, quantos estão entre os 20% de clientes com maior risco. Esses clientes entram na fila de retenção. Uma lista aleatória capturaria cerca de 20%, então o modelo precisa superar isso com folga. Contatar 20% da base é uma hipótese do grupo sobre a capacidade da equipe.

2. **Recall de churners**  
   Meta operacional inicial: identificar a maior parte dos cancelamentos reais, mesmo com mais falsos positivos. Uma campanha de retenção costuma ser mais barata do que perder o cliente.

3. **Impacto financeiro aproximado**  
   `clientes_salvos ≈ TP × taxa_sucesso_retencao`  
   `receita_preservada ≈ clientes_salvos × MonthlyCharges × meses_restantes`  
   O custo dos contatos entra como desconto nessa conta. Os valores exatos de custo de oferta e LTV não estão no dataset; o cálculo usa as hipóteses do grupo, descritas no [ML Canvas](ml_canvas.md), e fica como estimativa para a diretoria.

## Limiar de decisão

O baseline usa limiar **0,5** com `class_weight="balanced"`. O modelo campeão não usa pesos, e o limiar dele é **0,28**: o de maior retorno simulado na validação cruzada, com as hipóteses do grupo. A métrica principal de comparação continua sendo a AUC-ROC.

## Onde estão os resultados

- Comparação dos três modelos, por validação cruzada: `models/comparacao_modelos.csv`
- Limiar e resultado final no teste: `models/model_metadata.json`
- Leitura dos resultados: [`notebooks/02_modelagem.ipynb`](../notebooks/02_modelagem.ipynb)
