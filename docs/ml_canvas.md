# ML Canvas — Predição de Churn

## 1. Problema de negócio

Uma operadora de telecomunicações perde clientes em ritmo acelerado. A diretoria precisa identificar, com antecedência, quem tem maior risco de cancelar o contrato para acionar retenção (oferta, upgrade, contato humano) antes do churn.

Na base, 1.869 dos 7.043 clientes cancelaram (26,5%). Eles somavam 139 mil dos 456 mil em cobranças mensais, ou 30,5%.

**Decisão apoiada pelo modelo:** priorizar a fila de retenção com os clientes de maior propensão de cancelamento. O modelo sugere a ordem; a oferta e o contato continuam sendo decisão de pessoas.

## 2. Stakeholders

| Papel | Interesse |
|---|---|
| Diretoria / Finanças | Reduzir perda de receita recorrente e saber se a campanha custa menos do que preserva |
| Retenção / CRM | Receber uma lista acionável de clientes em risco |
| Atendimento | Entender motivos associados ao cancelamento |
| Ciência de dados / engenharia | Entregar um score reproduzível via API |
| Cliente final | Receber oferta pertinente, sem abordagem excessiva |

## 3. Tarefa de ML

Classificação binária supervisionada:

- **Alvo:** `Churn` (Yes = 1, No = 0)
- **Unidade:** um cliente
- **Saída esperada:** probabilidade de churn e classe prevista

## 4. Dados

- Fonte: Telco Customer Churn (IBM), 7.043 registros e 21 colunas
- Features: perfil do cliente, serviços, contrato e cobrança
- Qualidade conhecida: 11 valores em branco em `TotalCharges`, todos com `tenure = 0`
- Fora do modelo: `customerID`, que só identifica o cliente
- Limitação: base fictícia e estática; não há série temporal, moeda nem custo real de retenção. Não dá para medir com quanta antecedência o modelo acerta

## 5. Custo dos erros

| Erro | O que acontece | Custo |
|---|---|---|
| Falso positivo | Contatamos alguém que ficaria | Contato e, talvez, um desconto desnecessário |
| Falso negativo | O cliente sai sem ser procurado | Perda da mensalidade: em média 74,44 por mês entre quem cancelou |

O falso negativo tende a custar mais, por isso o recall importa.

**Hipóteses do grupo**, porque a base e o enunciado não trazem esses valores:

- cada contato custa R$ 50, já com a oferta
- 20% dos clientes em risco aceitam ficar
- quem fica mantém a mensalidade por 12 meses
- a equipe consegue contatar 20% da base por campanha

Em uma operadora real, esses valores seriam medidos em uma campanha piloto. Com eles, o retorno de uma campanha é:

`retorno = mensalidades de quem cancelaria × meses preservados × chance de sucesso − contatos × custo`

O corte do modelo é o que dá o maior retorno nessa conta: 0,28.

## 6. Métricas

Detalhamento em [`docs/metricas.md`](metricas.md).

| Tipo | Métrica | Por quê |
|---|---|---|
| Técnica principal | AUC-ROC | Mede a capacidade de ranquear churners acima de não churners, independente do limiar |
| Técnica de apoio | F1, Recall, Precision, PR-AUC | A classe positiva é minoria (~26,5%) |
| Negócio principal | Captura nos 20%: parcela dos cancelamentos que está entre os 20% de clientes com maior risco | Traduz o modelo em clientes que a equipe consegue alcançar |
| Negócio | Recall de churners | Cada churner não detectado é uma chance perdida de retenção |
| Negócio | Taxa de churn e ticket médio | Traduz o score em impacto financeiro aproximado |

A acurácia sozinha **não** foi usada para escolher o modelo: um classificador que sempre prevê "não cancela" já acerta cerca de 73,5%.

## 7. Baseline

Regressão Logística (Scikit-Learn) com pré-processamento em pipeline, seed `42` e `class_weight="balanced"` para compensar o desbalanceamento.

Resultados no conjunto de teste (20% estratificado) estão em `models/baseline_metrics.json` e no notebook `notebooks/01_eda_e_baseline.ipynb`.

## 8. Restrições e riscos

- O modelo aponta associação, não causa
- Variáveis como `gender` e `SeniorCitizen` devem ser monitoradas para viés
- Falso positivo gera custo de oferta; falso negativo gera perda do cliente
- A API recebe as mesmas colunas usadas no treino e recusa dados que se contradizem
- Os erros por idade e gênero estão no [Model Card](model_card.md)

## 9. Critério de sucesso da Fase 1

1. Baseline documentado e reproduzível
2. Comparação com árvore/ensemble e MLP
3. Modelo campeão servido em FastAPI (`/health` e `/predict`)
4. Testes mínimos com pytest e Model Card
