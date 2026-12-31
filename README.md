# Previsão de churn em telecom | Tech Challenge Fase 1

**Quais clientes estão prestes a cancelar, por que motivo e o que fazer para mantê-los?**

Este projeto prevê o risco de cancelamento de cada cliente de uma operadora de telecomunicações, da análise dos dados até o modelo servido por uma API.

*Pós Tech FIAP, Machine Learning Engineering, turma 13MLET, Grupo 23.*

- **[Parte 1: o que o trabalho pede](#parte-1-o-que-o-trabalho-pede)**, na ordem das etapas do enunciado
- **[Parte 2: além do enunciado](#parte-2-além-do-enunciado)**, com as melhorias que acrescentamos

---

# Parte 1: o que o trabalho pede

| Etapa | O que o enunciado pede | Onde está | Situação |
|---|---|---|---|
| 1 | ML Canvas, com stakeholders e métricas de negócio | [ML Canvas](docs/ml_canvas.md) | Feito |
| 1 | Análise exploratória e modelo inicial (baseline) | [Notebook 01](notebooks/01_eda_e_baseline.ipynb) | Feito |
| 1 | Métrica técnica e métrica de negócio | [Métricas](docs/metricas.md) | Feito |
| 2 | Random Forest, MLPClassifier e validação cruzada | [`src/train.py`](src/train.py) | Feito |
| 2 | Tabela comparativa e modelo campeão salvo | [Comparação](#comparação-dos-modelos) e [`models/`](models) | Feito |
| 3 | Código organizado em módulos | [`src/`](src) | Feito |
| 3 | Testes com pytest (pelo menos dois) | [`tests/`](tests), com 40 testes | Feito |
| 3 | API com `/health` e `/predict` | [`src/api.py`](src/api.py) | Feito |
| 4 | Model Card, com desempenho, limitações e vieses | [Model Card](docs/model_card.md) | Feito |
| 4 | README com instalação e execução | [Como rodar](#como-rodar) | Feito |
| 4 | Vídeo de até 5 minutos, no método STAR | [Roteiro](docs/roteiro_video.md) | **Pendente:** falta gravar |
| Geral | Dependências e seed fixas | [`pyproject.toml`](pyproject.toml) e [`src/config.py`](src/config.py) | Feito |
| Geral | Histórico de commits com o trabalho do grupo | [Commits](https://github.com/mtv-0/tech-challange-fase-01/commits/main/) | **Pendente:** faltam os demais integrantes |

O deploy em nuvem é opcional no enunciado e não foi feito.

## Etapa 1: entendimento e preparação

A base é a [Telco Customer Churn, da IBM](data/README.md), com 7.043 clientes. Destes, 26,5% cancelaram. O tipo de contrato é o que mais separa quem fica de quem sai:

<p align="center">
  <img src="docs/imagens/churn_por_contrato.png" width="60%" alt="Cancelam 42,7% dos clientes no contrato mensal, 11,3% no de um ano e 2,8% no de dois anos">
</p>

O modelo inicial é uma Regressão Logística com `class_weight="balanced"`. No conjunto de teste, teve AUC-ROC de 0,842.

### Métricas

- **Técnica:** AUC-ROC, porque mede a ordenação dos clientes sem depender de um corte. F1, recall, precisão e PR-AUC são apoio. Acurácia engana: dizer que ninguém cancela já acerta 73,5%.
- **Negócio:** percentual dos cancelamentos capturado ao contatar os 20% de clientes com maior risco. Uma lista aleatória capturaria cerca de 20%.

## Etapa 2: modelagem e avaliação

### Comparação dos modelos

Validação cruzada estratificada de 5 partes sobre 80% da base, com seed 42 e as mesmas condições para todos. F1 e recall usam o corte de 0,5.

| Modelo | AUC-ROC (média ± desvio) | PR-AUC | F1 | Recall | Captura nos 20% |
|---|---|---|---|---|---|
| **Regressão Logística** | 0,846 ± 0,013 | 0,662 | 0,592 | 54,3% | 50,8% |
| Random Forest | 0,847 ± 0,009 | 0,662 | 0,569 | 49,0% | 50,9% |
| MLPClassifier | 0,841 ± 0,010 | 0,644 | 0,586 | 52,6% | 50,8% |

**Campeão: Regressão Logística,** treinada sem pesos de classe. Os três empatam: a diferença entre eles é menor que a variação entre as partes da validação. A regra é ficar com o mais simples a até 1 desvio-padrão do melhor. Ele também permite explicar cada previsão.

Os detalhes estão no [notebook 02](notebooks/02_modelagem.ipynb), e os resultados ficam registrados em [`models/`](models).

### Resultado final no teste

Medido nos 1.409 clientes de teste, que não participaram da escolha do modelo nem do corte. O corte é o risco a partir do qual o cliente recebe um alerta: 0,28, [escolhido pelo retorno](#decisão-em-reais).

| Métrica | Resultado |
|---|---|
| AUC-ROC | 0,842 |
| PR-AUC | 0,634 |
| F1 | 0,621 |
| Recall | 77,8% |
| Precisão | 51,7% |
| Captura nos 20% de maior risco | 49,7% |

Em número de clientes:

| | Sem alerta | Com alerta |
|---|---|---|
| **Ficou** | 763 | 272 |
| **Cancelou** | 83 | 291 |

## Etapa 3: engenharia de software e API

A API tem os dois endpoints pedidos:

- `GET /health`: informa se a API está no ar.
- `POST /predict`: recebe os dados de um cliente e devolve a probabilidade de cancelamento. Valores inválidos ou que se contradizem, como streaming sem internet, recebem erro 422.

Os notebooks ficam só com a experimentação. O código usado pela API está em `src/`:

```
data/         base original em raw/ e explicação das colunas
notebooks/    análise exploratória, baseline e comparação dos modelos
scripts/      download da base, treino do baseline e geração do notebook 01
src/
  config.py       caminhos, seed e colunas
  data.py         download conferido, leitura e limpeza
  preprocess.py   pré-processamento
  evaluate.py     métricas e validação cruzada
  business.py     hipóteses da campanha e corte pelo retorno
  train.py        comparação, escolha do campeão e gravação
  explain.py      motivos do risco e ação sugerida
  predict.py      carga do modelo e previsão
  schemas.py      contrato de entrada e saída
  api.py          /health e /predict
models/       baseline, modelo final, corte e tabelas dos experimentos
tests/        testes automatizados
docs/         ML Canvas, métricas, Model Card, roteiro do vídeo e imagens
```

## Etapa 4: documentação e entrega

O [Model Card](docs/model_card.md) traz o uso pretendido, o desempenho, as limitações e os vieses. As principais limitações:

- A base é um exemplo público, sem datas, e não representa uma operadora brasileira.
- Cerca de metade dos alertas vai para clientes que ficariam.
- O modelo aponta associações, não causas.

### Como rodar

É preciso ter Python 3.12 ou superior e Git.

**Mac ou Linux:**

```bash
git clone https://github.com/mtv-0/tech-challange-fase-01.git
cd tech-challange-fase-01
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows, no PowerShell:**

```powershell
git clone https://github.com/mtv-0/tech-challange-fase-01.git
cd tech-challange-fase-01
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Nos comandos a seguir, quem usa Windows troca `python` por `.venv\Scripts\python`.

| Para | Comando |
|---|---|
| Subir a API | `python -m uvicorn src.api:app` |
| Rodar os testes | `python -m pytest` |
| Treinar os três modelos de novo | `python -m src.train` |
| Treinar o baseline de novo | `python scripts/train_baseline.py` |
| Baixar e conferir a base | `python scripts/download_data.py` |
| Abrir os notebooks | `python -m jupyter notebook notebooks/` |

A base e os modelos treinados já vêm no repositório, então a API pode subir direto.

### Exemplo de uso da API

Com a API no ar, abra http://localhost:8000/docs, escolha `POST /predict`, clique em "Try it out" e em "Execute". O exemplo já vem preenchido. No Mac ou Linux, o mesmo envio pelo terminal é:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
  "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No",
  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
  "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 79.9, "TotalCharges": 239.7
}'
```

A resposta está em [API que explica o risco](#api-que-explica-o-risco).

---

# Parte 2: além do enunciado

| Melhoria | O que acrescenta |
|---|---|
| [API que explica o risco](#api-que-explica-o-risco) | Mostra os motivos e sugere uma ação, em vez de só um número |
| [Decisão em reais](#decisão-em-reais) | Escolhe quem contatar pelo retorno da campanha |
| [Erros por idade e gênero](#erros-por-idade-e-gênero) | Mede as diferenças entre grupos, em vez de só citar possíveis vieses |
| [Teste com pesos de classe](#teste-com-pesos-de-classe) | Compara o campeão com a versão que usa os pesos do baseline |
| [Base conferida](data/README.md) | O download verifica se o arquivo é exatamente o que usamos |

## API que explica o risco

Resposta para uma cliente fictícia, com 3 meses de casa e contrato mensal, que aparece como exemplo no `/docs`:

![Resposta da API: risco de 0,7334, três motivos e a sugestão de um contato de boas-vindas](docs/imagens/resposta_api.png)

`churn` é verdadeiro quando a probabilidade alcança o corte (`limiar`).

**Como os motivos são calculados:** a API compara o cliente com a média dos clientes de treino, usando os coeficientes da regressão, e mostra até três grupos de variáveis que mais aumentam o risco. Variáveis que andam juntas, como `tenure` e `TotalCharges`, são somadas. Os motivos são associações, não causas. Gênero, idade, parceiro e dependentes influenciam a previsão, mas não aparecem entre os motivos. A ação sugerida é uma regra escrita pelo grupo para cada motivo, não um resultado do modelo.

## Decisão em reais

O corte escolhido foi **0,28**, o de maior retorno na validação cruzada:

<p align="center">
  <img src="docs/imagens/retorno_por_corte.png" width="60%" alt="O retorno simulado da campanha é maior, 110 mil reais, no corte de 28% de risco">
</p>

A conta usa três **hipóteses do grupo**, que não vêm da base nem do enunciado:

| Hipótese | Valor |
|---|---|
| Custo de cada contato, com a oferta | R$ 50 |
| Chance de um cliente em risco aceitar ficar | 20% |
| Meses de mensalidade preservados | 12 |

Com elas, o retorno simulado nos 1.409 clientes de teste seria:

| Quem contatar | Retorno |
|---|---|
| Clientes com risco a partir de 0,28 | R$ 25.406 |
| Clientes com risco a partir de 0,5, o corte padrão | R$ 23.547 |
| Todos | -R$ 5.134 |

A base não informa a moeda; as mensalidades são tratadas como reais. Os valores ficam em `src/business.py`. O [notebook 02](notebooks/02_modelagem.ipynb) mostra como o corte muda em 9 cenários.

## Erros por idade e gênero

Entre os clientes que ficariam, 46,8% dos idosos são marcados como risco, contra 23,5% dos demais. Entre homens e mulheres, a diferença é menor que 2 pontos. A análise completa está no [Model Card](docs/model_card.md).

## Teste com pesos de classe

Treinar com `class_weight="balanced"`, como no baseline, deu o mesmo resultado prático (R$ 110,4 mil de retorno na validação, contra R$ 110,1 mil), mas elevou o risco médio previsto para 41,4%, com churn real de 26,5%. Por isso o campeão não usa pesos.
