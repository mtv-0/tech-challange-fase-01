# Model Card: previsão de churn em telecom

## 1. O modelo

| Item | Descrição |
|---|---|
| Nome e versão | Previsão de churn, 1.0.0 |
| Responsáveis | Grupo 23, Tech Challenge da Fase 1 |
| Tipo | Regressão Logística (scikit-learn), com pré-processamento no mesmo `Pipeline` |
| Entrada | 19 dados do cliente: perfil, serviços, contrato e cobrança |
| Saída | Probabilidade de cancelamento, de 0 a 1 |
| Corte | 0,28: a partir dele, a API recomenda o contato |
| Arquivos | `models/churn_model.joblib` e `models/model_metadata.json` |

## 2. Uso pretendido

**Serve para** ordenar os clientes por risco e ajudar a equipe de retenção a decidir quem
procurar primeiro. A decisão final é de uma pessoa.

**Não serve para**
- negar serviço, aumentar preço ou punir clientes;
- explicar a causa de um cancelamento;
- decidir em outra operadora ou país sem treinar e validar com dados locais;
- dizer **quando** o cliente vai cancelar.

## 3. Dados

- **Fonte:** [Telco Customer Churn, IBM](https://github.com/IBM/telco-customer-churn-on-icp4d),
  base pública de exemplo.
- **Volume:** 7.043 clientes, com 26,5% de churn. O treino usou 5.634 e o teste, 1.409.
- **Tratamento:** `TotalCharges` vazio virou 0 em 11 clientes com zero meses de casa, e
  `customerID` foi retirado.
- **Período:** a base não traz datas.

## 4. Desempenho

O modelo e o corte foram escolhidos por validação cruzada no treino. Os números abaixo são
do conjunto de teste, o mesmo do baseline, que não participou dessas escolhas.

| Métrica | Resultado | O que quer dizer |
|---|---|---|
| AUC-ROC | 0,842 | Separa bem quem cancela de quem fica (0,5 seria um palpite) |
| PR-AUC | 0,634 | Resume precisão e recall em todos os cortes (0,265 seria um palpite) |
| Recall | 77,8% | Encontra cerca de 8 em cada 10 clientes que cancelam |
| Precisão | 51,7% | Cerca de metade dos contatos vai para quem ficaria |
| F1 | 0,621 | Equilíbrio entre recall e precisão |
| Captura nos 20% de maior risco | 49,7% | Contatando 1 em cada 5 clientes, alcança metade dos cancelamentos |

Em número de clientes, com o corte de 0,28:

| | Sem alerta | Com alerta |
|---|---|---|
| **Ficou** | 763 | 272 |
| **Cancelou** | 83 | 291 |

O modelo foi treinado sem pesos de classe. Com pesos, o retorno na validação foi praticamente
o mesmo, mas o risco médio previsto subiu para 41,4%, acima do churn real de 26,5%.

Com as hipóteses da campanha, o retorno simulado no teste foi de R$ 25.406, contra
R$ 23.547 com o corte padrão de 0,5.

## 5. Erros por idade e gênero

Medidos no teste, com o corte de 0,28. "Falsos positivos" é a parcela dos clientes que
ficaram, mas foram marcados como risco.

| Grupo | Clientes | Churn real | Risco médio previsto | Recall | Falsos positivos |
|---|---|---|---|---|---|
| Idosos | 222 | 44,1% | 42,0% | 91,8% | 46,8% |
| Não idosos | 1.187 | 23,3% | 23,9% | 72,8% | 23,5% |
| Homens | 722 | 25,1% | 26,8% | 78,5% | 27,0% |
| Mulheres | 687 | 28,1% | 26,7% | 77,2% | 25,5% |

**Idade: há diferença relevante.** Entre os clientes que ficariam, os idosos são marcados
como risco duas vezes mais que os demais. Os idosos realmente cancelam mais nesta base, e o
risco médio previsto acompanha o real nos dois grupos. Mesmo assim, eles receberiam mais
contatos desnecessários. Já entre os não idosos, mais cancelamentos passam sem aviso.

**Gênero: a diferença é pequena,** menos de 2 pontos em recall e em falsos positivos.

O mesmo padrão aparece na validação cruzada, com mais clientes (falsos positivos de 47,4%
entre idosos e 21,7% entre os demais).

**Retirar idade e gênero resolve?** Pouco. Na validação cruzada, a AUC-ROC continuou em
0,846, e os falsos positivos entre idosos caíram só de 47,4% para 43,9%. As outras
variáveis, como contrato e serviços, também carregam essa diferença.

**Cuidados adotados**
- A API não mostra gênero, idade, parceiro nem dependentes entre os motivos, embora eles
  influenciem a previsão.
- O uso previsto é oferecer ajuda ou benefício, nunca restringir.

## 6. Limitações

- **Base de exemplo.** Não representa uma operadora brasileira.
- **Fotografia única.** Sem datas, não dá para medir a antecedência do aviso nem como o
  modelo envelhece.
- **Associação, não causa.** Os motivos mostrados pela API não provam que mudar o contrato
  ou o serviço evitaria a saída.
- **Variáveis que se repetem.** `TotalCharges` tem correlação de 0,83 com `tenure`. Por
  isso, os coeficientes não devem ser lidos um a um. O de `MonthlyCharges`, por exemplo, sai
  negativo, embora quem cancela pague mais. A explicação da API soma essas variáveis em
  grupos.
- **Valores em reais são simulados.** Custo de R$ 50 por contato, 20% de sucesso e 12 meses
  preservados são hipóteses do grupo. O melhor corte variou de 0,14 a 0,77 nos cenários
  testados.
- **Ações sugeridas são regras escritas pelo grupo.** O efeito delas não foi testado.

## 7. Antes de um uso real

1. Treinar e validar com dados da própria operadora, com datas.
2. Fazer uma campanha piloto, com um grupo sem contato para comparação, e medir o custo e a
   chance de sucesso.
3. Decidir com a área de negócio se a diferença entre idosos e não idosos é aceitável.
4. Acompanhar a taxa de churn, o perfil dos clientes e os erros por grupo, e treinar de novo
   quando mudarem.

## 8. Como reproduzir

Rode `python scripts/download_data.py` e depois `python -m src.train`. A seed é 42. Os erros
por grupo ficam em `models/erros_por_grupo.csv`, e o notebook `02_modelagem.ipynb` refaz as
contas da seção 5 na validação cruzada.
