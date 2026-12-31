# Próximos passos do grupo

As etapas de análise, modelagem, API e documentação estão prontas. Falta gravar o vídeo, com base no [roteiro](roteiro_video.md).

## Etapa 2 — Modelagem e avaliação

- [x] Treinar Random Forest (ou outro ensemble) com o mesmo split e seed
- [x] Treinar `MLPClassifier`
- [x] Aplicar validação cruzada
- [x] Montar tabela comparativa (Logística vs Árvore vs MLP)
- [x] Escolher o modelo campeão e salvar `.joblib`
- [x] Registrar os experimentos (planilha, JSON ou log)

## Etapa 3 — Engenharia e API

- [x] Refatorar pré-processamento e predição do campeão em `src/`
- [x] Criar FastAPI com `GET /health` e `POST /predict`
- [x] Escrever pelo menos dois testes com pytest
- [x] Atualizar `requirements.txt` com FastAPI, Uvicorn, pytest e httpx

## Etapa 4 — Documentação e vídeo

- [x] Preencher o Model Card (`docs/model_card.md`)
- [x] Completar o README com a execução da API
- [ ] Gravar o vídeo STAR (até 5 minutos)

