# Roteiro do vídeo STAR: a história da Marina

**Meta: 4min40. Limite do enunciado: 5 minutos.**

Marina é uma cliente fictícia, e o vídeo diz isso. Os dados dela são o exemplo que já vem
preenchido no `/docs`, e a resposta mostrada é a da API de verdade.

## S: Situação (0:00 a 0:45)

**Na tela:** gráfico de churn por tipo de contrato, no README.

> Esta é a Marina, uma cliente fictícia. Ela assinou internet por fibra há três meses, no
> contrato mensal, e paga 79,90 por mês. Ela está pensando em cancelar, e a operadora
> ainda não sabe.
>
> Marina não é um caso isolado. Na base pública da IBM, com 7.043 clientes, 26,5%
> cancelaram. No contrato mensal foram 42,7%. No de dois anos, só 2,8%.
>
> A pergunta da diretoria é: quem devemos procurar antes que seja tarde?

## T: Tarefa (0:45 a 1:20)

**Na tela:** seção "Métricas" do README.

> Nossa tarefa foi prever o risco de cada cliente e entregar isso em uma API que a equipe
> de retenção consiga usar.
>
> Acurácia não serve aqui: dizer que ninguém cancela já acerta 73,5% e não salva nenhuma
> Marina. Por isso usamos a AUC-ROC, que mede se quem cancela aparece no topo da lista. No
> negócio, medimos quantos cancelamentos a equipe alcança contatando só 20% da base.

## A: Ação (1:20 a 3:10)

**Na tela:** `src/preprocess.py`, por poucos segundos.

> Primeiro, os dados. Onze clientes estavam sem cobrança total. Todos tinham zero meses de
> casa, então o valor certo era zero. O pré-processamento fica dentro do Pipeline, para que
> o modelo nunca aprenda com os dados usados para avaliá-lo.

**Na tela:** tabela de comparação, no notebook `02_modelagem.ipynb`.

> Depois, comparamos três modelos nas mesmas condições: Regressão Logística, Random Forest
> e uma rede neural. Eles empataram, com AUC perto de 0,85. Ficamos com a Regressão
> Logística, porque é a mais simples e consegue explicar cada previsão.

**Na tela:** gráfico do retorno da campanha.

> Aí veio a decisão mais importante: a partir de qual risco vale a pena ligar? Em vez de
> usar 50%, fizemos a conta em reais. Supomos que cada contato custa 50 reais, que 20% dos
> clientes em risco aceitam ficar e que mantêm a mensalidade por 12 meses. São hipóteses
> nossas, e a empresa precisaria medi-las. Com elas, o melhor corte é 28%.

**Na tela:** `src/api.py`, por poucos segundos.

> Por fim, criamos a API com FastAPI. Ela confere os dados recebidos e carrega o modelo uma
> única vez, quando sobe.

## R: Resultado (3:10 a 4:40)

**Na tela:** `/docs` aberto. Clicar em `POST /predict`, "Try it out" e "Execute".

> Vamos ver o que a API diz sobre a Marina. O risco dela é de 73%, bem acima do corte.
>
> E ela não devolve só um número. Mostra os motivos: cliente há três meses, sem suporte nem
> segurança, e internet por fibra. E sugere uma ação: um contato de boas-vindas para tirar
> dúvidas. A equipe já sabe por onde começar a conversa.

**Na tela:** tabela "Resultado final no teste" do README e, depois, a de retorno em "Decisão em reais".

> Nos 1.409 clientes que o modelo nunca tinha visto, a AUC foi de 0,84. Ele encontrou 78%
> de quem cancelou. Na nossa simulação, a campanha renderia 25 mil reais. Contatar todo
> mundo daria prejuízo.
>
> O modelo tem limites. Cerca de metade dos contatos vai para quem ficaria de qualquer
> jeito, e os motivos mostram associação, não causa. O próximo passo seria uma campanha
> piloto, para medir o que funciona de verdade.
>
> Marina ainda não cancelou. Agora, a operadora sabe que precisa falar com ela.
