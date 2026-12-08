# Análise dos resultados

Todos os números abaixo vêm de `python -m src.fase3_avaliacao`, rodado sobre o
**conjunto de teste**: 484 indicações (20% da base), sendo **91 vencedoras**.
Esses dados não foram usados em nenhum momento do treino.

## 1. O ponto de partida: a base é desbalanceada

Só **18,8%** das indicações vencem, porque cada categoria tem de 5 a 10
indicados e apenas 1 ganha. Por isso foi criado um **baseline**, um modelo
"bobo" que sempre responde "não vence":

| Modelo | Acurácia | Precisão | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Baseline (sempre "não") | **0,812** | 0,000 | 0,000 | 0,000 | 0,500 |

Ele tem **81% de acurácia** e não serve para nada: nunca acerta um vencedor.
Conclusão: **neste problema a acurácia engana**. As métricas que importam são
as da classe "venceu": precisão, recall, F1 e AUC.

## 2. Resultado de cada modelo no teste

| Modelo | Melhor configuração (validação cruzada) | Acurácia | Precisão | Recall | F1 | AUC |
|---|---|---|---|---|---|---|
| KNN | K = 3, distância Euclidiana | **0,793** | **0,390** | 0,176 | 0,242 | 0,596 |
| Árvore de Decisão | max_depth = 3 | 0,653 | 0,290 | **0,582** | 0,387 | 0,685 |
| Naive Bayes | GaussianNB | 0,707 | 0,274 | 0,341 | 0,304 | 0,618 |
| **Random Forest (extra)** | max_depth = 5, min_samples_leaf = 5 | 0,698 | 0,323 | 0,549 | **0,407** | **0,688** |

### Matrizes de confusão

![Matrizes de confusão](../reports/figuras/fase3_matrizes_confusao.png)

| Modelo | Acertou "não venceu" (VN) | Alarme falso (FP) | Vencedor perdido (FN) | Acertou vencedor (VP) |
|---|---|---|---|---|
| KNN | 368 | 25 | 75 | 16 |
| Árvore de Decisão | 263 | 130 | 38 | 53 |
| Naive Bayes | 311 | 82 | 60 | 31 |
| Random Forest | 288 | 105 | 41 | 50 |

## 3. Interpretação

### KNN: parece bom, mas é quase o baseline
- Tem a **maior acurácia (79%)**, mas encontrou só **16 dos 91 vencedores**
  (recall de 17,6%). Ele é "conservador": quase sempre diz "não vence", como o
  baseline.
- Motivo: com K = 3, os vizinhos mais próximos de um indicado são quase sempre
  perdedores, porque perdedores são 4 vezes mais numerosos. O KNN não tem uma
  opção para dar mais peso à classe minoritária.
- **K:** K = 3 teve o melhor F1 (0,311 na validação). Com K = 5 e K = 7 o F1 cai
  (0,280 e 0,217): quanto mais vizinhos votam, mais a maioria "não venceu"
  domina. A AUC sobe um pouco com K maior porque as probabilidades ficam mais
  suaves, mas o modelo quase não prevê vencedor.
- **Distância:** Euclidiana e Manhattan deram resultados praticamente iguais
  (F1 de 0,311 e 0,306 com K = 3). A escolha da distância não fez diferença aqui.
- A padronização foi essencial: sem ela, `num_creditos` (que chega a dezenas)
  dominaria colunas 0/1 como `primeira_indicacao`.

![KNN](../reports/figuras/fase2_knn_k_distancia.png)

### Árvore de Decisão: o efeito da profundidade (overfitting)

![Árvore max_depth](../reports/figuras/fase2_arvore_max_depth.png)

- Com **profundidade sem limite**, a árvore tem F1 de **0,83 no treino** e só
  **0,32 na validação**. Ela decorou o treino e não generaliza: isso é
  **overfitting**.
- Com **max_depth = 3** as duas notas ficam próximas (0,45 e 0,44). É o melhor
  equilíbrio, e foi a configuração escolhida.
- No teste, a árvore encontrou **53 dos 91 vencedores** (recall de 58%), o
  melhor recall de todos. O custo são **130 alarmes falsos**. Isso acontece
  porque foi usado `class_weight="balanced"`, que dá mais peso aos vencedores:
  o modelo arrisca mais e troca acurácia por recall.

**Como a árvore escolhida decide** (`reports/fase2_regras_arvore.txt`):

![Desenho da árvore](../reports/figuras/fase2_arvore_desenho.png)

1. A primeira pergunta é: **o artista é o que tem mais indicações na noite
   entre os rivais da categoria** (`posicao_indicacoes_noite <= 1.5`, ou seja,
   posição 1)?
2. Se sim, e ele tem **2 ou mais indicações na noite**, a árvore diz "vence".
   Se tem só 1, ela diz "vence" apenas se o artista **já ganhou antes**.
3. Se não é o líder da categoria, só diz "vence" quando ele tem 2 ou mais
   indicações na noite **e** está entre os 2 com mais indicações na carreira
   (`posicao_historico <= 2.5`).

As proporções no desenho (`value`) já consideram o `class_weight="balanced"`:
por isso a raiz aparece com 50% de cada classe, mesmo a base tendo 19% de
vencedores. A Árvore e a Random Forest usam os números sem padronizar, porque
árvores só comparam valores e a escala não muda as decisões. Assim as regras
ficam legíveis.

### Naive Bayes: a suposição de independência não vale aqui
- Ficou no meio do caminho (F1 de 0,304, AUC de 0,618).
- O Naive Bayes supõe que as variáveis são **independentes** entre si. Aqui
  elas não são: `indicacoes_na_noite` e `posicao_indicacoes_noite` medem quase
  a mesma coisa, assim como `indicacoes_anteriores` e `vitorias_anteriores`.
  Ele acaba "contando duas vezes" a mesma evidência.
- Foi usada a **GaussianNB** porque as entradas são números contínuos depois
  da padronização. A MultinomialNB é feita para contagem de palavras em texto e
  não aceita valores negativos.

### Random Forest (algoritmo extra): o melhor resultado
- **O que é:** um conjunto de muitas árvores de decisão (300 aqui). Cada uma é
  treinada com uma amostra diferente das linhas e um subconjunto das colunas, e
  a resposta final é a **votação** entre elas. Como os erros de uma árvore são
  compensados pelas outras, ela sofre menos overfitting que uma árvore sozinha.
- Teve o **melhor F1 (0,407)** e a **melhor AUC (0,688)**. Encontrou 50 dos 91
  vencedores com menos alarmes falsos que a árvore (105 contra 130).
- **Precisão de 0,32:** quando ela diz "vai vencer", acerta cerca de 1 em cada
  3. Parece pouco, mas escolher um indicado ao acaso acerta só 1 em cada 5
  (18,8%). É cerca de **1,7 vez melhor que o acaso**.

### O que mais pesa para vencer um Grammy

![Importância das variáveis](../reports/figuras/fase3_importancia_variaveis.png)

As duas variáveis mais importantes para a Random Forest são
`posicao_indicacoes_noite` e `indicacoes_na_noite`: **o artista que tem mais
indicações na mesma noite, comparado aos rivais, tende a ganhar**. Os dados da
Fase 1 confirmam isso: quem tem 1 indicação na noite vence 11% das vezes, e
quem tem 5 ou mais vence 47%.

![Vitória x indicações na noite](../reports/figuras/fase1_vitoria_por_indicacoes_na_noite.png)

### Curva ROC

![Curvas ROC](../reports/figuras/fase3_curvas_roc.png)

Todos os modelos ficam acima da linha do chute (AUC de 0,5). Random Forest e
Árvore são os mais afastados dela. Uma AUC em torno de 0,69 indica um poder de
separação **moderado**.

## 4. Conclusão

- **Melhor modelo: Random Forest** (F1 de 0,407, AUC de 0,688). Entre os
  algoritmos vistos em sala, o melhor foi a **Árvore de Decisão** com
  max_depth = 3.
- **A acurácia sozinha engana:** o modelo mais "acurado" (KNN) é o que menos
  encontra vencedores.
- **Limitações:** o Grammy é decidido por votação de pessoas, e a base não tem
  informações como gênero musical, vendas, streaming ou críticas. Por isso não
  dá para esperar uma previsão perfeita. Com mais variáveis, como dados de
  paradas de sucesso, a tendência é melhorar.
- A divisão 80/20 foi aleatória e estratificada, como pede o enunciado. Uma
  extensão possível seria treinar com os anos antigos e testar nos mais
  recentes, simulando a previsão de uma cerimônia futura.
