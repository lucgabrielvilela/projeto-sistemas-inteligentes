# Projeto Prático: Sistema Inteligente de Classificação

Trabalho da disciplina de Sistemas Inteligentes (Aprendizagem de Máquina).

**Autor:** Lucas Vilela

## Tema: "Esse indicado vai ganhar o Grammy?"

A partir do histórico de cada artista, o sistema prevê se uma indicação ao
Grammy vai **vencer** ou **não vencer**. São usadas apenas informações que já
eram conhecidas no dia do anúncio das indicações.

## Base de dados

[Grammy Awards: Nominations, Winners & Credits](https://www.kaggle.com/datasets/kaitoland/grammy-awards-nominations-winners-and-credits)
(Kaggle, licença CC BY-SA 4.0): 2.422 indicações de 1959 a 2026 em 10
categorias (Álbum, Gravação e Canção do Ano, Artista Revelação e seis
categorias de álbum por gênero), com vencedores e não vencedores.

## Variáveis usadas pelo modelo

| Variável | O que significa |
|---|---|
| `categoria` | Categoria do prêmio (One-Hot Encoding) |
| `indicacoes_anteriores` | Quantas vezes o artista já tinha sido indicado antes |
| `vitorias_anteriores` | Quantas vezes o artista já tinha ganhado antes |
| `indicacoes_na_noite` | Quantas indicações o artista tem na mesma cerimônia |
| `concorrentes` | Quantos indicados disputam a categoria naquele ano |
| `num_creditos` | Quantas pessoas foram creditadas na obra |
| `tem_participacao` | 1 se a obra tem artista convidado (feat.) |
| `primeira_indicacao` | 1 se é a primeira indicação da carreira |
| `posicao_indicacoes_noite` | Posição entre os rivais da categoria em indicações na noite (1 = quem tem mais) |
| `posicao_historico` | Posição entre os rivais em indicações anteriores (1 = mais) |
| `posicao_vitorias` | Posição entre os rivais em vitórias anteriores (1 = mais) |

## Estrutura do projeto

O código de treino (`src/`) fica separado da interface (`app/`).

```
data/
  raw/                     base original do Kaggle (nominations.csv e credits.csv)
  processed/               base com as variáveis criadas e a divisão treino/teste

src/
  config.py                caminhos, constantes e lista de variáveis
  dados.py                 Fase 1: carregamento, limpeza e criação das variáveis
  preprocessamento.py      Fase 1: One-Hot Encoding e padronização
  fase1_preprocessamento.py   roda a Fase 1 (análise exploratória e divisão 80/20)
  modelos.py               Fase 2: os 4 modelos e as variações testadas
  fase2_treino.py          roda a Fase 2 (validação cruzada e escolha dos parâmetros)
  fase3_avaliacao.py       roda a Fase 3 (métricas no conjunto de teste)
  predicao.py              Fase 4: carrega os modelos treinados e faz a previsão
  explicacao.py            Fase 4: explica por que cada modelo decidiu

app/                       Fase 4: página web (Flask)
  app.py                   rotas da página
  templates/index.html     página
  static/style.css         visual

models/                    modelos treinados (.joblib), gerados na Fase 2
reports/                   tabelas de resultados (.csv) e regras da árvore
reports/arvore_decisao.png desenho da árvore de decisão escolhida
docs/analise_resultados.md interpretação dos resultados (Fase 3)
```

## Requisitos do enunciado

| Pedido | Onde está |
|---|---|
| Limpeza (nulos e duplicados) | `src/dados.py`, função `limpar_indicacoes` |
| Conversão de categóricas (One-Hot) | `src/preprocessamento.py` |
| Normalização/padronização | `src/preprocessamento.py` (`StandardScaler`) |
| Divisão treino/teste 80/20 | `src/fase1_preprocessamento.py` |
| KNN com K = 3, 5, 7 e distâncias Euclidiana e Manhattan | `src/modelos.py` e saída de `src/fase2_treino.py` |
| Árvore de Decisão variando `max_depth` (overfitting) | `src/modelos.py` e saída de `src/fase2_treino.py` (F1 treino x validação) |
| Naive Bayes na variante correta (GaussianNB) | `src/modelos.py` |
| Matriz de confusão de cada modelo | `src/fase3_avaliacao.py`, função `mostrar_matriz_confusao` |
| Acurácia, Precisão, Recall, F1 e AUC | `src/fase3_avaliacao.py`, `reports/fase3_metricas_teste.csv` |
| Interpretação dos resultados | `docs/analise_resultados.md` |
| Página web com predição em tempo real | `app/` |
| Extra: algoritmo não visto em sala (Regressão Logística) | `src/modelos.py` e `docs/analise_resultados.md` |

## Como rodar

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m src.fase1_preprocessamento
python -m src.fase2_treino
python -m src.fase3_avaliacao
python -m app.app      # página web em http://127.0.0.1:5000
```

## Resultados (conjunto de teste)

| Modelo | Acurácia | Precisão | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Baseline (sempre "não") | 0,812 | 0,000 | 0,000 | 0,000 | 0,500 |
| KNN (K=3, Euclidiana) | 0,793 | 0,390 | 0,176 | 0,242 | 0,596 |
| Árvore de Decisão (max_depth=3) | 0,653 | 0,290 | **0,582** | 0,387 | **0,685** |
| Naive Bayes (Gaussiano) | 0,707 | 0,274 | 0,341 | 0,304 | 0,618 |
| **Regressão Logística (extra, C=0,01)** | 0,686 | 0,308 | 0,538 | **0,392** | 0,656 |

## Página web (Fase 4)

A página tem duas abas:

- **Indicação real:** o usuário escolhe ano, categoria e indicado entre todas
  as indicações de 2016 a 2026, vê a disputa completa com o vencedor real e
  confere se cada modelo acertou. Um selo mostra se a indicação foi usada no
  **treino** (o modelo já viu) ou no **teste** (o modelo nunca viu).
- **Simular uma indicação:** o usuário preenche os dados de um indicado
  inventado e vê como cada informação muda a chance de vitória.

Nos dois casos ele recebe, em tempo real, a previsão e a probabilidade de
vitória dos quatro modelos. A página só carrega os modelos
já treinados (`models/*.joblib`): nenhum treino acontece na interface.

A interpretação completa está em [docs/analise_resultados.md](docs/analise_resultados.md).
