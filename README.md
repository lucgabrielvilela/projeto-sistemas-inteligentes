# Projeto Prático: Sistema Inteligente de Classificação

Trabalho da disciplina de Sistemas Inteligentes (Aprendizagem de Máquina).

**Autor:** Lucas Gabriel Silvilela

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

```
data/raw/          base original baixada do Kaggle
data/processed/    base com as variáveis criadas e a divisão treino/teste
src/config.py      caminhos e constantes
src/dados.py       carregamento, limpeza e criação das variáveis
src/preprocessamento.py   One-Hot Encoding e padronização
src/fase1_preprocessamento.py   Fase 1: análise exploratória e pré-processamento
src/modelos.py     modelos e variações de hiperparâmetros
src/fase2_treino.py   Fase 2: treino com validação cruzada
models/            modelos treinados (.joblib)
src/fase3_avaliacao.py   Fase 3: métricas no conjunto de teste
reports/           tabelas de resultados (.csv) e gráficos
docs/analise_resultados.md   interpretação dos resultados
src/predicao.py    carrega os modelos treinados e faz a previsão
app/               Fase 4: página web (Flask), separada do treino
reports/figuras/   gráficos gerados
```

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
| Árvore de Decisão (max_depth=3) | 0,653 | 0,290 | 0,582 | 0,387 | 0,685 |
| Naive Bayes (Gaussiano) | 0,707 | 0,274 | 0,341 | 0,304 | 0,618 |
| **Random Forest (extra)** | 0,696 | 0,323 | 0,560 | **0,410** | **0,693** |

## Página web (Fase 4)

O usuário informa os dados de uma indicação (ou carrega uma indicação real
de 2024 a 2026 do conjunto de teste) e recebe, em tempo real, a previsão e a
probabilidade de vitória dos quatro modelos. A página só carrega os modelos
já treinados (`models/*.joblib`): nenhum treino acontece na interface.

A interpretação completa está em [docs/analise_resultados.md](docs/analise_resultados.md).
