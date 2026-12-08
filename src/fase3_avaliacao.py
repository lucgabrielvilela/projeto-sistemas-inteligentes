"""FASE 3 - Avaliação das métricas no conjunto de TESTE.

Como rodar (na raiz do projeto, depois das Fases 1 e 2):
    python -m src.fase3_avaliacao

O teste (20% da base) não foi usado em nenhum momento do treino, então ele
simula indicações "novas" que o modelo nunca viu.

Métricas (a classe positiva é "venceu"):
    - Acurácia: % de acertos no total.
    - Precisão: dos que o modelo disse "vai vencer", quantos venceram de verdade.
    - Recall: dos que venceram de verdade, quantos o modelo encontrou.
    - F1-Score: média harmônica entre precisão e recall (equilíbrio entre as duas).
    - AUC: área sob a curva ROC. Mede se o modelo dá probabilidade maior aos
      vencedores do que aos perdedores. 0,5 = chute; 1,0 = perfeito.

Para comparação, avaliamos também um modelo "bobo" (baseline) que sempre
responde "não vence". Um modelo só é útil se for melhor que ele.
"""

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)

from src.config import (ALVO, COLUNAS_ENTRADA, PASTA_DADOS_PROCESSADOS, PASTA_FIGURAS,
                        PASTA_MODELOS, PASTA_RELATORIOS)
from src.modelos import ARQUIVOS_MODELOS

ROTULOS = ["Não venceu", "Venceu"]


def calcular_metricas(y_real, y_previsto, y_probabilidade):
    """Calcula as 5 métricas pedidas e a matriz de confusão."""
    vn, fp, fn, vp = confusion_matrix(y_real, y_previsto).ravel()
    return {
        "acuracia": accuracy_score(y_real, y_previsto),
        "precisao": precision_score(y_real, y_previsto, zero_division=0),
        "recall": recall_score(y_real, y_previsto),
        "f1": f1_score(y_real, y_previsto),
        "auc": roc_auc_score(y_real, y_probabilidade),
        "verdadeiros_negativos": vn,
        "falsos_positivos": fp,
        "falsos_negativos": fn,
        "verdadeiros_positivos": vp,
    }


def salvar_matrizes_confusao(modelos, x_teste, y_teste):
    """Uma matriz de confusão para cada modelo, lado a lado."""
    fig, eixos = plt.subplots(1, len(modelos), figsize=(4.5 * len(modelos), 4.2))
    for ax, (nome, modelo) in zip(eixos, modelos.items()):
        ConfusionMatrixDisplay.from_estimator(
            modelo, x_teste, y_teste, display_labels=ROTULOS, cmap="Blues", colorbar=False, ax=ax
        )
        ax.set(title=nome, xlabel="Previsto", ylabel="Real")
    fig.tight_layout()
    fig.savefig(PASTA_FIGURAS / "fase3_matrizes_confusao.png", dpi=120)
    plt.close(fig)


def salvar_curvas_roc(modelos, x_teste, y_teste):
    """Curva ROC de todos os modelos no mesmo gráfico."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for nome, modelo in modelos.items():
        RocCurveDisplay.from_estimator(modelo, x_teste, y_teste, name=nome, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Chute (AUC = 0,5)")
    ax.set(title="Curvas ROC no conjunto de teste",
           xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos (recall)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(PASTA_FIGURAS / "fase3_curvas_roc.png", dpi=120)
    plt.close(fig)


def salvar_grafico_metricas(tabela):
    """Barras comparando as métricas de cada modelo."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    tabela[["acuracia", "precisao", "recall", "f1", "auc"]].plot(kind="bar", ax=ax)
    ax.set(title="Comparação das métricas no teste", xlabel="", ylabel="Valor", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=0)
    ax.legend(["Acurácia", "Precisão", "Recall", "F1", "AUC"], ncol=5, loc="upper center")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PASTA_FIGURAS / "fase3_comparacao_metricas.png", dpi=120)
    plt.close(fig)


def salvar_importancia_variaveis(modelo):
    """Quais variáveis a Random Forest mais usou para decidir."""
    nomes = modelo.named_steps["preprocessamento"].get_feature_names_out()
    nomes = [n.split("__", 1)[1] for n in nomes]
    importancias = pd.Series(modelo.named_steps["modelo"].feature_importances_, index=nomes)
    importancias = importancias.sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    importancias.plot(kind="barh", ax=ax, color="#8172B2")
    ax.set(title="Random Forest: importância das variáveis", xlabel="Importância")
    fig.tight_layout()
    fig.savefig(PASTA_FIGURAS / "fase3_importancia_variaveis.png", dpi=120)
    plt.close(fig)
    return importancias.sort_values(ascending=False)


def main():
    treino = pd.read_csv(PASTA_DADOS_PROCESSADOS / "treino.csv")
    teste = pd.read_csv(PASTA_DADOS_PROCESSADOS / "teste.csv")
    x_teste, y_teste = teste[COLUNAS_ENTRADA], teste[ALVO]

    modelos = {nome: joblib.load(PASTA_MODELOS / arquivo) for nome, arquivo in ARQUIVOS_MODELOS.items()}

    # Baseline: sempre responde a classe mais comum ("não venceu")
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(treino[COLUNAS_ENTRADA], treino[ALVO])

    resultados = {}
    for nome, modelo in {"Baseline (sempre 'não')": baseline, **modelos}.items():
        y_previsto = modelo.predict(x_teste)
        y_probabilidade = modelo.predict_proba(x_teste)[:, 1]
        resultados[nome] = calcular_metricas(y_teste, y_previsto, y_probabilidade)

    tabela = pd.DataFrame(resultados).T
    tabela.index.name = "modelo"
    tabela.round(3).to_csv(PASTA_RELATORIOS / "fase3_metricas_teste.csv")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print("=== MÉTRICAS NO CONJUNTO DE TESTE ===")
    print(f"Teste: {len(teste)} indicações, sendo {int(y_teste.sum())} vencedoras\n")
    print(tabela[["acuracia", "precisao", "recall", "f1", "auc"]].astype(float).round(3))
    print("\n=== MATRIZES DE CONFUSÃO (números) ===")
    print(tabela[["verdadeiros_negativos", "falsos_positivos",
                  "falsos_negativos", "verdadeiros_positivos"]].astype(int))

    salvar_matrizes_confusao(modelos, x_teste, y_teste)
    salvar_curvas_roc(modelos, x_teste, y_teste)
    salvar_grafico_metricas(tabela.drop(index="Baseline (sempre 'não')").astype(float))
    importancias = salvar_importancia_variaveis(modelos["Random Forest"])
    print("\n=== IMPORTÂNCIA DAS VARIÁVEIS (Random Forest) ===")
    print(importancias.round(3).to_string())

    print(f"\nGráficos salvos em {PASTA_FIGURAS}")


if __name__ == "__main__":
    main()
