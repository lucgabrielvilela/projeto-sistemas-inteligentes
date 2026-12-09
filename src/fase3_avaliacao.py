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
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from src.config import ALVO, COLUNAS_ENTRADA, PASTA_DADOS_PROCESSADOS, PASTA_MODELOS, PASTA_RELATORIOS
from src.modelos import ARQUIVOS_MODELOS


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


def mostrar_matriz_confusao(nome, m):
    """Imprime a matriz de confusão de um modelo no formato 2x2."""
    print(f"\n{nome}")
    print("                     Previsto: não vence   Previsto: vence")
    print(f"  Real: não venceu   {m['verdadeiros_negativos']:>10}            {m['falsos_positivos']:>8}")
    print(f"  Real: venceu       {m['falsos_negativos']:>10}            {m['verdadeiros_positivos']:>8}")


def pesos_regressao(modelo):
    """Peso que a Regressão Logística deu a cada variável.

    Como os números foram padronizados, os pesos podem ser comparados:
    positivo aumenta a chance de vencer, negativo diminui.
    """
    nomes = [n.split("__", 1)[1] for n in modelo.named_steps["preprocessamento"].get_feature_names_out()]
    pesos = pd.Series(modelo.named_steps["modelo"].coef_[0], index=nomes)
    return pesos.sort_values(ascending=False)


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
    print("=== MÉTRICAS NO CONJUNTO DE TESTE ===")
    print(f"Teste: {len(teste)} indicações, sendo {int(y_teste.sum())} vencedoras\n")
    print(tabela[["acuracia", "precisao", "recall", "f1", "auc"]].astype(float).round(3))

    print("\n=== MATRIZ DE CONFUSÃO DE CADA MODELO ===")
    for nome in modelos:
        mostrar_matriz_confusao(nome, resultados[nome])

    print("\n=== PESOS DA REGRESSÃO LOGÍSTICA (positivo = aumenta a chance de vencer) ===")
    print(pesos_regressao(modelos["Regressão Logística"]).round(3).to_string())


if __name__ == "__main__":
    main()
