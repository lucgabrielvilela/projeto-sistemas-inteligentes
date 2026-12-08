"""FASE 2 - Modelagem e treinamento.

Como rodar (na raiz do projeto, depois da Fase 1):
    python -m src.fase2_treino

Para cada algoritmo, testa as variações de hiperparâmetros com VALIDAÇÃO
CRUZADA (5 partes) usando só a base de TREINO. O conjunto de teste fica
guardado, sem ser tocado, para a Fase 3.

Validação cruzada: o treino é dividido em 5 partes; o modelo treina em 4 e é
avaliado na 5ª, girando 5 vezes. A nota final é a média. Assim escolhemos o
melhor K, a melhor profundidade etc. sem "espiar" o teste.

O critério de escolha é o F1-Score da classe "venceu", porque a base é
desbalanceada (só ~19% vencem) e a acurácia premiaria um modelo que nunca
prevê vencedor.
"""

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import export_text, plot_tree

from src.config import (ALVO, COLUNAS_ENTRADA, PASTA_DADOS_PROCESSADOS, PASTA_FIGURAS,
                        PASTA_MODELOS, PASTA_RELATORIOS, SEMENTE)
from src.modelos import ARQUIVOS_MODELOS, GRADES, montar_pipeline


def treinar_modelo(nome, x_treino, y_treino, validacao):
    """Roda a busca de hiperparâmetros de um modelo e devolve a busca já ajustada."""
    busca = GridSearchCV(
        estimator=montar_pipeline(GRADES[nome]["modelo"], GRADES[nome]["padronizar"]),
        param_grid=GRADES[nome]["parametros"],
        scoring={"f1": "f1", "auc": "roc_auc", "acuracia": "accuracy"},
        refit="f1",                # o melhor modelo é escolhido pelo F1
        cv=validacao,
        return_train_score=True,   # guarda a nota no treino para ver overfitting
    )
    busca.fit(x_treino, y_treino)
    return busca


def tabela_resultados(nome, busca):
    """Organiza o resultado de cada variação testada numa tabela."""
    r = pd.DataFrame(busca.cv_results_)
    tabela = pd.DataFrame({
        "modelo": nome,
        "parametros": r["params"].astype(str).str.replace("modelo__", ""),
        "f1_validacao": r["mean_test_f1"],
        "auc_validacao": r["mean_test_auc"],
        "acuracia_validacao": r["mean_test_acuracia"],
        "f1_treino": r["mean_train_f1"],
    })
    return tabela.round(3)


def grafico_profundidade_arvore(busca):
    """Mostra o overfitting: nota no treino x nota na validação por profundidade."""
    r = pd.DataFrame(busca.cv_results_)
    profundidades = r["param_modelo__max_depth"].astype(object).fillna("sem limite").astype(str)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(profundidades, r["mean_train_f1"], marker="o", label="Treino")
    ax.plot(profundidades, r["mean_test_f1"], marker="o", label="Validação")
    ax.set(title="Árvore de Decisão: impacto do max_depth",
           xlabel="Profundidade máxima (max_depth)", ylabel="F1-Score")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PASTA_FIGURAS / "fase2_arvore_max_depth.png", dpi=120)
    plt.close(fig)


def salvar_regras_arvore(modelo):
    """Desenha a árvore escolhida e salva as regras em texto, nos números originais."""
    nomes = [n.split("__", 1)[1] for n in modelo.named_steps["preprocessamento"].get_feature_names_out()]
    arvore = modelo.named_steps["modelo"]

    regras = export_text(arvore, feature_names=nomes, decimals=1)
    (PASTA_RELATORIOS / "fase2_regras_arvore.txt").write_text(regras, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(arvore, feature_names=nomes, class_names=["Não venceu", "Venceu"],
              filled=True, rounded=True, impurity=False, proportion=True, precision=2, fontsize=9, ax=ax)
    ax.set_title("Árvore de Decisão escolhida (max_depth = 3)")
    fig.tight_layout()
    fig.savefig(PASTA_FIGURAS / "fase2_arvore_desenho.png", dpi=110)
    plt.close(fig)
    return regras


def grafico_knn(busca):
    """Compara K e métrica de distância do KNN."""
    r = pd.DataFrame(busca.cv_results_)
    fig, ax = plt.subplots(figsize=(6, 4))
    for metrica, grupo in r.groupby("param_modelo__metric"):
        ax.plot(grupo["param_modelo__n_neighbors"].astype(int), grupo["mean_test_f1"],
                marker="o", label=metrica.capitalize())
    ax.set(title="KNN: valor de K e métrica de distância",
           xlabel="K (número de vizinhos)", ylabel="F1-Score (validação)", xticks=[3, 5, 7])
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PASTA_FIGURAS / "fase2_knn_k_distancia.png", dpi=120)
    plt.close(fig)


def main():
    PASTA_MODELOS.mkdir(parents=True, exist_ok=True)
    PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)

    treino = pd.read_csv(PASTA_DADOS_PROCESSADOS / "treino.csv")
    x_treino, y_treino = treino[COLUNAS_ENTRADA], treino[ALVO]

    # StratifiedKFold mantém a proporção de vencedores em cada uma das 5 partes
    validacao = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)

    todas_tabelas, melhores = [], []
    for nome in GRADES:
        print(f"\nTreinando {nome}...")
        busca = treinar_modelo(nome, x_treino, y_treino, validacao)

        tabela = tabela_resultados(nome, busca)
        todas_tabelas.append(tabela)
        print(tabela.drop(columns="modelo").to_string(index=False))

        melhor = tabela.iloc[busca.best_index_]
        print(f"-> Melhor configuração: {melhor['parametros']}  (F1 validação = {melhor['f1_validacao']})")
        melhores.append(melhor)

        # O GridSearchCV já retreina o melhor modelo com TODO o treino (refit)
        joblib.dump(busca.best_estimator_, PASTA_MODELOS / ARQUIVOS_MODELOS[nome])

        if nome == "KNN":
            grafico_knn(busca)
        elif nome == "Árvore de Decisão":
            grafico_profundidade_arvore(busca)
            print("\nRegras da árvore escolhida:")
            print(salvar_regras_arvore(busca.best_estimator_))

    pd.concat(todas_tabelas).to_csv(PASTA_RELATORIOS / "fase2_todas_variacoes.csv", index=False)
    resumo = pd.DataFrame(melhores)
    resumo.to_csv(PASTA_RELATORIOS / "fase2_melhores_modelos.csv", index=False)

    print("\n=== RESUMO: MELHOR CONFIGURAÇÃO DE CADA MODELO (validação cruzada) ===")
    print(resumo.to_string(index=False))
    print(f"\nModelos salvos em {PASTA_MODELOS}")


if __name__ == "__main__":
    main()
