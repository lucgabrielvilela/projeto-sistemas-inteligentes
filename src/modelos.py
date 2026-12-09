"""Definição dos modelos e das variações de hiperparâmetros testadas na Fase 2.

Cada modelo é um Pipeline: primeiro o pré-processamento (One-Hot + padronização),
depois o classificador. Assim o mesmo objeto salvo serve para treinar, avaliar
e para a página web: ela entrega os dados "crus" e o Pipeline faz o resto.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import SEMENTE
from src.preprocessamento import criar_preprocessador


def montar_pipeline(classificador, padronizar=True):
    """Junta o pré-processamento com um classificador."""
    return Pipeline([("preprocessamento", criar_preprocessador(padronizar)), ("modelo", classificador)])


# Variações de cada algoritmo. A chave "modelo__X" muda o parâmetro X do classificador.
GRADES = {
    # KNN: número de vizinhos (K) e forma de medir a distância
    "KNN": {
        "modelo": KNeighborsClassifier(),
        "padronizar": True,   # KNN mede distâncias: padronizar é obrigatório
        "parametros": {
            "modelo__n_neighbors": [3, 5, 7],
            "modelo__metric": ["euclidean", "manhattan"],
        },
    },
    # Árvore de Decisão: profundidade máxima (controla o overfitting).
    # class_weight="balanced" dá mais peso aos vencedores, que são minoria.
    "Árvore de Decisão": {
        "modelo": DecisionTreeClassifier(class_weight="balanced", random_state=SEMENTE),
        "padronizar": False,  # árvore não depende da escala; regras ficam legíveis
        "parametros": {"modelo__max_depth": [2, 3, 4, 5, 6, 8, 10, None]},
    },
    # Naive Bayes Gaussiano: as entradas são números contínuos (contagens
    # padronizadas), por isso a variante Gaussiana. A MultinomialNB é para
    # contagem de palavras em textos e não aceita valores negativos.
    "Naive Bayes": {
        "modelo": GaussianNB(),
        "padronizar": True,
        "parametros": {},
    },
    # EXTRA (não visto em sala): Regressão Logística. Dá um peso para cada
    # variável, soma tudo e transforma a soma numa probabilidade de 0 a 100%
    # (função sigmoide). Peso positivo aumenta a chance de vencer.
    # C controla a regularização: C pequeno = pesos menores (modelo mais
    # simples, menos overfitting); C grande = pesos livres.
    "Regressão Logística": {
        "modelo": LogisticRegression(class_weight="balanced", max_iter=1000),
        "padronizar": True,   # com tudo na mesma escala, os pesos podem ser comparados
        "parametros": {"modelo__C": [0.01, 0.1, 1, 10]},
    },
}

# Nome do arquivo salvo de cada modelo
ARQUIVOS_MODELOS = {
    "KNN": "knn.joblib",
    "Árvore de Decisão": "arvore_decisao.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "Regressão Logística": "regressao_logistica.joblib",
}
