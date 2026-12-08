"""Definição dos modelos e das variações de hiperparâmetros testadas na Fase 2.

Cada modelo é um Pipeline: primeiro o pré-processamento (One-Hot + padronização),
depois o classificador. Assim o mesmo objeto salvo serve para treinar, avaliar
e para a página web: ela entrega os dados "crus" e o Pipeline faz o resto.
"""

from sklearn.ensemble import RandomForestClassifier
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
    # EXTRA (não visto em sala): Random Forest, um conjunto de várias árvores
    # treinadas com amostras diferentes; a resposta final é a votação delas.
    "Random Forest": {
        "modelo": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                         random_state=SEMENTE, n_jobs=-1),
        "padronizar": False,  # conjunto de árvores: também não depende da escala
        "parametros": {
            "modelo__max_depth": [3, 5, 8, None],
            "modelo__min_samples_leaf": [1, 5, 10],
        },
    },
}

# Nome do arquivo salvo de cada modelo
ARQUIVOS_MODELOS = {
    "KNN": "knn.joblib",
    "Árvore de Decisão": "arvore_decisao.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "Random Forest": "random_forest.joblib",
}
