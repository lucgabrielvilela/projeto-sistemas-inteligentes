"""Transformações aplicadas aos dados antes de entrar nos modelos."""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import COLUNAS_CATEGORICAS, COLUNAS_NUMERICAS


def criar_preprocessador():
    """Cria o transformador de colunas usado por todos os modelos.

    - Categoria (texto): One-Hot Encoding, que cria uma coluna 0/1 para cada categoria.
      Usamos One-Hot e não Label Encoding porque as categorias não têm ordem
      (Álbum do Ano não é "maior" que Melhor Álbum de Rock).
    - Números: padronização (StandardScaler), que deixa cada coluna com média 0
      e desvio padrão 1. Isso é essencial para o KNN, que mede distâncias:
      sem padronizar, uma coluna com valores grandes (ex.: indicações anteriores,
      que chega a dezenas) dominaria uma coluna 0/1.

    O preprocessador é "ajustado" (fit) só com os dados de TREINO, dentro do
    Pipeline de cada modelo, para que o teste continue sendo dado nunca visto.
    """
    return ColumnTransformer(
        transformers=[
            ("categoricas", OneHotEncoder(handle_unknown="ignore", sparse_output=False), COLUNAS_CATEGORICAS),
            ("numericas", StandardScaler(), COLUNAS_NUMERICAS),
        ]
    )
