"""Configurações gerais do projeto: caminhos de pastas e constantes."""

from pathlib import Path

# Pasta raiz do projeto (uma acima de src/)
RAIZ = Path(__file__).resolve().parent.parent

# Pastas de dados
PASTA_DADOS_BRUTOS = RAIZ / "data" / "raw"
PASTA_DADOS_PROCESSADOS = RAIZ / "data" / "processed"

# Pastas de saída
PASTA_MODELOS = RAIZ / "models"
PASTA_RELATORIOS = RAIZ / "reports"
PASTA_FIGURAS = PASTA_RELATORIOS / "figuras"

# Semente aleatória: garante que os resultados se repetem toda vez que rodar
SEMENTE = 42

# Proporção do conjunto de teste (80% treino / 20% teste)
TAMANHO_TESTE = 0.20

# Primeiro ano das indicações reais que aparecem para escolher na página web
ANO_INICIAL_PAGINA = 2016

# Nome da coluna que o modelo vai prever
ALVO = "venceu"

# Colunas usadas como entrada do modelo
COLUNAS_CATEGORICAS = ["categoria"]
COLUNAS_NUMERICAS = [
    "indicacoes_anteriores",   # quantas vezes o artista já foi indicado antes
    "vitorias_anteriores",     # quantas vezes o artista já ganhou antes
    "indicacoes_na_noite",     # quantas indicações o artista tem nessa mesma cerimônia
    "concorrentes",            # quantos indicados disputam a categoria nesse ano
    "num_creditos",            # quantas pessoas foram creditadas na obra
    "tem_participacao",        # 1 se a obra tem artista convidado (feat.)
    "primeira_indicacao",      # 1 se é a primeira indicação da vida do artista
    "posicao_indicacoes_noite",  # posição entre os rivais da categoria em indicações na noite (1 = mais)
    "posicao_historico",       # posição entre os rivais em indicações anteriores (1 = mais)
    "posicao_vitorias",        # posição entre os rivais em vitórias anteriores (1 = mais)
]
COLUNAS_ENTRADA = COLUNAS_CATEGORICAS + COLUNAS_NUMERICAS

# Nomes das categorias em português (usados nos gráficos e na página web)
NOMES_CATEGORIAS = {
    "AOTY": "Álbum do Ano",
    "ROTY": "Gravação do Ano",
    "SOTY": "Canção do Ano",
    "BNA": "Artista Revelação",
    "RAP": "Melhor Álbum de Rap",
    "POP": "Melhor Álbum Pop Vocal",
    "ROCK": "Melhor Álbum de Rock",
    "RNB": "Melhor Álbum de R&B",
    "ALT": "Melhor Álbum Alternativo",
    "DANCE": "Melhor Álbum Dance/Eletrônico",
}
