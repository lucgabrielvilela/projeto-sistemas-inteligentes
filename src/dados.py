"""Carregamento, limpeza e criação das variáveis (features) da base do Grammy.

Cada linha da base final é UMA indicação ao Grammy. A pergunta do modelo é:
"essa indicação vai vencer?" (venceu = 1) ou não (venceu = 0).

Regra importante: todas as variáveis usam apenas informações que já eram
conhecidas no dia do anúncio das indicações. Nada do resultado entra como
entrada, senão o modelo "colaria" a resposta (vazamento de dados).
"""

import pandas as pd

from src.config import PASTA_DADOS_BRUTOS


def carregar_bases():
    """Lê os dois arquivos usados: indicações e créditos."""
    indicacoes = pd.read_csv(PASTA_DADOS_BRUTOS / "nominations.csv")
    creditos = pd.read_csv(PASTA_DADOS_BRUTOS / "credits.csv")
    return indicacoes, creditos


def limpar_indicacoes(indicacoes):
    """Remove linhas problemáticas e devolve a base limpa e um resumo do que foi feito."""
    resumo = {"linhas_originais": len(indicacoes)}

    # 1) Duplicados: mesma obra, mesmo artista, mesma categoria e mesma cerimônia
    chave = ["ceremony_number", "category_id", "performing_artists", "work_title"]
    resumo["duplicados_removidos"] = int(indicacoes.duplicated(subset=chave).sum())
    indicacoes = indicacoes.drop_duplicates(subset=chave)

    # 2) Casos especiais que não são um "ganhou" ou "perdeu" normal:
    #    - won_revoked: prêmio de Artista Revelação 1990 (Milli Vanilli), retirado depois
    #    - withdrawn: indicação retirada pelo próprio artista (Drake, 2022)
    #    - pending: cerimônias que ainda não aconteceram (sem resultado)
    casos_especiais = indicacoes["result"].isin(["won_revoked", "withdrawn", "pending"])
    resumo["casos_especiais_removidos"] = int(casos_especiais.sum())
    indicacoes = indicacoes[~casos_especiais]

    # 3) Valores nulos: as colunas que usamos (cerimônia, categoria, artista,
    #    resultado) não têm nulos. As que têm nulos (título da obra, que é vazio
    #    em Artista Revelação, e texto de créditos) não entram direto no modelo.
    resumo["nulos_nas_colunas_usadas"] = int(
        indicacoes[["ceremony_number", "category_id", "performing_artists", "is_winner"]]
        .isna().sum().sum()
    )

    resumo["linhas_finais"] = len(indicacoes)
    return indicacoes.reset_index(drop=True), resumo


def identificar_artista_principal(creditos):
    """Descobre o artista principal de cada indicação.

    Usamos o ID do Wikidata (entity_id) porque ele junta nomes diferentes da
    mesma pessoa (ex.: "Shawn Carter" e "Jay-Z"). Quando não há ID, usamos o
    nome padronizado (name_key).
    """
    artistas = creditos[creditos["credit_role"] == "artist"].sort_values("credit_order")
    artistas = artistas.drop_duplicates(subset="nomination_id", keep="first").copy()
    artistas["artista_id"] = artistas["entity_id"].fillna(artistas["name_key"])
    return artistas[["nomination_id", "artista_id"]]


def criar_features(indicacoes, creditos):
    """Monta a tabela final com as variáveis de entrada e o alvo."""
    base = indicacoes.merge(identificar_artista_principal(creditos), on="nomination_id", how="left")
    # Se por algum motivo não houver crédito de artista, usa o nome como aparece
    base["artista_id"] = base["artista_id"].fillna(base["performing_artists"].str.lower())

    # Alvo: 1 = venceu, 0 = não venceu
    base["venceu"] = base["is_winner"].astype(int)

    # Histórico do artista ANTES de cada cerimônia.
    # Somamos por artista e por cerimônia, e depois acumulamos ao longo do tempo.
    por_cerimonia = (
        base.groupby(["artista_id", "ceremony_number"])
        .agg(indicacoes_na_noite=("venceu", "size"), vitorias_na_noite=("venceu", "sum"))
        .reset_index()
        .sort_values(["artista_id", "ceremony_number"])
    )
    agrupado = por_cerimonia.groupby("artista_id")
    # cumsum() soma tudo até a cerimônia atual; subtraindo a própria cerimônia,
    # sobra só o que aconteceu ANTES dela.
    por_cerimonia["indicacoes_anteriores"] = (
        agrupado["indicacoes_na_noite"].cumsum() - por_cerimonia["indicacoes_na_noite"]
    )
    por_cerimonia["vitorias_anteriores"] = (
        agrupado["vitorias_na_noite"].cumsum() - por_cerimonia["vitorias_na_noite"]
    )
    base = base.merge(
        por_cerimonia[["artista_id", "ceremony_number", "indicacoes_na_noite",
                       "indicacoes_anteriores", "vitorias_anteriores"]],
        on=["artista_id", "ceremony_number"],
        how="left",
    )

    # Quantos indicados disputam a mesma categoria na mesma cerimônia
    base["concorrentes"] = base.groupby(["ceremony_number", "category_id"])["nomination_id"].transform("size")

    # Quantas pessoas aparecem nos créditos da obra (produtores, compositores...)
    num_creditos = creditos.groupby("nomination_id").size().rename("num_creditos")
    base = base.merge(num_creditos, on="nomination_id", how="left")
    base["num_creditos"] = base["num_creditos"].fillna(1).astype(int)

    # Tem artista convidado? (featuring)
    base["tem_participacao"] = (
        base["performing_artists"].str.contains(r"\bfeat", case=False, regex=True).astype(int)
    )

    # Primeira indicação da carreira?
    base["primeira_indicacao"] = (base["indicacoes_anteriores"] == 0).astype(int)

    # Comparação com os RIVAIS da mesma categoria na mesma cerimônia.
    # Ter 3 indicações não diz muito sozinho: importa se os rivais têm mais ou menos.
    # rank(ascending=False) dá posição 1 para quem tem o MAIOR valor (empates
    # ficam com a mesma posição).
    rivais = base.groupby(["ceremony_number", "category_id"])
    base["posicao_indicacoes_noite"] = rivais["indicacoes_na_noite"].rank(ascending=False, method="min").astype(int)
    base["posicao_historico"] = rivais["indicacoes_anteriores"].rank(ascending=False, method="min").astype(int)
    base["posicao_vitorias"] = rivais["vitorias_anteriores"].rank(ascending=False, method="min").astype(int)

    base = base.rename(columns={"category_id": "categoria", "ceremony_year": "ano"})
    colunas = ["nomination_id", "ano", "performing_artists", "work_title",
               "categoria", "indicacoes_anteriores", "vitorias_anteriores",
               "indicacoes_na_noite", "concorrentes", "num_creditos",
               "tem_participacao", "primeira_indicacao", "posicao_indicacoes_noite",
               "posicao_historico", "posicao_vitorias", "venceu"]
    return base[colunas]
