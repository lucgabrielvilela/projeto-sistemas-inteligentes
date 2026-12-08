"""Predição com os modelos já treinados (usado pela página web da Fase 4).

Este módulo NÃO treina nada: só carrega os arquivos .joblib gerados na
Fase 2 e faz a previsão. Assim a interface fica separada do treino.
"""

import joblib
import pandas as pd

from src.config import (ANO_INICIAL_PAGINA, COLUNAS_ENTRADA, NOMES_CATEGORIAS,
                        PASTA_DADOS_PROCESSADOS, PASTA_MODELOS)
from src.explicacao import EXPLICADORES
from src.modelos import ARQUIVOS_MODELOS


def carregar_modelos():
    """Carrega os 4 modelos treinados, na ordem em que aparecem na página."""
    modelos = {nome: joblib.load(PASTA_MODELOS / arquivo) for nome, arquivo in ARQUIVOS_MODELOS.items()}
    # Na página a previsão é de uma linha só: rodar em paralelo (n_jobs=-1,
    # usado no treino da Random Forest) só deixaria mais lento.
    for modelo in modelos.values():
        if "n_jobs" in modelo.named_steps["modelo"].get_params():
            modelo.named_steps["modelo"].set_params(n_jobs=1)
    return modelos


def montar_entrada(dados):
    """Converte os dados do formulário numa tabela de 1 linha no formato do treino."""
    indicacoes_anteriores = int(dados["indicacoes_anteriores"])
    linha = {
        "categoria": dados["categoria"],
        "indicacoes_anteriores": indicacoes_anteriores,
        "vitorias_anteriores": int(dados["vitorias_anteriores"]),
        "indicacoes_na_noite": int(dados["indicacoes_na_noite"]),
        "concorrentes": int(dados["concorrentes"]),
        "num_creditos": int(dados["num_creditos"]),
        "tem_participacao": int(dados.get("tem_participacao", 0)),
        # calculada automaticamente: é a primeira indicação se não há indicações anteriores
        "primeira_indicacao": int(indicacoes_anteriores == 0),
        "posicao_indicacoes_noite": int(dados["posicao_indicacoes_noite"]),
        "posicao_historico": int(dados["posicao_historico"]),
        "posicao_vitorias": int(dados["posicao_vitorias"]),
    }
    return pd.DataFrame([linha])[COLUNAS_ENTRADA]


def prever(modelos, dados):
    """Devolve, para cada modelo, se vence, a probabilidade e uma explicação curta."""
    entrada = montar_entrada(dados)
    resultados = []
    for nome, modelo in modelos.items():
        probabilidade = float(modelo.predict_proba(entrada)[0, 1])
        resultados.append({
            "modelo": nome,
            "vence": bool(modelo.predict(entrada)[0]),
            "probabilidade": round(probabilidade * 100, 1),
            "explicacao": EXPLICADORES[nome](modelo, entrada),
        })
    return resultados


def carregar_exemplos(ano_minimo=ANO_INICIAL_PAGINA):
    """TODAS as indicações reais a partir de ano_minimo, para a página web.

    Cada exemplo leva junto a lista de todos os indicados da mesma categoria
    naquele ano, com o vencedor marcado, para a página mostrar a disputa.
    Também diz se a indicação foi usada no TREINO (o modelo já viu) ou no
    TESTE (o modelo nunca viu), conforme a divisão 80/20 da Fase 1.
    """
    todos = pd.read_csv(PASTA_DADOS_PROCESSADOS / "grammy_features.csv")
    ids_teste = set(pd.read_csv(PASTA_DADOS_PROCESSADOS / "teste.csv")["nomination_id"])
    todos["conjunto"] = ["teste" if i in ids_teste else "treino" for i in todos["nomination_id"]]

    # Número da cerimônia vem no começo do ID (ex.: "68-AOTY-01" -> 68)
    todos["cerimonia"] = todos["nomination_id"].str.split("-").str[0].astype(int)
    todos["work_title"] = todos["work_title"].fillna("")

    # Ordem: ano mais recente primeiro, categorias na ordem do config,
    # e dentro da categoria o vencedor primeiro
    ordem_categoria = {codigo: i for i, codigo in enumerate(NOMES_CATEGORIAS)}
    recentes = todos[todos["ano"] >= ano_minimo].copy()
    recentes["ordem_categoria"] = recentes["categoria"].map(ordem_categoria)
    recentes = recentes.sort_values(["ano", "ordem_categoria", "venceu", "indicacoes_na_noite"],
                                    ascending=[False, True, False, False])

    colunas_rival = ["nomination_id", "performing_artists", "work_title", "indicacoes_anteriores",
                     "vitorias_anteriores", "indicacoes_na_noite", "venceu"]
    exemplos = []
    for exemplo in recentes.drop(columns="ordem_categoria").to_dict(orient="records"):
        disputa = recentes[(recentes["cerimonia"] == exemplo["cerimonia"]) &
                           (recentes["categoria"] == exemplo["categoria"])]
        exemplo["rivais"] = disputa[colunas_rival].to_dict(orient="records")
        vencedores = disputa[disputa["venceu"] == 1]
        exemplo["vencedor"] = " e ".join(
            f"{v.performing_artists}" + (f" — {v.work_title}" if v.work_title else "")
            for v in vencedores.itertuples()
        )
        exemplos.append(exemplo)
    return exemplos

