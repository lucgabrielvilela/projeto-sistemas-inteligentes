"""Predição com os modelos já treinados (usado pela página web da Fase 4).

Este módulo NÃO treina nada: só carrega os arquivos .joblib gerados na
Fase 2 e faz a previsão. Assim a interface fica separada do treino.
"""

import joblib
import pandas as pd

from src.config import COLUNAS_ENTRADA, PASTA_DADOS_PROCESSADOS, PASTA_MODELOS
from src.modelos import ARQUIVOS_MODELOS


def carregar_modelos():
    """Carrega os 4 modelos treinados, na ordem em que aparecem na página."""
    return {nome: joblib.load(PASTA_MODELOS / arquivo) for nome, arquivo in ARQUIVOS_MODELOS.items()}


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
    """Devolve, para cada modelo, se vence e a probabilidade de vencer."""
    entrada = montar_entrada(dados)
    resultados = []
    for nome, modelo in modelos.items():
        probabilidade = float(modelo.predict_proba(entrada)[0, 1])
        resultados.append({
            "modelo": nome,
            "vence": bool(modelo.predict(entrada)[0]),
            "probabilidade": round(probabilidade * 100, 1),
        })
    return resultados


def carregar_exemplos(ano_minimo=2024):
    """Indicações reais recentes do conjunto de TESTE, para preencher o formulário.

    São do teste de propósito: os modelos nunca viram essas linhas no treino.
    """
    teste = pd.read_csv(PASTA_DADOS_PROCESSADOS / "teste.csv")
    recentes = teste[teste["ano"] >= ano_minimo].sort_values(["ano", "categoria"], ascending=[False, True])
    recentes = recentes.fillna({"work_title": ""})
    return recentes.to_dict(orient="records")
