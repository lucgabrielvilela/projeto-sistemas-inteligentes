"""Explicações curtas de POR QUE cada modelo deu a sua resposta.

Usado pela página web: depois da previsão, cada algoritmo ganha uma frase
explicando a decisão, de acordo com o jeito que ele funciona:

- KNN: quem são os K indicados mais parecidos no treino e se eles venceram.
- Árvore de Decisão: o caminho de perguntas que a árvore fez até a resposta.
- Naive Bayes: quais informações mais aumentaram ou diminuíram a chance.
- Regressão Logística: quais pesos mais aumentaram ou diminuíram a chance.
"""

import math

import numpy as np
import pandas as pd

from src.config import NOMES_CATEGORIAS, PASTA_DADOS_PROCESSADOS

# Nome amigável de cada variável, para as frases da página
ROTULOS = {
    "indicacoes_anteriores": "indicações em anos anteriores",
    "vitorias_anteriores": "vitórias em anos anteriores",
    "indicacoes_na_noite": "indicações nesta cerimônia",
    "concorrentes": "indicados na categoria",
    "num_creditos": "pessoas creditadas",
    "tem_participacao": "artista convidado",
    "primeira_indicacao": "primeira indicação da carreira",
    "posicao_indicacoes_noite": "posição entre os rivais em indicações nesta cerimônia",
    "posicao_historico": "posição entre os rivais em indicações anteriores",
    "posicao_vitorias": "posição entre os rivais em vitórias anteriores",
}

# Base de treino: o KNN "lembra" dela para achar os vizinhos
_TREINO = pd.read_csv(PASTA_DADOS_PROCESSADOS / "treino.csv")


def _nomes_colunas(modelo):
    """Nomes das colunas depois do One-Hot (ex.: 'categoria_AOTY', 'indicacoes_na_noite')."""
    return [n.split("__", 1)[1] for n in modelo.named_steps["preprocessamento"].get_feature_names_out()]


def _descrever(coluna, valor):
    """Transforma 'coluna = valor' numa frase curta."""
    if coluna.startswith("categoria_"):
        return f"categoria {NOMES_CATEGORIAS[coluna.split('_', 1)[1]]}"
    if coluna == "primeira_indicacao":
        return f"{'é' if valor else 'não é'} {ROTULOS[coluna]}"
    if coluna == "tem_participacao":
        return f"{'tem' if valor else 'não tem'} {ROTULOS[coluna]}"
    return f"{ROTULOS[coluna]} = {int(valor)}"


def explicar_knn(modelo, entrada):
    """Mostra os K vizinhos mais parecidos do treino e quantos venceram."""
    x = modelo.named_steps["preprocessamento"].transform(entrada)
    knn = modelo.named_steps["modelo"]
    _, indices = knn.kneighbors(x)
    vizinhos = _TREINO.iloc[indices[0]]
    venceram = int(vizinhos["venceu"].sum())
    nomes = "; ".join(
        f"{v.performing_artists}, {NOMES_CATEGORIAS[v.categoria]} {v.ano} ({'venceu' if v.venceu else 'perdeu'})"
        for v in vizinhos.itertuples()
    )
    verbo = "venceu" if venceram == 1 else "venceram"
    return (f"Dos {knn.n_neighbors} indicados mais parecidos no treino, {venceram} {verbo}: {nomes}. "
            f"Ele só diz \"vence\" se a maioria ({knn.n_neighbors // 2 + 1}) venceu.")


def explicar_arvore(modelo, entrada):
    """Lista as perguntas que a árvore fez até chegar na folha."""
    x = modelo.named_steps["preprocessamento"].transform(entrada)
    arvore = modelo.named_steps["modelo"].tree_
    colunas = _nomes_colunas(modelo)
    no = 0
    passos = []
    while arvore.children_left[no] != -1:  # -1 = chegou numa folha
        coluna = colunas[arvore.feature[no]]
        limite = arvore.threshold[no]
        valor = x[0, arvore.feature[no]]
        if coluna.startswith("categoria_"):
            nome = NOMES_CATEGORIAS[coluna.split("_", 1)[1]]
            passos.append(f"é {nome}" if valor > limite else f"não é {nome}")
        else:
            # as variáveis são inteiras: "<= 1,5" é o mesmo que "<= 1"
            sinal = f"≤ {math.floor(limite)}" if valor <= limite else f"≥ {math.ceil(limite)}"
            passos.append(f"{ROTULOS[coluna]} {sinal} (é {int(valor)})")
        no = arvore.children_left[no] if valor <= limite else arvore.children_right[no]
    resposta = "vence" if modelo.named_steps["modelo"].classes_[arvore.value[no][0].argmax()] == 1 else "não vence"
    return "Perguntas da árvore: " + " → ".join(passos) + f". Essa folha responde \"{resposta}\"."


def explicar_naive_bayes(modelo, entrada):
    """Mostra as informações que mais puxaram a chance para cima e para baixo."""
    x = modelo.named_steps["preprocessamento"].transform(entrada)[0]
    nb = modelo.named_steps["modelo"]
    colunas = _nomes_colunas(modelo)
    valores_originais = dict(zip(colunas, np.ravel(_valores_originais(entrada, colunas))))

    # Quanto cada coluna favorece "venceu" (1) contra "não venceu" (0):
    # log da verossimilhança gaussiana de cada classe, coluna por coluna.
    def log_gauss(classe):
        media, variancia = nb.theta_[classe], nb.var_[classe]
        return -0.5 * np.log(2 * np.pi * variancia) - (x - media) ** 2 / (2 * variancia)

    contribuicao = log_gauss(1) - log_gauss(0)
    ordem = np.argsort(contribuicao)
    a_favor = colunas[ordem[-1]]
    contra = colunas[ordem[0]]
    return (f"Começa com {nb.class_prior_[1]:.0%} de chance (a proporção de vencedores no treino). "
            f"O que mais aumentou a chance: {_descrever(a_favor, valores_originais[a_favor])}. "
            f"O que mais diminuiu: {_descrever(contra, valores_originais[contra])}.")


def _valores_originais(entrada, colunas):
    """Valores da entrada antes da padronização, na mesma ordem das colunas do modelo."""
    linha = entrada.iloc[0]
    valores = []
    for coluna in colunas:
        if coluna.startswith("categoria_"):
            valores.append(int(linha["categoria"] == coluna.split("_", 1)[1]))
        else:
            valores.append(linha[coluna])
    return valores


def explicar_regressao_logistica(modelo, entrada):
    """Mostra quais variáveis mais puxaram a soma (peso x valor) para cima e para baixo."""
    x = modelo.named_steps["preprocessamento"].transform(entrada)[0]
    regressao = modelo.named_steps["modelo"]
    colunas = _nomes_colunas(modelo)
    valores_originais = dict(zip(colunas, _valores_originais(entrada, colunas)))

    # Cada variável contribui com peso x valor (valor já padronizado)
    contribuicao = regressao.coef_[0] * x
    ordem = np.argsort(contribuicao)
    a_favor = colunas[ordem[-1]]
    contra = colunas[ordem[0]]
    return (f"Ela soma peso × valor de cada informação e transforma a soma em probabilidade. "
            f"O que mais aumentou a chance: {_descrever(a_favor, valores_originais[a_favor])}. "
            f"O que mais diminuiu: {_descrever(contra, valores_originais[contra])}.")


EXPLICADORES = {
    "KNN": explicar_knn,
    "Árvore de Decisão": explicar_arvore,
    "Naive Bayes": explicar_naive_bayes,
    "Regressão Logística": explicar_regressao_logistica,
}
