"""FASE 1 - Análise exploratória e pré-processamento.

Como rodar (na raiz do projeto):
    python -m src.fase1_preprocessamento

O que este script faz:
    1. Carrega a base do Grammy (indicações e créditos).
    2. Limpa os dados: duplicados, casos especiais e nulos.
    3. Cria as variáveis (features) a partir do histórico de cada artista.
    4. Faz a análise exploratória e salva gráficos em reports/figuras/.
    5. Divide em treino (80%) e teste (20%) e salva em data/processed/.
    6. Mostra como ficam os dados depois do One-Hot e da padronização.
"""

import matplotlib
matplotlib.use("Agg")  # gera os gráficos direto em arquivo, sem abrir janela
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

from src.config import (ALVO, COLUNAS_ENTRADA, COLUNAS_NUMERICAS, NOMES_CATEGORIAS,
                        PASTA_DADOS_PROCESSADOS, PASTA_FIGURAS, SEMENTE, TAMANHO_TESTE)
from src.dados import carregar_bases, criar_features, limpar_indicacoes
from src.preprocessamento import criar_preprocessador


def analise_exploratoria(base):
    """Imprime estatísticas e salva os gráficos da análise exploratória."""
    print("\n=== ANÁLISE EXPLORATÓRIA ===")
    print(f"Total de indicações: {len(base)}  |  Cerimônias: {base['ano'].min()} a {base['ano'].max()}")

    proporcao = base[ALVO].value_counts(normalize=True)
    print(f"Venceram: {proporcao[1]:.1%}  |  Não venceram: {proporcao[0]:.1%}")
    print("-> Base DESBALANCEADA: um modelo que sempre chuta 'não vence' já acerta "
          f"{proporcao[0]:.1%}. Por isso a acurácia sozinha engana.")

    print("\nMédia de cada variável para quem venceu (1) e quem não venceu (0):")
    print(base.groupby(ALVO)[COLUNAS_NUMERICAS].mean().round(2).T)

    sns.set_theme(style="whitegrid")

    # Gráfico 1: quantos vencem x quantos não vencem
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(x=base[ALVO].map({0: "Não venceu", 1: "Venceu"}), ax=ax, color="#4C72B0")
    ax.set(title="Distribuição do alvo", xlabel="", ylabel="Indicações")
    fig.tight_layout()
    fig.savefig(PASTA_FIGURAS / "fase1_distribuicao_alvo.png", dpi=120)
    plt.close(fig)

    # Gráfico 2: taxa de vitória por número de indicações na mesma noite
    fig, ax = plt.subplots(figsize=(6, 4))
    taxa = base.groupby(base["indicacoes_na_noite"].clip(upper=5))[ALVO].mean()
    taxa.index = [str(i) if i < 5 else "5+" for i in taxa.index]
    taxa.plot(kind="bar", ax=ax, color="#55A868")
    ax.set(title="Chance de vencer x indicações na mesma noite",
           xlabel="Indicações do artista na cerimônia", ylabel="Taxa de vitória")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(PASTA_FIGURAS / "fase1_vitoria_por_indicacoes_na_noite.png", dpi=120)
    plt.close(fig)

    # Gráfico 3: taxa de vitória por categoria
    fig, ax = plt.subplots(figsize=(7, 4))
    por_categoria = base.groupby("categoria")[ALVO].mean().sort_values()
    por_categoria.index = por_categoria.index.map(NOMES_CATEGORIAS)
    por_categoria.plot(kind="barh", ax=ax, color="#C44E52")
    ax.set(title="Taxa de vitória por categoria", xlabel="Taxa de vitória", ylabel="")
    fig.tight_layout()
    fig.savefig(PASTA_FIGURAS / "fase1_vitoria_por_categoria.png", dpi=120)
    plt.close(fig)

    # Gráfico 4: correlação entre as variáveis numéricas e o alvo
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(base[COLUNAS_NUMERICAS + [ALVO]].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlação entre as variáveis")
    fig.tight_layout()
    fig.savefig(PASTA_FIGURAS / "fase1_correlacao.png", dpi=120)
    plt.close(fig)

    print(f"\nGráficos salvos em {PASTA_FIGURAS}")


def main():
    PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)
    PASTA_DADOS_PROCESSADOS.mkdir(parents=True, exist_ok=True)

    # 1. Carregar
    indicacoes, creditos = carregar_bases()

    # 2. Limpar
    indicacoes, resumo = limpar_indicacoes(indicacoes)
    print("=== LIMPEZA DOS DADOS ===")
    for chave, valor in resumo.items():
        print(f"{chave}: {valor}")

    # 3. Criar variáveis
    base = criar_features(indicacoes, creditos)
    base.to_csv(PASTA_DADOS_PROCESSADOS / "grammy_features.csv", index=False)

    # 4. Análise exploratória
    analise_exploratoria(base)

    # 5. Divisão treino/teste (80/20).
    #    stratify mantém a mesma proporção de vencedores nos dois conjuntos.
    treino, teste = train_test_split(
        base, test_size=TAMANHO_TESTE, random_state=SEMENTE, stratify=base[ALVO]
    )
    treino.to_csv(PASTA_DADOS_PROCESSADOS / "treino.csv", index=False)
    teste.to_csv(PASTA_DADOS_PROCESSADOS / "teste.csv", index=False)
    print("\n=== DIVISÃO TREINO/TESTE ===")
    print(f"Treino: {len(treino)} linhas ({treino[ALVO].mean():.1%} vencedores)")
    print(f"Teste:  {len(teste)} linhas ({teste[ALVO].mean():.1%} vencedores)")

    # 6. Demonstração do One-Hot + padronização (ajustado só no treino)
    preprocessador = criar_preprocessador()
    x_treino = preprocessador.fit_transform(treino[COLUNAS_ENTRADA])
    print("\n=== ENCODING E PADRONIZAÇÃO ===")
    print(f"Colunas antes: {len(COLUNAS_ENTRADA)}  |  depois: {x_treino.shape[1]}")
    print("(a coluna 'categoria' virou 10 colunas de 0/1 com o One-Hot)")
    print("Média das colunas numéricas depois da padronização (deve ser ~0):",
          x_treino[:, -len(COLUNAS_NUMERICAS):].mean(axis=0).round(2))


if __name__ == "__main__":
    main()
