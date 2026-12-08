"""FASE 1 - Análise exploratória e pré-processamento.

Como rodar (na raiz do projeto):
    python -m src.fase1_preprocessamento

O que este script faz:
    1. Carrega a base do Grammy (indicações e créditos).
    2. Limpa os dados: duplicados, casos especiais e nulos.
    3. Cria as variáveis (features) a partir do histórico de cada artista.
    4. Faz a análise exploratória e mostra os números no terminal.
    5. Divide em treino (80%) e teste (20%) e salva em data/processed/.
    6. Mostra como ficam os dados depois do One-Hot e da padronização.
"""

from sklearn.model_selection import train_test_split

from src.config import (ALVO, COLUNAS_ENTRADA, COLUNAS_NUMERICAS, NOMES_CATEGORIAS,
                        PASTA_DADOS_PROCESSADOS, SEMENTE, TAMANHO_TESTE)
from src.dados import carregar_bases, criar_features, limpar_indicacoes
from src.preprocessamento import criar_preprocessador


def analise_exploratoria(base):
    """Imprime as estatísticas da análise exploratória."""
    print("\n=== ANÁLISE EXPLORATÓRIA ===")
    print(f"Total de indicações: {len(base)}  |  Cerimônias: {base['ano'].min()} a {base['ano'].max()}")

    proporcao = base[ALVO].value_counts(normalize=True)
    print(f"Venceram: {proporcao[1]:.1%}  |  Não venceram: {proporcao[0]:.1%}")
    print("-> Base DESBALANCEADA: um modelo que sempre chuta 'não vence' já acerta "
          f"{proporcao[0]:.1%}. Por isso a acurácia sozinha engana.")

    print("\nMédia de cada variável para quem venceu (1) e quem não venceu (0):")
    print(base.groupby(ALVO)[COLUNAS_NUMERICAS].mean().round(2).T)

    # Quanto mais indicações na mesma noite, maior a chance de vencer
    taxa = base.groupby(base["indicacoes_na_noite"].clip(upper=5))[ALVO].mean()
    print("\nTaxa de vitória por indicações do artista na mesma cerimônia (5 = 5 ou mais):")
    for indicacoes, valor in taxa.items():
        print(f"  {indicacoes}: {valor:.0%}")

    # Chance de vencer em cada categoria (depende de quantos concorrem)
    por_categoria = base.groupby("categoria")[ALVO].mean().sort_values(ascending=False)
    print("\nTaxa de vitória por categoria:")
    for codigo, valor in por_categoria.items():
        print(f"  {NOMES_CATEGORIAS[codigo]}: {valor:.0%}")


def main():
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
