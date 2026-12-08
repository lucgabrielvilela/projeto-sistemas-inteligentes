"""FASE 4 - Página web para o usuário final fazer previsões.

Como rodar (na raiz do projeto, depois da Fase 2):
    python -m app.app
Depois abra http://127.0.0.1:5000 no navegador.

Este arquivo só cuida da parte web (receber o formulário e mostrar a
resposta). Quem faz a previsão é o src/predicao.py, com os modelos já
treinados na Fase 2.
"""

from flask import Flask, render_template, request

from src.config import NOMES_CATEGORIAS
from src.predicao import carregar_exemplos, carregar_modelos, prever

app = Flask(__name__)

# Carregados uma única vez, quando o servidor sobe
MODELOS = carregar_modelos()
EXEMPLOS = carregar_exemplos()


@app.route("/", methods=["GET", "POST"])
def inicio():
    resultados = None
    dados = {}
    erro = None
    escolhido = None  # indicação real escolhida (só no modo "real")

    if request.method == "POST":
        dados = request.form.to_dict()
        try:
            resultados = prever(MODELOS, dados)
        except (KeyError, ValueError):
            erro = "Preencha todos os campos com números inteiros."

        # No modo real, compara a previsão com o que aconteceu de verdade
        indice = dados.get("exemplo", "")
        if resultados and dados.get("modo") == "real" and indice.isdigit() and int(indice) < len(EXEMPLOS):
            escolhido = EXEMPLOS[int(indice)]
            for r in resultados:
                r["acertou"] = r["vence"] == bool(escolhido["venceu"])

    return render_template(
        "index.html",
        categorias=NOMES_CATEGORIAS,
        exemplos=EXEMPLOS,
        dados=dados,
        resultados=resultados,
        escolhido=escolhido,
        erro=erro,
    )


if __name__ == "__main__":
    app.run(debug=False)
