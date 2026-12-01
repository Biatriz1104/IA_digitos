"""
calibrar_limiar.py - confere o limiar de rejeicao de Chow na VALIDACAO da Base do Quadro.

Pontuacao da Tabela 3: digito certo +1 | digito rejeitado 0 | digito errado -1
                       simbolo intruso rejeitado +1 | simbolo lido como digito -1
O limiar teorico de Chow (so com os custos de digito) e 0.5. Como a softmax e superconfiante
(e os simbolos nao sao digitos), o limiar que maximiza a pontuacao costuma ser maior: aqui voce
mede isso nos dados. Usa SO a validacao; o teste nao e tocado.

Uso:  python calibrar_limiar.py [--modelo pesos/CustomCNN_quadro.keras]
Obs.: este script avalia quadros isolados (sem fusao). Com a fusao bayesiana a confianca sobe,
      entao confira tambem nos videos de validacao pelo --log do app.py.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow import keras

from tratamento_quadro import carregar_recortes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="pesos/CustomCNN_quadro.keras")
    args = ap.parse_args()

    x, y, df = carregar_recortes(conjuntos=("validacao",), incluir_simbolos=True)
    simb = (y == "simbolo")
    modelo = keras.models.load_model(args.modelo)
    p = modelo.predict(x[..., None], verbose=0)
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    y_dig = np.array([int(v) if v != "simbolo" else -1 for v in y])
    n_dig, n_sim = int((~simb).sum()), int(simb.sum())
    print(f"Validacao: {n_dig} digitos e {n_sim} simbolos | escritores: {sorted(df.escritor.unique())}")

    linhas = []
    for t in np.round(np.arange(0.30, 1.0, 0.01), 2):
        aceito = conf >= t
        certo = (aceito & ~simb & (pred == y_dig)).sum()
        errado = (aceito & ~simb & (pred != y_dig)).sum()
        simb_rej = (~aceito & simb).sum()
        simb_lido = (aceito & simb).sum()
        pontos = certo - errado + simb_rej - simb_lido
        linhas.append({"limiar": t, "pontos": int(pontos), "pontos_por_item": pontos / len(y),
                       "digitos_certos": int(certo), "digitos_errados": int(errado),
                       "digitos_rejeitados": int(n_dig - certo - errado),
                       "simbolos_rejeitados": int(simb_rej), "simbolos_lidos": int(simb_lido)})
    tab = pd.DataFrame(linhas)
    Path("resultados").mkdir(exist_ok=True)
    tab.to_csv("resultados/calibracao_limiar.csv", index=False)

    melhor = tab.loc[tab.pontos.idxmax()]
    teorico = tab.loc[(tab.limiar - 0.5).abs().idxmin()]
    print("\nLimiar teorico (0.5):\n", teorico.to_string())
    print("\nMelhor limiar na validacao (primeiro maximo):\n", melhor.to_string())
    print("\nCom poucos itens, varios limiares empatam: prefira um valor no meio do platô, nao a ponta.")

    plt.figure(figsize=(8, 4.5))
    plt.plot(tab.limiar, tab.pontos_por_item)
    plt.axvline(0.5, ls="--", color="gray", label="Chow teorico (0.5)")
    plt.axvline(melhor.limiar, ls=":", color="red", label=f"melhor ({melhor.limiar:.2f})")
    plt.xlabel("limiar de rejeicao")
    plt.ylabel("pontos por item (validacao)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("resultados/calibracao_limiar.png", dpi=150)
    print("Salvo: resultados/calibracao_limiar.csv e .png")


if __name__ == "__main__":
    main()
