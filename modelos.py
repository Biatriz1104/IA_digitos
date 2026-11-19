"""
modelos.py - Treinamento e experimentos E1 e E2 (PP02)

Etapas (rode uma por vez, na ordem):
    python modelos.py --etapa mnist      # treina MLP, LeNet-5 e CNN no MNIST (treino 55k, validacao 5k)
    python modelos.py --etapa finetune   # ajuste fino com a Base do Quadro (treino/validacao por escritor)
    python modelos.py --etapa avaliar    # E1, deslocamento e E2  (USA OS TESTES: so rode no final)
    python modelos.py --etapa tudo       # as tres, em sequencia

Antes da etapa "avaliar", processe os escritores de teste do Quadro:
    python tratamento_quadro.py --raiz numeros --conjuntos teste
    python tratamento_isolado.py --raiz fotos_numeros --conjuntos teste

Saidas:
    pesos/       <modelo>_mnist.keras|.weights.h5   e   <modelo>_quadro.keras|.weights.h5
    resultados/  tabelas (.csv), curvas, matrizes de confusao e exemplos de erros (.png)

Regras respeitadas:
    * teste do MNIST usado uma unica vez (etapa avaliar, com os pesos treinados so no MNIST);
    * esquecimento do MNIST apos o ajuste fino e medido na VALIDACAO do MNIST, nao no teste;
    * data augmentation so no treino (MNIST e Quadro); validacao e teste sem augmentation;
    * hiperparametros do ajuste fino escolhidos pelos escritores de validacao do Quadro.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

# tratamento_base.py executa a preparacao do MNIST ao ser importado
# (carrega, divide 55k/5k/10k, normaliza) e expoe as variaveis abaixo.
from tratamento_base import (SEED, GeradorAumentado, para_cnn, para_lenet, para_mlp,
                             x_test, x_train, x_val, y_test, y_train, y_val)
from tratamento_quadro import carregar_recortes

PESOS = Path("pesos")
RES = Path("resultados")

# ---------- hiperparametros ----------
EPOCAS_MNIST = 20
LR_MNIST = 1e-3
BATCH_MNIST = 128

EPOCAS_FT = 40
BATCH_FT = 32
LRS_FT = [3e-4, 1e-4, 3e-5]     # busca feita com a validacao do Quadro
REPETICOES_FT = 8               # a base do Quadro e pequena: repete as passadas por "epoca" (cada uma com augmentation nova)


# ============================================================
# MODELOS
# ============================================================
def criar_mlp():
    return keras.Sequential([
        keras.Input(shape=(784,)),
        layers.Dense(256, activation="relu"),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ], name="MLP")


def criar_lenet5():
    # Simplificacoes declaradas: tanh e subamostragem por media (AveragePooling) como no original,
    # conexao completa S2-C3 e softmax no lugar das unidades RBF. ~61.7 mil parametros.
    return keras.Sequential([
        keras.Input(shape=(32, 32, 1)),
        layers.Conv2D(6, (5, 5), activation="tanh"),      # C1
        layers.AveragePooling2D((2, 2)),                  # S2
        layers.Conv2D(16, (5, 5), activation="tanh"),     # C3
        layers.AveragePooling2D((2, 2)),                  # S4
        layers.Conv2D(120, (5, 5), activation="tanh"),    # C5
        layers.Flatten(),
        layers.Dense(84, activation="tanh"),              # F6
        layers.Dense(10, activation="softmax"),
    ], name="LeNet5")


def criar_custom_cnn():
    return keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), padding="same"),
        layers.LeakyReLU(negative_slope=0.01),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), padding="same"),
        layers.LeakyReLU(negative_slope=0.01),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), padding="same"),
        layers.LeakyReLU(negative_slope=0.01),
        layers.BatchNormalization(),
        layers.Flatten(),
        layers.Dropout(0.4),
        layers.Dense(10, activation="softmax"),
    ], name="CustomCNN")


CONFIG = {
    "MLP": (criar_mlp, para_mlp),
    "LeNet5": (criar_lenet5, para_lenet),
    "CustomCNN": (criar_custom_cnn, para_cnn),
}


# ============================================================
# UTILIDADES
# ============================================================
def compilar(modelo, lr):
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def salvar_modelo(modelo, nome, sufixo):
    PESOS.mkdir(exist_ok=True)
    modelo.save(PESOS / f"{nome}_{sufixo}.keras")
    modelo.save_weights(PESOS / f"{nome}_{sufixo}.weights.h5")


def carregar_modelo(nome, sufixo):
    caminho = PESOS / f"{nome}_{sufixo}.keras"
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} nao existe. Rode a etapa anterior antes.")
    return keras.models.load_model(caminho)


def salvar_hist(hist, arquivo):
    RES.mkdir(exist_ok=True)
    with open(RES / arquivo, "w") as f:
        json.dump({k: [float(v) for v in vs] for k, vs in hist.items()}, f)


def ler_hist(arquivo):
    with open(RES / arquivo) as f:
        return json.load(f)


def plotar_curvas(historicos, titulo, arquivo):
    RES.mkdir(exist_ok=True)
    fig, eixos = plt.subplots(1, 2, figsize=(13, 4.8))
    for nome, h in historicos.items():
        linha = eixos[0].plot(h["loss"], label=f"{nome} treino")[0]
        eixos[0].plot(h["val_loss"], "--", color=linha.get_color(), label=f"{nome} validacao")
        linha = eixos[1].plot(h["accuracy"], label=f"{nome} treino")[0]
        eixos[1].plot(h["val_accuracy"], "--", color=linha.get_color(), label=f"{nome} validacao")
    eixos[0].set_title(f"{titulo} - perda")
    eixos[1].set_title(f"{titulo} - acuracia")
    for ax in eixos:
        ax.set_xlabel("epoca")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RES / arquivo, dpi=150)
    plt.close(fig)


def resumo_quadro(nome_conjunto, y, df):
    print(f"  Quadro {nome_conjunto}: {len(y)} recortes | escritores: {sorted(df.escritor.unique())}")
    print(f"    por classe: {np.bincount(y, minlength=10).tolist()}")
    print(f"    por condicao: {df.condicao.value_counts().to_dict()} | por formato: {df.formato.value_counts().to_dict()}")


# ============================================================
# ETAPA 1 - TREINO E VALIDACAO NO MNIST
# ============================================================
def etapa_mnist():
    historicos = {}
    for nome, (criar, fmt) in CONFIG.items():
        print(f"\n========== MNIST: {nome} ==========")
        keras.utils.set_random_seed(SEED)
        modelo = criar()
        compilar(modelo, LR_MNIST)
        modelo.summary()

        gerador = GeradorAumentado(x_train, y_train, formatador=fmt, batch_size=BATCH_MNIST, seed=SEED)
        es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
        h = modelo.fit(gerador, epochs=EPOCAS_MNIST,
                       validation_data=(fmt(x_val), y_val), callbacks=[es], verbose=2)

        val_loss, val_acc = modelo.evaluate(fmt(x_val), y_val, verbose=0)
        print(f"{nome}: validacao MNIST -> perda {val_loss:.4f} | acuracia {val_acc:.4f}")
        salvar_modelo(modelo, nome, "mnist")
        salvar_hist(h.history, f"hist_mnist_{nome}.json")
        historicos[nome] = h.history

    plotar_curvas(historicos, "MNIST", "curvas_mnist.png")
    print("\nPesos em pesos/*_mnist.*  |  curvas em resultados/curvas_mnist.png")
    print("(o teste do MNIST NAO foi tocado nesta etapa)")


# ============================================================
# ETAPA 2 - AJUSTE FINO COM A BASE DO QUADRO
# ============================================================
class GeradorQuadro(GeradorAumentado):
    """Mesmo gerador do MNIST (augmentation nova a cada passada, so no treino), mas com
    `repeticoes` passadas por epoca, porque a base do Quadro e pequena."""

    def __init__(self, *args, repeticoes=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.repeticoes = repeticoes

    def __len__(self):
        return int(np.ceil(len(self.x) / self.batch_size)) * self.repeticoes

    def __getitem__(self, idx):
        n = int(np.ceil(len(self.x) / self.batch_size))
        return super().__getitem__(idx % n)


def etapa_finetune():
    print("\nCarregando Base do Quadro (sequencial + isolado), SEM o teste...")
    xq_tr, yq_tr, df_tr = carregar_recortes(conjuntos=("treino",))
    xq_va, yq_va, df_va = carregar_recortes(conjuntos=("validacao",))
    resumo_quadro("treino", yq_tr, df_tr)
    resumo_quadro("validacao", yq_va, df_va)

    linhas, historicos = [], {}
    for nome, (criar, fmt) in CONFIG.items():
        print(f"\n========== AJUSTE FINO: {nome} ==========")
        base = carregar_modelo(nome, "mnist")
        compilar(base, 1e-4)
        l0, a0 = base.evaluate(fmt(xq_va), yq_va, verbose=0)
        print(f"antes do ajuste: validacao Quadro -> perda {l0:.4f} | acuracia {a0:.4f}")
        linhas.append({"modelo": nome, "lr": "sem ajuste", "melhor_epoca": 0, "val_quadro_loss": l0,
                       "val_quadro_acc": a0, "val_mnist_acc": np.nan, "escolhido": ""})

        melhor = None
        for lr in LRS_FT:
            keras.utils.set_random_seed(SEED)
            m = carregar_modelo(nome, "mnist")
            compilar(m, lr)
            ger = GeradorQuadro(xq_tr, yq_tr, formatador=fmt, batch_size=BATCH_FT,
                                seed=SEED, repeticoes=REPETICOES_FT)
            es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
            h = m.fit(ger, epochs=EPOCAS_FT, validation_data=(fmt(xq_va), yq_va),
                      callbacks=[es], verbose=0)
            ep = int(np.argmin(h.history["val_loss"]))
            vl, va = h.history["val_loss"][ep], h.history["val_accuracy"][ep]
            # esquecimento: acuracia na VALIDACAO do MNIST (o teste fica reservado)
            _, mnist_va = m.evaluate(fmt(x_val), y_val, verbose=0)
            print(f"  lr={lr:g}: melhor epoca {ep + 1} | val Quadro perda {vl:.4f} acc {va:.4f} | val MNIST acc {mnist_va:.4f}")
            linhas.append({"modelo": nome, "lr": lr, "melhor_epoca": ep + 1, "val_quadro_loss": vl,
                           "val_quadro_acc": va, "val_mnist_acc": mnist_va, "escolhido": ""})
            if melhor is None or vl < melhor["vl"]:
                melhor = {"vl": vl, "lr": lr, "modelo": m, "hist": h.history, "idx": len(linhas) - 1}

        linhas[melhor["idx"]]["escolhido"] = "x"
        print(f"  -> escolhido lr={melhor['lr']:g}")
        salvar_modelo(melhor["modelo"], nome, "quadro")
        salvar_hist(melhor["hist"], f"hist_quadro_{nome}.json")
        historicos[nome] = melhor["hist"]

    RES.mkdir(exist_ok=True)
    tab = pd.DataFrame(linhas)
    tab.to_csv(RES / "finetune_busca.csv", index=False)
    print("\n", tab.to_string(index=False))
    plotar_curvas(historicos, "Ajuste fino (Quadro)", "curvas_finetune.png")
    print("\nPesos em pesos/*_quadro.*  |  busca em resultados/finetune_busca.csv")
    print("(os escritores de teste NAO foram tocados nesta etapa)")


# ============================================================
# ETAPA 3 - AVALIACAO FINAL (E1, deslocamento, E2)
# ============================================================
def medir_tempo(modelo, x, n=100):
    """Tempo medio (ms) de uma chamada de inferencia com o lote x."""
    for _ in range(10):
        modelo(x, training=False).numpy()
    t0 = time.perf_counter()
    for _ in range(n):
        modelo(x, training=False).numpy()
    return (time.perf_counter() - t0) / n * 1000


def deslocar(x, dx, dy):
    """Desloca as imagens dx pixels para a direita e dy para baixo (preenche com zeros)."""
    h, w = x.shape[1:]
    saida = np.zeros_like(x)
    saida[:, dy:, dx:] = x[:, :h - dy, :w - dx]
    return saida


def plotar_confusoes(preds, y, arquivo, titulo):
    fig, eixos = plt.subplots(1, len(preds), figsize=(5.6 * len(preds), 5.2), squeeze=False)
    for ax, (nome, p) in zip(eixos[0], preds.items()):
        m = confusion_matrix(y, p, labels=np.arange(10))
        ax.imshow(m, cmap="Blues")
        ax.set_title(f"{nome} - {titulo}\nacuracia {np.mean(p == y):.3f}")
        ax.set_xlabel("predicao")
        ax.set_ylabel("rotulo real")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        for i in range(10):
            for j in range(10):
                if m[i, j]:
                    ax.text(j, i, m[i, j], ha="center", va="center", fontsize=8,
                            color="white" if m[i, j] > m.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(RES / arquivo, dpi=150)
    plt.close(fig)


def plotar_erros(x, y, preds, arquivo, n=12):
    rng = np.random.default_rng(SEED)
    fig, eixos = plt.subplots(len(preds), n, figsize=(1.35 * n, 1.9 * len(preds)), squeeze=False)
    for lin, (nome, p) in enumerate(preds.items()):
        erros = np.where(p != y)[0]
        escolha = rng.choice(erros, size=min(n, len(erros)), replace=False) if len(erros) else []
        for col in range(n):
            ax = eixos[lin, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col < len(escolha):
                i = escolha[col]
                ax.imshow(x[i], cmap="gray")
                ax.set_title(f"{y[i]}→{p[i]}", fontsize=9)
            else:
                ax.axis("off")
            if col == 0:
                ax.set_ylabel(nome, fontsize=9)
    fig.suptitle("Exemplos de erros no teste do Quadro (real → previsto)")
    plt.tight_layout()
    plt.savefig(RES / arquivo, dpi=150)
    plt.close(fig)


def etapa_avaliar():
    RES.mkdir(exist_ok=True)

    # ---------------- E1: MNIST (teste usado UMA vez, pesos so-MNIST) ----------------
    print("\n===== E1: MNIST =====")
    linhas_e1, shift_h, shift_d = [], {}, {}
    for nome, (criar, fmt) in CONFIG.items():
        modelo = carregar_modelo(nome, "mnist")
        compilar(modelo, 1e-3)
        xt = fmt(x_test)
        _, acc = modelo.evaluate(xt, y_test, verbose=0)

        lote30 = xt[:30]
        t1 = medir_tempo(modelo, xt[:1])
        t30 = medir_tempo(modelo, lote30)
        h = ler_hist(f"hist_mnist_{nome}.json")
        linhas_e1.append({
            "modelo": nome,
            "parametros": modelo.count_params(),
            "acc_teste_mnist": acc,
            "melhor_val_acc": max(h["val_accuracy"]),
            "epocas_treinadas": len(h["loss"]),
            "ms_1_digito": t1,
            "ms_lote_30": t30,
            "ms_por_digito_no_lote": t30 / 30,
            "lote30_dentro_de_20ms": t30 <= 20.0,
        })

        # teste de deslocamento: 0 a 6 pixels (horizontal e diagonal)
        shift_h[nome] = [np.mean(np.argmax(modelo.predict(fmt(deslocar(x_test, d, 0)), verbose=0), 1) == y_test)
                         for d in range(7)]
        shift_d[nome] = [np.mean(np.argmax(modelo.predict(fmt(deslocar(x_test, d, d)), verbose=0), 1) == y_test)
                         for d in range(7)]

    e1 = pd.DataFrame(linhas_e1)
    e1.to_csv(RES / "E1_tabela.csv", index=False)
    print(e1.to_string(index=False))

    desl = pd.DataFrame({f"{n}_horizontal": v for n, v in shift_h.items()} |
                        {f"{n}_diagonal": v for n, v in shift_d.items()},
                        index=pd.Index(range(7), name="pixels"))
    desl.to_csv(RES / "deslocamento.csv")
    print("\nDeslocamento (acuracia no teste MNIST):\n", desl.round(4).to_string())
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, dados, titulo in [(eixos[0], shift_h, "deslocamento horizontal"),
                              (eixos[1], shift_d, "deslocamento diagonal")]:
        for nome, v in dados.items():
            ax.plot(range(7), v, marker="o", label=nome)
        ax.set_title(titulo)
        ax.set_xlabel("pixels")
        ax.grid(alpha=0.3)
        ax.legend()
    eixos[0].set_ylabel("acuracia no teste do MNIST")
    plt.tight_layout()
    plt.savefig(RES / "deslocamento.png", dpi=150)
    plt.close(fig)

    # ---------------- E2: Base do Quadro (escritores de teste) ----------------
    print("\n===== E2: Base do Quadro (teste) =====")
    try:
        xq, yq, dfq = carregar_recortes(conjuntos=("teste",))
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"Nao foi possivel carregar o teste do Quadro ({e}).\n"
                         "Processe antes: python tratamento_quadro.py --conjuntos teste  e  "
                         "python tratamento_isolado.py --conjuntos teste")
    dfq["condicao"] = dfq.condicao.str.replace(r"\(\d+\)$", "", regex=True)   # ref(3) -> ref
    resumo_quadro("teste", yq, dfq)

    linhas_e2, preds_final = [], {}
    condicoes = sorted(dfq.condicao.unique())
    for nome, (criar, fmt) in CONFIG.items():
        for sufixo, rotulo in [("mnist", "so MNIST"), ("quadro", "MNIST + ajuste fino")]:
            modelo = carregar_modelo(nome, sufixo)
            pred = np.argmax(modelo.predict(fmt(xq), verbose=0), axis=1)
            linha = {"modelo": nome, "treino": rotulo, "acc_geral": np.mean(pred == yq)}
            for c in condicoes:
                m = (dfq.condicao.values == c)
                linha[f"acc_{c}"] = np.mean(pred[m] == yq[m]) if m.any() else np.nan
            linhas_e2.append(linha)
            if sufixo == "quadro":
                preds_final[nome] = pred

    e2 = pd.DataFrame(linhas_e2)
    e2.to_csv(RES / "E2_tabela.csv", index=False)
    print(e2.round(4).to_string(index=False))

    plotar_confusoes(preds_final, yq, "E2_confusao.png", "Quadro (apos ajuste fino)")
    plotar_erros(xq, yq, preds_final, "E2_erros.png")
    print("\nSalvo em resultados/: E1_tabela.csv, deslocamento.csv/.png, E2_tabela.csv, "
          "E2_confusao.png, E2_erros.png")
    print("Lembrete: nao use estes resultados para continuar ajustando os modelos.")


# ============================================================
def main():
    ap = argparse.ArgumentParser(description="Treino e experimentos E1/E2 (PP02)")
    ap.add_argument("--etapa", required=True, choices=["mnist", "finetune", "avaliar", "tudo"])
    args = ap.parse_args()
    if args.etapa in ("mnist", "tudo"):
        etapa_mnist()
    if args.etapa in ("finetune", "tudo"):
        etapa_finetune()
    if args.etapa in ("avaliar", "tudo"):
        etapa_avaliar()


if __name__ == "__main__":
    main()
