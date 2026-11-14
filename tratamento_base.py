import os
import random
import time
import math
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from scipy.ndimage import gaussian_filter

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

(x_train_full, y_train_full), (x_test, y_test) = keras.datasets.mnist.load_data()

assert x_train_full.shape == (60000, 28, 28)
assert x_test.shape == (10000, 28, 28)

x_train, x_val, y_train, y_val = train_test_split(
    x_train_full, y_train_full,
    test_size=5000,
    stratify=y_train_full,
    random_state=SEED,
)

print("Treino:   ", x_train.shape, y_train.shape)
print("Validação:", x_val.shape, y_val.shape)
print("Teste:    ", x_test.shape, y_test.shape)

# ---------- 3. Normalização (0-255 -> 0-1) ----------
def normalizar(x):
    """Converte para float32 e divide por 255. Não aprende nada dos dados."""
    return x.astype("float32") / 255.0

x_train = normalizar(x_train)
x_val   = normalizar(x_val)
x_test  = normalizar(x_test)

# ---------- 4. Formatos de entrada de cada modelo ----------
def para_mlp(x):
    # (N, 28, 28) -> (N, 784)
    return x.reshape(len(x), 784)

def para_cnn(x):
    # (N, 28, 28) -> (N, 28, 28, 1)
    return x[..., np.newaxis]

def para_lenet(x):
    # (N, 28, 28) -> (N, 32, 32, 1), margem de 2 px de zeros
    x = np.pad(x, ((0, 0), (2, 2), (2, 2)), mode="constant", constant_values=0.0)
    return x[..., np.newaxis]

# ---------- 5. Verificações ----------
print("MLP:   ", para_mlp(x_train).shape)
print("CNN:   ", para_cnn(x_train).shape)
print("LeNet: ", para_lenet(x_train).shape)
print("Faixa de pixels:", x_train.min(), "a", x_train.max())
print("Classes no treino:", np.bincount(y_train))
print("Classes na validação:", np.bincount(y_val))
print("Classes no teste:", np.bincount(y_test))



#--------------aumentação de dados----------------


rng = np.random.default_rng(SEED)

# ---------- 6. Transformações individuais ----------
def transformacao_afim(img, rng, rot=15, escala=(0.85, 1.15), shear=0.2, trans=2):
    """Rotação + escala + cisalhamento + translação numa única matriz."""
    h, w = img.shape
    ang = np.deg2rad(rng.uniform(-rot, rot))
    s = rng.uniform(*escala)
    sh = rng.uniform(-shear, shear)
    tx, ty = rng.uniform(-trans, trans, size=2)

    # matriz 2x2: rotação * cisalhamento horizontal, vezes a escala
    R = np.array([[np.cos(ang), -np.sin(ang)],
                  [np.sin(ang),  np.cos(ang)]])
    S = np.array([[1, sh],
                  [0, 1]])
    A = s * (R @ S)

    # aplica em torno do centro da imagem
    centro = np.array([(w - 1) / 2, (h - 1) / 2])
    t = centro - A @ centro + np.array([tx, ty])
    M = np.hstack([A, t[:, None]]).astype("float32")

    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)

def distorcao_elastica(img, rng, alpha=34, sigma=4):
    """Simard et al. (2003): campo de deslocamento aleatório suavizado."""
    h, w = img.shape
    dx = gaussian_filter(rng.uniform(-1, 1, (h, w)), sigma) * alpha
    dy = gaussian_filter(rng.uniform(-1, 1, (h, w)), sigma) * alpha
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    mapa_x = (xs + dx).astype("float32")
    mapa_y = (ys + dy).astype("float32")
    return cv2.remap(img, mapa_x, mapa_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)

def erosao_ou_dilatacao(img, rng):
    """Muda a espessura do traço. Traço branco: erodir afina, dilatar engrossa."""
    kernel = np.ones((2, 2), np.uint8)
    if rng.random() < 0.5:
        return cv2.erode(img, kernel, iterations=1)
    return cv2.dilate(img, kernel, iterations=1)

def desfoque(img, rng):
    sigma = rng.uniform(0.5, 1.0)
    return cv2.GaussianBlur(img, (3, 3), sigmaX=sigma)

def ruido(img, rng):
    desvio = rng.uniform(0.02, 0.08)
    return np.clip(img + rng.normal(0, desvio, img.shape), 0.0, 1.0).astype("float32")

# ---------- 7. Combinação: cada transformação tem uma probabilidade ----------
PROBS = {
    "afim": 0.8,
    "elastica": 0.3,
    "espessura": 0.3,
    "desfoque": 0.2,
    "ruido": 0.3,
}

def aumentar_imagem(img, rng, probs=PROBS):
    img = img.astype("float32")
    if rng.random() < probs["afim"]:
        img = transformacao_afim(img, rng)
    if rng.random() < probs["elastica"]:
        img = distorcao_elastica(img, rng)
    if rng.random() < probs["espessura"]:
        img = erosao_ou_dilatacao(img, rng)
    if rng.random() < probs["desfoque"]:
        img = desfoque(img, rng)
    if rng.random() < probs["ruido"]:
        img = ruido(img, rng)
    return np.clip(img, 0.0, 1.0)

# ---------- 8. Visualização (para conferir e para o relatório) ----------
def mostrar_exemplos(x, y, n=8, n_versoes=5):
    fig, eixos = plt.subplots(n, n_versoes + 1, figsize=(1.6 * (n_versoes + 1), 1.6 * n))
    rng_vis = np.random.default_rng(0)
    for i in range(n):
        eixos[i, 0].imshow(x[i], cmap="gray")
        eixos[i, 0].set_title(f"original ({y[i]})", fontsize=8)
        for j in range(1, n_versoes + 1):
            eixos[i, j].imshow(aumentar_imagem(x[i], rng_vis), cmap="gray")
        for ax in eixos[i]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig("exemplos_augmentation.png", dpi=150)
    plt.show()

# mostrar_exemplos(x_train, y_train)   # descomente para visualizar

# ---------- 9. Gerador: aumenta a cada época, só no treino ----------
Base = getattr(keras.utils, "PyDataset", None) or keras.utils.Sequence

class GeradorAumentado(Base):
    def __init__(self, x, y, formatador, batch_size=128, seed=SEED, **kwargs):
        super().__init__(**kwargs)
        self.x, self.y = x, y
        self.formatador = formatador      # para_mlp, para_cnn ou para_lenet
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(x))
        self.rng.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.x) / self.batch_size))

    def __getitem__(self, idx):
        ids = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        lote = np.stack([aumentar_imagem(self.x[i], self.rng) for i in ids])
        return self.formatador(lote), self.y[ids]

    def on_epoch_end(self):
        self.rng.shuffle(self.indices)    # embaralha de novo a cada época

# Exemplo de uso (ainda sem modelo):
gen_treino = GeradorAumentado(x_train, y_train, formatador=para_cnn, batch_size=128)
xb, yb = gen_treino[0]
print("Lote aumentado:", xb.shape, yb.shape, "| faixa:", xb.min(), "a", xb.max())
