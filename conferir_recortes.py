"""Gera conferencia.png: uma linha por classe (0-9) com ate 30 recortes de cada.
Cada linha deve conter SOMENTE aquele digito. Se aparecer outro digito, sujeira ou recorte
partido, abra o debug da foto de origem (coluna foto_original do CSV)."""
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

saida = Path(sys.argv[1] if len(sys.argv) > 1 else "base_quadro_processada")
conjunto = sys.argv[2] if len(sys.argv) > 2 else None          # ex.: treino
df = pd.read_csv(saida / "base_quadro.csv", dtype=str, keep_default_na=False)
df = df[(df.status == "ok") & (df.rotulo != "simbolo")]
if conjunto:
    df = df[df.conjunto == conjunto]
linhas = []
for r in map(str, range(10)):
    arqs = df[df.rotulo == r].arquivo.tolist()[:30]
    imgs = [cv2.imdecode(np.fromfile(str(saida / "recortes" / a), np.uint8), 0) for a in arqs]
    imgs += [np.zeros((28, 28), np.uint8)] * (30 - len(imgs))
    linhas.append(np.hstack(imgs))
mosaico = cv2.resize(np.vstack(linhas), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
cv2.imencode(".png", mosaico)[1].tofile("conferencia.png")
print("salvo: conferencia.png")
