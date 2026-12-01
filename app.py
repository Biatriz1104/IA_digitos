"""
app.py - Etapa 10: aplicacao integrada (camera ou video gravado, o MESMO codigo para os dois).

Fluxo: captura -> percepcao (percepcao.py) -> CNN em lote unico -> rastreamento/fusao/Chow (decisao.py)
       -> tela (caixas, rotulo, confianca, leitura por linha, FPS).

Uso:
    python app.py                                   # webcam 0
    python app.py --fonte 1                         # outra camera
    python app.py --fonte videos/teste1.mp4         # video gravado (experimentos reproduziveis)
    python app.py --fonte videos/teste1.mp4 --saida resultados/teste1_anotado.mp4 --log resultados/teste1_log.csv

Teclas:  q/ESC sai | d modo debug (binarizada + recortes 28x28) | m troca o metodo de fusao
         + / - muda o limiar de rejeicao | r escolhe a ROI de novo (so ao vivo)

Ao sair imprime a tabela de latencia por etapa e o FPS (E3) e salva resultados/E3_latencia.csv.
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

from decisao import LIMIAR_TEORICO, METODOS, Rastreador
from percepcao import Percepcao
from tratamento_quadro import ROI_PADRAO, agrupar_linhas

ROI_JSON = Path("roi.json")
VERDE, LARANJA, AZUL, BRANCO = (0, 200, 0), (0, 140, 255), (255, 120, 0), (255, 255, 255)
FONTE = cv2.FONT_HERSHEY_SIMPLEX


# ============================================================
# Reconhecimento: CNN com inferencia compilada (tf.function), lote unico por quadro
# ============================================================
class Reconhecedor:
    def __init__(self, caminho):
        self.modelo = keras.models.load_model(caminho)

        @tf.function(input_signature=[tf.TensorSpec([None, 28, 28, 1], tf.float32)])
        def inferir(x):
            return self.modelo(x, training=False)

        self._inferir = inferir
        for n in (1, 30):                                    # aquecimento (compila o grafo)
            self._inferir(tf.zeros([n, 28, 28, 1])).numpy()

    def probabilidades(self, imgs28):
        """imgs28: lista de arrays uint8 28x28 (traco branco, estilo MNIST) -> (n, 10) com a softmax."""
        x = np.stack(imgs28).astype("float32")[..., None] / 255.0
        return self._inferir(tf.constant(x)).numpy()


# ============================================================
# Captura e ROI
# ============================================================
def abrir_captura(fonte, largura):
    if isinstance(fonte, int):
        cap = cv2.VideoCapture(fonte, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(fonte)
        if not cap.isOpened():
            cap = cv2.VideoCapture(fonte)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, largura)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(largura * 9 / 16))
    else:
        cap = cv2.VideoCapture(fonte)
    if not cap.isOpened():
        raise SystemExit(f"Nao foi possivel abrir a fonte: {fonte}")
    return cap


def escolher_roi(frame):
    h, w = frame.shape[:2]
    nome = "Selecione a regiao do quadro (ENTER confirma, C cancela)"
    x, y, ww, hh = cv2.selectROI(nome, frame, showCrosshair=False)
    cv2.destroyWindow(nome)
    if ww == 0 or hh == 0:
        return None
    return (x / w, y / h, (x + ww) / w, (y + hh) / h)


def definir_roi(args, frame):
    if args.roi:
        return tuple(float(v) for v in args.roi.split(","))
    if ROI_JSON.exists() and not args.nova_roi:
        return tuple(json.loads(ROI_JSON.read_text()))
    if args.sem_janela:
        return ROI_PADRAO
    roi = escolher_roi(frame) or ROI_PADRAO
    ROI_JSON.write_text(json.dumps(roi))
    return roi


# ============================================================
# Exibicao
# ============================================================
def texto_linhas(leituras):
    """leituras: [(trilha, classe|None, conf)] -> ['L1: 0 1 ? 3', ...] agrupando pelas caixas dos rastros."""
    itens = [{"x": t.caixa[0], "y": t.caixa[1], "w": t.caixa[2], "h": t.caixa[3],
              "txt": "?" if c is None else str(c)} for t, c, _ in leituras]
    return [f"L{i + 1}: " + " ".join(d["txt"] for d in linha) for i, linha in enumerate(agrupar_linhas(itens))]


def desenhar(frame, roi_px, leituras, linhas_txt, fps, metodo, limiar, mostrar_conf=False, extra=""):
    saida = frame.copy()
    cv2.rectangle(saida, roi_px[:2], roi_px[2:], AZUL, 1)
    for t, c, conf in leituras:
        x, y, w, h = t.caixa
        cor = VERDE if c is not None else LARANJA
        cv2.rectangle(saida, (x, y), (x + w, y + h), cor, 2)
        rotulo = "?" if c is None else (f"{c} {conf:.0%}" if mostrar_conf else str(c))
        cv2.putText(saida, rotulo, (x, max(26, y - 8)), FONTE, 1.0, cor, 3)
    painel = [f"FPS {fps:.1f} | fusao: {metodo} | limiar: {limiar:.2f}{extra}"] + (linhas_txt or ["(nada lido)"])
    cv2.rectangle(saida, (0, 0), (430, 8 + 28 * len(painel)), (0, 0, 0), -1)
    for i, linha in enumerate(painel):
        cv2.putText(saida, linha, (8, 24 + 28 * i), FONTE, 0.7, BRANCO if i else (0, 255, 255), 2)
    return saida


def janela_debug(res, dets, probs):
    """Binarizada da ROI + recortes 28x28 entregues a CNN, com o argmax e a confianca de cada um."""
    b = cv2.cvtColor(res["binaria"], cv2.COLOR_GRAY2BGR)
    if b.shape[1] > 900:
        b = cv2.resize(b, None, fx=900 / b.shape[1], fy=900 / b.shape[1], interpolation=cv2.INTER_AREA)
    cel, por_linha = 56, 15
    linhas = max(1, int(np.ceil(len(dets) / por_linha)))
    mosaico = np.zeros((linhas * (cel + 16), por_linha * cel, 3), np.uint8)
    for i, d in enumerate(dets[:por_linha * 3]):
        r, c = divmod(i, por_linha)
        mosaico[r * (cel + 16):r * (cel + 16) + cel, c * cel:(c + 1) * cel] = cv2.cvtColor(
            cv2.resize(d["img28"], (cel, cel), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        cv2.putText(mosaico, f"{probs[i].argmax()}:{probs[i].max():.2f}", (c * cel + 1, r * (cel + 16) + cel + 12),
                    FONTE, 0.34, (0, 255, 255), 1)
    larg = max(b.shape[1], mosaico.shape[1])
    pad = lambda im: cv2.copyMakeBorder(im, 0, 0, 0, larg - im.shape[1], cv2.BORDER_CONSTANT)
    return np.vstack([pad(b), pad(mosaico)])


# ============================================================
# E3: latencia por etapa
# ============================================================
ETAPAS = ["captura", "preproc", "segmentacao", "normalizacao", "reconhecimento", "decisao", "exibicao", "total"]


def relatorio_e3(tempos, n_quadros, tempo_parede, descartar=5):
    linhas = []
    for e in ETAPAS:
        v = np.array(tempos[e][descartar:]) if len(tempos[e]) > descartar else np.array(tempos[e])
        if len(v):
            linhas.append({"etapa": e, "media_ms": v.mean(), "mediana_ms": np.median(v), "p95_ms": np.percentile(v, 95)})
    print("\n===== E3: latencia por etapa (ms) =====")
    print(f"{'etapa':<16}{'media':>9}{'mediana':>10}{'p95':>9}")
    for l in linhas:
        print(f"{l['etapa']:<16}{l['media_ms']:>9.2f}{l['mediana_ms']:>10.2f}{l['p95_ms']:>9.2f}")
    if n_quadros and tempo_parede > 0:
        print(f"\nquadros: {n_quadros} | FPS medio (parede): {n_quadros / tempo_parede:.1f}"
              f" | FPS pela media do 'total': {1000 / next(l['media_ms'] for l in linhas if l['etapa'] == 'total'):.1f}")
    Path("resultados").mkdir(exist_ok=True)
    with open("resultados/E3_latencia.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["etapa", "media_ms", "mediana_ms", "p95_ms"])
        w.writeheader()
        w.writerows(linhas)
    print("Salvo em resultados/E3_latencia.csv (o 'total' inclui espera da camera, se ao vivo)")


# ============================================================
def main():
    ap = argparse.ArgumentParser(description="Reconhecimento de digitos no quadro em tempo real (PP02)")
    ap.add_argument("--fonte", default="0", help="indice da camera ou caminho de um video")
    ap.add_argument("--modelo", default="pesos/CustomCNN_quadro.keras")
    ap.add_argument("--fusao", default="bayes", choices=METODOS)
    ap.add_argument("--limiar", type=float, default=LIMIAR_TEORICO, help="limiar de Chow (padrao: teorico 0.5)")
    ap.add_argument("--k", type=int, default=8, help="quadros fundidos por rastro")
    ap.add_argument("--confirmar", type=int, default=4, help="quadros seguidos com a caixa estavel para exibir um rastro")
    ap.add_argument("--binarizacao", default="adaptativa", choices=["adaptativa", "otsu"])
    ap.add_argument("--largura-proc", type=int, default=1280, help="largura da ROI processada (menor = mais FPS)")
    ap.add_argument("--min-contraste", type=float, default=40)
    ap.add_argument("--fechamento", type=int, default=0, help="kernel do fechamento (0 = automatico)")
    ap.add_argument("--dilatar", type=int, default=0, help="dilatacoes extras (use 1 se o traco estiver muito fino)")
    ap.add_argument("--roi", help="x0,y0,x1,y1 em fracoes do frame (ex.: 0.1,0.2,0.8,0.7)")
    ap.add_argument("--nova-roi", action="store_true", help="ignora roi.json e pede a ROI de novo")
    ap.add_argument("--largura", type=int, default=1280, help="largura pedida a camera")
    ap.add_argument("--saida", help="grava o video anotado neste arquivo (.mp4)")
    ap.add_argument("--log", help="CSV com a decisao de TODOS os metodos de fusao por rastro e quadro")
    ap.add_argument("--mostrar-confianca", action="store_true", help="mostra a confianca ao lado do digito")
    ap.add_argument("--sem-janela", action="store_true", help="sem janela (so mede e grava)")
    ap.add_argument("--max-quadros", type=int, default=0)
    args = ap.parse_args()

    fonte = int(args.fonte) if args.fonte.isdigit() else args.fonte
    ao_vivo = isinstance(fonte, int)
    cap = abrir_captura(fonte, args.largura)
    ok, frame0 = cap.read()
    if not ok:
        raise SystemExit("Nao consegui ler o primeiro quadro.")
    roi = definir_roi(args, frame0)
    if not ao_vivo:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    perc = Percepcao(roi, metodo=args.binarizacao, largura_proc=args.largura_proc, min_contraste=args.min_contraste,
                     fechamento=args.fechamento, dilatar=args.dilatar)
    rec = Reconhecedor(args.modelo)
    rast = Rastreador(k=args.k, confirmar=args.confirmar)
    metodo, limiar, debug = args.fusao, args.limiar, False

    escritor_video = None
    arq_log = csv_log = None
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        arq_log = open(args.log, "w", newline="")
        csv_log = csv.writer(arq_log)
        csv_log.writerow(["quadro", "trilha", "x", "y", "w", "h", "n_obs"] +
                         [f"{m}_{s}" for m in METODOS for s in ("classe", "conf")])

    tempos, fps, n, t_inicio = defaultdict(list), 0.0, 0, time.perf_counter()
    while True:
        t_quadro = time.perf_counter()
        t0 = time.perf_counter()
        ok, frame = cap.read()
        tempos["captura"].append((time.perf_counter() - t0) * 1000)
        if not ok:
            break

        res = perc.processar(frame)                                       # etapa 8
        for k_, v in res["tempos"].items():
            tempos[k_].append(v)
        dets = res["deteccoes"]

        t0 = time.perf_counter()                                          # reconhecimento (lote unico)
        probs = rec.probabilidades([d["img28"] for d in dets]) if dets else np.zeros((0, 10))
        tempos["reconhecimento"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()                                          # decisao (etapa 9)
        rast.atualizar([(d["x"], d["y"], d["w"], d["h"]) for d in dets], probs)
        leituras = [(t, *t.decisao(metodo, limiar)) for t in rast.visiveis()]
        linhas_txt = texto_linhas(leituras)
        if csv_log:
            for t in rast.visiveis():
                linha = [n, t.id, *t.caixa, t.n_obs]
                for m in METODOS:
                    c, conf = t.decisao(m, limiar)
                    linha += [-1 if c is None else c, round(conf, 4)]
                csv_log.writerow(linha)
        tempos["decisao"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()                                          # exibicao
        extra = f" | rastros {len(rast.trilhas)} estaveis {len(leituras)}" if debug else ""
        saida = desenhar(frame, res["roi_px"], leituras, linhas_txt, fps, metodo, limiar,
                         args.mostrar_confianca, extra)
        if args.saida:
            if escritor_video is None:
                Path(args.saida).parent.mkdir(parents=True, exist_ok=True)
                fps_src = cap.get(cv2.CAP_PROP_FPS)
                escritor_video = cv2.VideoWriter(args.saida, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps_src if fps_src and fps_src > 1 else 20.0,
                                                 (saida.shape[1], saida.shape[0]))
            escritor_video.write(saida)
        tecla = -1
        if not args.sem_janela:
            cv2.imshow("PP02 - digitos no quadro", saida)
            if debug:
                cv2.imshow("debug: binarizada e recortes 28x28", janela_debug(res, dets, probs))
            tecla = cv2.waitKey(1) & 0xFF
        tempos["exibicao"].append((time.perf_counter() - t0) * 1000)

        total = time.perf_counter() - t_quadro
        tempos["total"].append(total * 1000)
        fps = 1.0 / total if fps == 0 else 0.9 * fps + 0.1 / total
        n += 1

        if tecla in (ord("q"), 27):
            break
        elif tecla == ord("d"):
            debug = not debug
            if not debug:
                cv2.destroyWindow("debug: binarizada e recortes 28x28")
        elif tecla == ord("m"):
            metodo = METODOS[(METODOS.index(metodo) + 1) % len(METODOS)]
        elif tecla in (ord("+"), ord("=")):
            limiar = min(0.99, limiar + 0.05)
        elif tecla in (ord("-"), ord("_")):
            limiar = max(0.05, limiar - 0.05)
        elif tecla == ord("r") and ao_vivo:
            nova = escolher_roi(frame)
            if nova:
                perc.roi = nova
                ROI_JSON.write_text(json.dumps(nova))
                rast.resetar()
        if args.max_quadros and n >= args.max_quadros:
            break

    tempo_parede = time.perf_counter() - t_inicio
    cap.release()
    if escritor_video:
        escritor_video.release()
    if arq_log:
        arq_log.close()
    cv2.destroyAllWindows()
    relatorio_e3(tempos, n, tempo_parede)


if __name__ == "__main__":
    main()
