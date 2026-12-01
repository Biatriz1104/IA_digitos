
import time

import cv2
import numpy as np

from tratamento_quadro import (ESCALA_MAX, FRAG_AREA_MIN_REL, LARGURA_MAX, METODO, ROI_PADRAO,
                               agrupar_linhas, binarizar, canal_cinza, extrair_componentes,
                               filtrar, normalizar_mnist)

MAX_CANDIDATOS = 80       
MAX_COMPONENTES = 45      
ALTURA_MAX_ROI = 0.40     
MIN_CONTRASTE = 40      
RAZAO_ENCOSTADOS = 1.25  
VALE_MAX = 0.35          
PARTE_MIN = 0.15          


def _fundir_c(a, b):
    x0, y0 = min(a["x"], b["x"]), min(a["y"], b["y"])
    x1 = max(a["x"] + a["w"], b["x"] + b["w"])
    y1 = max(a["y"] + a["h"], b["y"] + b["h"])
    return {"ids": a["ids"] + b["ids"], "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
            "area": a["area"] + b["area"]}


def _deve_unir(a, b, H):
    ax1, ay1, bx1, by1 = a["x"] + a["w"], a["y"] + a["h"], b["x"] + b["w"], b["y"] + b["h"]
    ox = min(ax1, bx1) - max(a["x"], b["x"])       
    oy = min(ay1, by1) - max(a["y"], b["y"])            
    hmax, hmin = max(a["h"], b["h"]), min(a["h"], b["h"])
    wmin = min(a["w"], b["w"])
    ux = max(ax1, bx1) - min(a["x"], b["x"])
    uy = max(ay1, by1) - min(a["y"], b["y"])
    if uy > ALTURA_MAX_ROI * H or ux > 1.3 * uy:       
        return False
    if ox > 0 and oy > 0 and ox * oy >= 0.8 * min(a["w"] * a["h"], b["w"] * b["h"]):
        return True                                     
    if min(a["area"], b["area"]) < 0.02 * max(a["area"], b["area"]):
        return False                                    
    if ox >= 0.3 * wmin and oy <= 0.5 * hmin and -oy <= 0.2 * hmax and uy <= 1.9 * hmax:
        return True                                      # (2) empilhados
    if ox >= 0.5 * wmin and oy <= 0.5 * hmin and -oy <= 0.08 * hmax and uy <= 2.3 * hmax:
        return True                                     
    if -ox <= 0.05 * hmax and oy >= 0.5 * hmin:
        return True                                   
    return False


def _juntar(comps, H):
    comps = list(comps)
    mudou = True
    while mudou:
        mudou = False
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                if _deve_unir(comps[i], comps[j], H):
                    comps[i] = _fundir_c(comps[i], comps[j])
                    del comps[j]
                    mudou = True
                    break
            if mudou:
                break
    return comps


def _contraste(cinza, mascara, x, y):
    h, w = mascara.shape
    p = max(3, int(0.15 * h))
    y0, x0 = max(0, y - p), max(0, x - p)
    y1, x1 = min(cinza.shape[0], y + h + p), min(cinza.shape[1], x + w + p)
    trecho = cinza[y0:y1, x0:x1]
    m = np.zeros(trecho.shape, np.uint8)
    m[y - y0:y - y0 + h, x - x0:x - x0 + w] = mascara
    tracado = m > 0
    fundo = cv2.dilate(m, np.ones((5, 5), np.uint8)) == 0
    if not tracado.any() or not fundo.any():
        return 0.0
    return float(np.median(trecho[fundo]) - np.mean(trecho[tracado]))


def _separar(mascara):
    h, w = mascara.shape
    proj = (mascara > 0).sum(axis=0).astype(float)
    ini, fim = int(0.3 * w), int(0.7 * w)
    if fim <= ini:
        return None
    corte = ini + int(np.argmin(proj[ini:fim]))
    if proj[corte] > VALE_MAX * proj.max():
        return None                                  
    partes, areas = [], []
    for a, b in ((0, corte), (corte, w)):
        sub = mascara[:, a:b]
        ys, xs = np.nonzero(sub)
        if len(xs) == 0:
            return None
        sub = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        partes.append((a + int(xs.min()), int(ys.min()), sub))
        areas.append(int((sub > 0).sum()))
    if min(areas) < PARTE_MIN * sum(areas):
        return None
    return partes


class Percepcao:
    def __init__(self, roi=ROI_PADRAO, metodo=METODO, largura_proc=LARGURA_MAX, min_contraste=MIN_CONTRASTE,
                 fechamento=0, dilatar=0):
        self.roi = roi                     
        self.metodo = metodo               
        self.largura_proc = largura_proc    
        self.min_contraste = min_contraste
        self.fechamento = fechamento        
        self.dilatar = dilatar              

    def _morfologia(self, b):
        k = self.fechamento or max(5, int(round(b.shape[1] * 0.0055)) | 1)
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        kv = max(9, int(round(b.shape[1] * 0.012)) | 1)       # alto e fino: costura falhas no meio do traco
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, kv)))
        if self.dilatar:
            b = cv2.dilate(b, np.ones((3, 3), np.uint8), iterations=self.dilatar)
        return b

    def processar(self, frame):
        t = {}
        t0 = time.perf_counter()
        H0, W0 = frame.shape[:2]
        rx0, ry0 = int(self.roi[0] * W0), int(self.roi[1] * H0)
        rx1, ry1 = int(self.roi[2] * W0), int(self.roi[3] * H0)
        rec = frame[ry0:ry1, rx0:rx1]
        esc = min(self.largura_proc / max(1, rec.shape[1]), ESCALA_MAX)
        if abs(esc - 1.0) > 1e-3:
            rec = cv2.resize(rec, None, fx=esc, fy=esc,
                             interpolation=cv2.INTER_AREA if esc < 1.0 else cv2.INTER_CUBIC)
        cinza = canal_cinza(rec)                              
        binaria = self._morfologia(binarizar(cinza, self.metodo)) 
        t["preproc"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        H, W = binaria.shape
        comps, rot = extrair_componentes(binaria)
        comps = [c for c in comps if c["area"] >= FRAG_AREA_MIN_REL * H * W]
        comps.sort(key=lambda c: c["area"], reverse=True)
        comps = _juntar(comps[:MAX_CANDIDATOS], H)
        comps = filtrar(comps, H, W, digitos=True)
        comps = [c for c in comps if c["h"] <= ALTURA_MAX_ROI * H]

        rejeitados, partes = 0, []
        if len(comps) <= MAX_COMPONENTES:                       
            for c in comps:
                x, y, w, h = c["x"], c["y"], c["w"], c["h"]
                mascara = np.isin(rot[y:y + h, x:x + w], c["ids"]).astype(np.uint8) * 255
                if _contraste(cinza, mascara, x, y) < self.min_contraste:
                    rejeitados += 1                             
                    continue
                if w / h > RAZAO_ENCOSTADOS:
                    sep = _separar(mascara)
                    if sep is None:
                        rejeitados += 1                          
                        continue
                    partes += [(x + dx, y + dy, m) for dx, dy, m in sep]
                else:
                    partes.append((x, y, mascara))

        dets = []
        for x, y, m in partes:                             
            h_, w_ = m.shape
            dets.append({"x": int(rx0 + x / esc), "y": int(ry0 + y / esc),
                         "w": max(1, int(round(w_ / esc))), "h": max(1, int(round(h_ / esc))), "_mask": m})
        linhas = agrupar_linhas(dets)
        for li, linha in enumerate(linhas):
            for pos, d in enumerate(linha):
                d["linha"], d["pos"] = li, pos
        t["segmentacao"] = (time.perf_counter() - t0) * 1000

        # -------- recorte + normalizacao 28x28 --------
        t0 = time.perf_counter()
        for d in dets:
            d["img28"] = normalizar_mnist(d.pop("_mask"))
        t["normalizacao"] = (time.perf_counter() - t0) * 1000

        ordenadas = [d for linha in linhas for d in linha]
        return {"deteccoes": ordenadas, "linhas": linhas, "binaria": binaria,
                "roi_px": (rx0, ry0, rx1, ry1), "esc": esc, "tempos": t, "rejeitados_seg": rejeitados}
