"""
tratamento_isolado.py - Base do Quadro, fotos com UM digito por foto (PP02)

Entrada : fotos_numeros/{treino,validacao,teste}/{0..9}/E9_preto_ref.jpg   (rotulo = nome da pasta)
Saida   : base_quadro_processada/   (a MESMA do tratamento_quadro.py)
              recortes/<conjunto>/<rotulo>/iso_<foto>.png   (28x28, estilo MNIST)
              debug/<conjunto>/iso/<rotulo>/<foto>.jpg      (original com caixas | binarizada)
              base_quadro.csv                               (coluna formato = isolado)

Uso:
    python tratamento_isolado.py --raiz fotos_numeros                      # treino + validacao
    python tratamento_isolado.py --raiz fotos_numeros --conjuntos teste    # so no final

Reaproveita do tratamento_quadro.py: escala da foto, canal vermelho, binarizacao, morfologia,
componentes conexos e normalizacao MNIST. Assim as duas bases passam pelo MESMO pipeline.

O que muda em relacao a versao anterior: em vez de ficar com UM componente, o script escolhe um
nucleo (maior area, favorecendo o centro) e ABSORVE os fragmentos vizinhos do mesmo digito.
Pedacos pequenos longe do nucleo, riscos e componentes que tocam a borda ficam de fora.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from base_comum import PREFIXO_ISOLADO, atualizar_csv, checar_escritores, limpar_saida
from tratamento_quadro import (EXTENSOES, FRAG_AREA_MIN_REL, METODO, _fundir, binarizar, canal_cinza,
                               extrair_componentes, ler_imagem, morfologia, normalizar_mnist,
                               preparar, registro, salvar_imagem)

# =====================================================================
# PARAMETROS (ajuste olhando as imagens de debug de treino e validacao)
# =====================================================================
ROI_ISOLADA = (0.03, 0.03, 0.97, 0.97)  # so tira a moldura da foto; rodape/quina sao tratados pelos filtros
GAP_REL = 0.20                          # fragmento e absorvido se a folga ate o grupo for <= 20% do maior lado do grupo
FRAG_REL_MIN = 0.02                     # ...e se tiver pelo menos 2% da area do nucleo (ignora sujeira)
PESO_CENTRO = 0.5                       # 0 = so a area decide o nucleo; 1 = centro pesa muito
OUTRO_GRANDE_REL = 0.5                  # aviso se sobrar outro objeto com >= 50% da area do digito


def interpretar_nome_isolado(foto):
    """E9_preto_ref.jpg -> ('E9','preto','ref'). Contador no fim (E9_preto_ref_2) e ignorado."""
    partes = foto.stem.lower().split("_")
    while len(partes) > 3 and partes[-1].isdigit():
        partes.pop()
    escritor = partes[0].upper()
    caneta = partes[1] if len(partes) > 1 else "desconhecida"
    condicao = "_".join(partes[2:]) if len(partes) > 2 else "ref"
    return escritor, caneta, condicao


# =====================================================================
# Segmentacao de UM digito
# =====================================================================
def _toca_borda(c, H, W, m=2):
    return c["x"] <= m or c["y"] <= m or c["x"] + c["w"] >= W - m or c["y"] + c["h"] >= H - m


def _folga(a, b):
    """Distancia (em pixels) entre as caixas de a e b; 0 se elas se tocam ou se sobrepoem."""
    dx = max(0, max(a["x"], b["x"]) - min(a["x"] + a["w"], b["x"] + b["w"]))
    dy = max(0, max(a["y"], b["y"]) - min(a["y"] + a["h"], b["y"] + b["h"]))
    return max(dx, dy)


def segmentar_isolado(img_bgr, metodo=METODO):
    img, roi = preparar(img_bgr, ROI_ISOLADA)
    x0, y0, x1, y1 = roi
    cinza = canal_cinza(img)[y0:y1, x0:x1]
    binaria = morfologia(binarizar(cinza, metodo))
    comps, rot = extrair_componentes(binaria)
    H, W = binaria.shape
    comps = [c for c in comps if c["area"] >= FRAG_AREA_MIN_REL * H * W]     # descarta poeira
    return {"img": img, "roi": roi, "binaria": binaria, "rot": rot, "comps": comps}


def escolher_digito(comps, H, W):
    """Devolve (grupo, restantes, obs). grupo = nucleo + fragmentos absorvidos (ou None)."""
    if not comps:
        return None, [], ""
    livres = [c for c in comps if not _toca_borda(c, H, W)]    # rodape, quina e riscos de borda
    candidatos = livres or comps
    diag = np.hypot(W / 2, H / 2)

    def pontos(c):
        d = np.hypot(c["x"] + c["w"] / 2 - W / 2, c["y"] + c["h"] / 2 - H / 2) / diag
        return c["area"] * (1 - PESO_CENTRO * d)

    nucleo = max(candidatos, key=pontos)
    grupo = nucleo
    restantes = [c for c in comps if c is not nucleo]
    n_frag, mudou = 0, True
    while mudou:                                   # o grupo cresce, entao a folga permitida tambem
        mudou = False
        lado = max(grupo["w"], grupo["h"])
        for c in restantes:
            if c["area"] < FRAG_REL_MIN * nucleo["area"] or _toca_borda(c, H, W):
                continue
            if _folga(grupo, c) <= GAP_REL * lado:
                grupo = _fundir(grupo, c)
                restantes.remove(c)
                n_frag += 1
                mudou = True
                break
    obs = []
    if n_frag:
        obs.append(f"{n_frag} fragmento(s) fundido(s)")
    if _toca_borda(grupo, H, W):
        obs.append("digito toca a borda da ROI")
    if any(c["area"] >= OUTRO_GRANDE_REL * grupo["area"] for c in restantes):
        obs.append("outro objeto grande na foto")
    return grupo, restantes, "; ".join(obs)


def recortar_grupo(info, g):
    x, y, w, h = g["x"], g["y"], g["w"], g["h"]
    mascara = np.isin(info["rot"][y:y + h, x:x + w], g["ids"]).astype(np.uint8) * 255
    return normalizar_mnist(mascara)


# =====================================================================
# Depuracao visual: esquerda = foto com caixas, direita = binarizada
# =====================================================================
def desenhar_debug(info, grupo, restantes):
    x0, y0, x1, y1 = info["roi"]
    dbg = info["img"].copy()
    cv2.rectangle(dbg, (x0, y0), (x1 - 1, y1 - 1), (255, 120, 0), 2)                       # ROI
    for c in restantes:                                                                    # descartados
        cv2.rectangle(dbg, (x0 + c["x"], y0 + c["y"]), (x0 + c["x"] + c["w"], y0 + c["y"] + c["h"]),
                      (150, 150, 150), 1)
    if grupo:
        cv2.rectangle(dbg, (x0 + grupo["x"], y0 + grupo["y"]),
                      (x0 + grupo["x"] + grupo["w"], y0 + grupo["y"] + grupo["h"]), (0, 200, 0), 3)
    tela = np.zeros(info["img"].shape[:2], np.uint8)
    tela[y0:y1, x0:x1] = info["binaria"]
    juntas = np.hstack([dbg, cv2.cvtColor(tela, cv2.COLOR_GRAY2BGR)])
    if juntas.shape[1] > 1600:
        e = 1600 / juntas.shape[1]
        juntas = cv2.resize(juntas, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
    return juntas


# =====================================================================
# Processamento
# =====================================================================
def tratar_foto(foto, conjunto, rotulo, saida, metodo):
    escritor, caneta, condicao = interpretar_nome_isolado(foto)
    base = {"escritor": escritor, "caneta": caneta, "condicao": condicao,
            "conjunto": conjunto, "foto_original": foto.name}
    img = ler_imagem(foto)
    if img is None:
        print(f"[REVISAR] {conjunto}/{rotulo}/{foto.name}: arquivo ilegivel")
        return registro(base, status="revisar: arquivo ilegivel")

    info = segmentar_isolado(img, metodo)
    H, W = info["binaria"].shape
    grupo, restantes, obs = escolher_digito(info["comps"], H, W)
    salvar_imagem(saida / "debug" / conjunto / "iso" / str(rotulo) / f"{foto.stem}.jpg",
                  desenhar_debug(info, grupo, restantes))
    if grupo is None:
        print(f"[REVISAR] {conjunto}/{rotulo}/{foto.name}: nenhum componente")
        return registro(base, status="revisar: nenhum componente")

    nome = f"{PREFIXO_ISOLADO}{foto.stem}.png"
    salvar_imagem(saida / "recortes" / conjunto / str(rotulo) / nome, recortar_grupo(info, grupo))
    if obs:
        print(f"[CONFERIR] {conjunto}/{rotulo}/{foto.name}: {obs}")
    return registro(base, f"{conjunto}/{rotulo}/{nome}", str(rotulo), obs=obs)


def processar_conjunto(conjunto, raiz, saida, metodo):
    pasta = raiz / conjunto
    if not pasta.exists():
        print(f"Pasta nao encontrada: {pasta}")
        return []
    limpar_saida(saida, conjunto, "isolado")           # nunca mexe nos recortes sequenciais
    registros = []
    for pasta_classe in sorted(pasta.iterdir()):
        if not (pasta_classe.is_dir() and pasta_classe.name.isdigit() and 0 <= int(pasta_classe.name) <= 9):
            continue
        for foto in sorted(pasta_classe.glob("*")):
            if foto.suffix.lower() in EXTENSOES:
                registros.append(tratar_foto(foto, conjunto, int(pasta_classe.name), saida, metodo))
    return registros


def main():
    ap = argparse.ArgumentParser(description="Tratamento da Base do Quadro - fotos isoladas")
    ap.add_argument("--raiz", default="fotos_numeros/fotos_numeros")
    ap.add_argument("--saida", default="base_quadro_processada")
    ap.add_argument("--conjuntos", nargs="+", default=["treino", "validacao"],
                    choices=["treino", "validacao", "teste"])
    ap.add_argument("--metodo", default=METODO, choices=["adaptativa", "otsu"])
    args = ap.parse_args()

    raiz, saida = Path(args.raiz), Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    registros = []
    for conjunto in args.conjuntos:
        print(f"\n=== {conjunto} (isoladas) ===")
        registros += processar_conjunto(conjunto, raiz, saida, args.metodo)
    if not registros:
        print("Nenhum registro. Confira o --raiz.")
        return

    novo = atualizar_csv(saida / "base_quadro.csv", pd.DataFrame(registros).astype(str),
                         args.conjuntos, "isolado")
    iso = novo[novo.formato == "isolado"]
    ok = iso[iso.status == "ok"]
    print("\nRecortes isolados por rotulo e conjunto:")
    print(pd.crosstab(ok.conjunto, ok.rotulo))
    print(f"\nFotos a revisar: {(iso.status != 'ok').sum()} | com aviso a conferir: {(ok.obs != '').sum()}")
    checar_escritores(novo)
    print("CSV salvo em", saida / "base_quadro.csv")


if __name__ == "__main__":
    main()
