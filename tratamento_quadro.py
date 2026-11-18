"""
tratamento_quadro.py - Tratamento da Base do Quadro (PP02)

Entrada : numeros/{treino,validacao,teste}/Ex/Ex_<caneta>_<condicao>.jpg      (digitos)
                                           /Ex_<caneta>_simbolo_<n>.jpg       (simbolos)
Saida   : base_quadro_processada/
              recortes/<conjunto>/<rotulo>/<nome>.png   (28x28, estilo MNIST)
              debug/<conjunto>/<foto>.jpg               (caixas e contagens para conferir)
              base_quadro.csv

Uso:
    python tratamento_quadro.py --raiz numeros                      # treino + validacao
    python tratamento_quadro.py --raiz numeros --conjuntos teste    # so no final
    python tratamento_quadro.py --raiz numeros --figura numeros/treino/E1/E1_preto_ref.jpg
    python tratamento_quadro.py --raiz numeros --comparar numeros/treino/E1/E1_preto_ref.jpg

IMPORTANTE: ajuste os parametros olhando TREINO e VALIDACAO. O teste (E5, E6)
so deve ser processado depois que os parametros estiverem congelados.
"""
import argparse
import shutil
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# =====================================================================
# PARAMETROS (ajuste olhando as imagens de debug de treino e validacao)
# =====================================================================
EXTENSOES = {".jpg", ".jpeg", ".png"}
LARGURA_MAX = 1280                  # fotos maiores sao reduzidas (velocidade)
DIGITOS_POR_LINHA = 10
LINHAS_POR_ESCRITOR = {"E5": 2, "E6": 2}
LINHAS_PADRAO = 3

# Regiao de interesse (fracoes da imagem): x0, y0, x1, y1.
# O corte em y1 evita a reguinha de metal e a sujeira do rodape do quadro.
ROI_PADRAO = (0.08, 0.20, 0.82, 0.62)          # ref, iluminacao, angulo30: so a area da escrita
ROI_POR_CONDICAO = {
    "distancia": (0.25, 0.25, 0.75, 0.60),      # a 3 m a escrita fica pequena, no meio da cena
}
ROI_SIMBOLO = (0.0, 0.0, 1.0, 0.72)             # simbolos: so exclui a regua e a sujeira do rodape
ESCALA_MAX = 1.5                                # limite de ampliacao da foto

METODO = "adaptativa"               # "adaptativa" ou "otsu"
BLOCO_REL = 1 / 20                  # tamanho do bloco da adaptativa (fracao da largura)
C_ADAPT = 12                        # constante subtraida na adaptativa
K_ABERTURA = 1                      # kernel da abertura (1 = desligada; com 2 o traco fino some)
K_FECHAMENTO = 5                    # kernel do fechamento (fecha falhas do traco)

FRAG_AREA_MIN_REL = 0.00002         # abaixo disso e ruido (nem tenta juntar)
AREA_MIN_REL = 0.00008              # area minima do componente final
ALTURA_MIN_REL = 0.008              # altura minima (fracao da LARGURA da ROI, ~10 px com ROI de 1280)
RAZAO_MAX = 2.0                     # largura/altura maximas (so digitos)
ALTURA_REL_MIN = 0.5                # altura minima relativa a mediana dos digitos da foto
FRAG_GAP_MAX = 0.25                 # fragmento: folga vertical maxima (fracao da altura do digito)
FRAG_OVERLAP_MIN = 0.3              # fragmento: sobreposicao horizontal minima (fracao da largura)
EXTRA_MAX = 3                       # reparo por contagem: ate quantos componentes a mais tolerar
ESPACAMENTO_MAX = 2.2               # aviso se um intervalo entre digitos for > 2.2x o intervalo mediano
ALTURA_REL_MAX = 2.5                # altura maxima relativa a mediana (corta borda do quadro)

ALIAS_CONDICAO = {
    "ilunimacao": "iluminacao",     # erro de digitacao nos nomes
    "iluminação": "iluminacao",
    "distância": "distancia",
}
FONTE = cv2.FONT_HERSHEY_SIMPLEX


# =====================================================================
# Entrada e saida de imagens (seguro para caminhos com acento no Windows)
# =====================================================================
def ler_imagem(caminho):
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    return cv2.imdecode(dados, cv2.IMREAD_COLOR)     # respeita a orientacao EXIF


def salvar_imagem(caminho, img):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(caminho.suffix, img)
    if not ok:
        raise IOError(f"Falha ao codificar {caminho}")
    buf.tofile(str(caminho))


def interpretar_nome(foto):
    """E1_preto_ref.jpg -> ('E1','preto','ref','digitos');
       E1_preto_simbolo_13.jpg -> ('E1','preto','ref','simbolo')"""
    partes = foto.stem.lower().split("_")
    if len(partes) < 3:
        raise ValueError(f"Nome fora do padrao: {foto.name}")
    escritor, caneta = partes[0].upper(), partes[1]
    if partes[2].startswith("simbolo"):
        return escritor, caneta, "ref", "simbolo"
    condicao = "_".join(partes[2:])
    return escritor, caneta, ALIAS_CONDICAO.get(condicao, condicao), "digitos"


# =====================================================================
# Percepcao: cinza -> suavizacao -> binarizacao -> morfologia
# =====================================================================
def roi_da(condicao, tipo):
    if tipo == "simbolo":
        return ROI_SIMBOLO
    return ROI_POR_CONDICAO.get(condicao, ROI_PADRAO)


def preparar(img, roi_frac):
    """Escala a foto para que a ROI tenha ~LARGURA_MAX px de largura e devolve a ROI em pixels.
    Assim os digitos pequenos (3 m) nao ficam minusculos e fotos enormes nao ficam lentas."""
    esc = min(LARGURA_MAX / (img.shape[1] * (roi_frac[2] - roi_frac[0])), ESCALA_MAX)
    if abs(esc - 1.0) > 1e-3:
        inter = cv2.INTER_AREA if esc < 1.0 else cv2.INTER_CUBIC
        img = cv2.resize(img, None, fx=esc, fy=esc, interpolation=inter)
    H, W = img.shape[:2]
    roi = (int(roi_frac[0] * W), int(roi_frac[1] * H), int(roi_frac[2] * W), int(roi_frac[3] * H))
    return img, roi


def canal_cinza(img):
    """Imagem em tons de cinza a partir do canal VERMELHO (BGR -> indice 2).
    O traco azul tem R baixo (fica escuro como o preto) e o quadro branco continua claro;
    cvtColor padrao deixaria o azul claro demais."""
    return np.ascontiguousarray(img[:, :, 2])


def binarizar(cinza, metodo=METODO):
    """Traco escuro sobre fundo claro -> traco BRANCO sobre fundo preto (ja invertido)."""
    suave = cv2.GaussianBlur(cinza, (5, 5), 0)
    if metodo == "otsu":
        _, b = cv2.threshold(suave, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return b
    bloco = int(cinza.shape[1] * BLOCO_REL) | 1                       # tem que ser impar
    return cv2.adaptiveThreshold(suave, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, bloco, C_ADAPT)


def morfologia(binaria):
    ka = cv2.getStructuringElement(cv2.MORPH_RECT, (K_ABERTURA, K_ABERTURA))
    kf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K_FECHAMENTO, K_FECHAMENTO))
    b = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, ka)
    return cv2.morphologyEx(b, cv2.MORPH_CLOSE, kf)


# =====================================================================
# Segmentacao: componentes conexos, juncao de fragmentos, filtros, linhas
# =====================================================================
def extrair_componentes(binaria):
    n, rot, stats, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        comps.append({"ids": [i], "x": int(x), "y": int(y), "w": int(w), "h": int(h), "area": int(area)})
    return comps, rot


def _fragmento_de(a, b, H):
    """b (menor) e fragmento de a? Ex.: o tracinho de cima de um 5 desconectado do corpo."""
    if a["h"] > 0.2 * H or a["w"] > 2.0 * a["h"]:
        return False                          # moldura, borda ou rede de manchas nunca "adota" fragmentos
    ov = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
    if ov <= 0 or ov / min(a["w"], b["w"]) < FRAG_OVERLAP_MIN:
        return False
    gap = max(a["y"], b["y"]) - min(a["y"] + a["h"], b["y"] + b["h"])   # negativo se sobrepoe
    return gap <= FRAG_GAP_MAX * a["h"] and b["h"] <= 0.6 * a["h"]


def _fundir(a, b):
    x0, y0 = min(a["x"], b["x"]), min(a["y"], b["y"])
    x1 = max(a["x"] + a["w"], b["x"] + b["w"])
    y1 = max(a["y"] + a["h"], b["y"] + b["h"])
    return {"ids": a["ids"] + b["ids"], "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
            "area": a["area"] + b["area"]}


def juntar_fragmentos(comps, H):
    comps = sorted(comps, key=lambda c: c["area"], reverse=True)
    mudou = True
    while mudou:
        mudou = False
        for i in range(len(comps)):
            for j in range(len(comps) - 1, i, -1):
                if _fragmento_de(comps[i], comps[j], H):
                    comps[i] = _fundir(comps[i], comps[j])
                    del comps[j]
                    mudou = True
                    break
            if mudou:
                break
    return comps


def filtrar(comps, H, W, digitos=True):
    """Descarta ruido, componentes que tocam a borda da ROI e formas implausiveis."""
    saida = []
    for c in comps:
        if c["area"] < AREA_MIN_REL * H * W or c["h"] < ALTURA_MIN_REL * W:
            continue
        if c["x"] <= 0 or c["y"] <= 0 or c["x"] + c["w"] >= W or c["y"] + c["h"] >= H:
            continue
        if digitos and c["w"] / c["h"] > RAZAO_MAX:
            continue
        saida.append(c)
    if digitos and saida:
        ref = np.median([c["h"] for c in saida])
        saida = [c for c in saida if c["h"] >= ALTURA_REL_MIN * ref]
    if digitos and len(saida) >= 5:
        # descarta o que e muito mais alto que o digito tipico (borda do quadro, sombra, professor)
        mediana = np.median([c["h"] for c in saida])
        saida = [c for c in saida if c["h"] <= ALTURA_REL_MAX * mediana]
    return saida


def agrupar_linhas(comps, k=None):
    """Agrupa em linhas pelo centro vertical; cada linha ordenada da esquerda para a direita.
    Se o numero de linhas (k) e conhecido, corta nas k-1 maiores lacunas verticais:
    isso tolera linhas inclinadas e digitos de alturas diferentes."""
    if not comps:
        return []
    if k and k > 1 and len(comps) >= k:
        ordem = sorted(comps, key=lambda c: c["y"] + c["h"] / 2)
        cys = np.array([c["y"] + c["h"] / 2 for c in ordem])
        cortes = sorted(np.argsort(np.diff(cys))[-(k - 1):] + 1)
        grupos, ini = [], 0
        for corte in list(cortes) + [len(ordem)]:
            grupos.append(ordem[ini:corte])
            ini = corte
        return [sorted(g, key=lambda c: c["x"]) for g in grupos]
    h_med = float(np.median([c["h"] for c in comps]))
    linhas = []
    for c in sorted(comps, key=lambda c: c["y"] + c["h"] / 2):
        cy = c["y"] + c["h"] / 2
        if linhas:
            media = np.mean([d["y"] + d["h"] / 2 for d in linhas[-1]])
            if abs(cy - media) < 0.6 * h_med:
                linhas[-1].append(c)
                continue
        linhas.append([c])
    return [sorted(l, key=lambda c: c["x"]) for l in linhas]


def unir_simbolo(comps):
    """Foto com UM simbolo: une os componentes relevantes (=, !, ? tem varias partes)."""
    if not comps:
        return None
    amax = max(c["area"] for c in comps)
    sel = [c for c in comps if c["area"] >= 0.1 * amax]
    x0, y0 = min(c["x"] for c in sel), min(c["y"] for c in sel)
    x1 = max(c["x"] + c["w"] for c in sel)
    y1 = max(c["y"] + c["h"] for c in sel)
    return {"ids": [i for c in sel for i in c["ids"]], "x": x0, "y": y0, "w": x1 - x0,
            "h": y1 - y0, "area": sum(c["area"] for c in sel)}


def componentes_da_binaria(binaria, tipo):
    """Componentes conexos -> juncao de fragmentos -> filtros."""
    H, W = binaria.shape
    comps, rot = extrair_componentes(binaria)
    comps = [c for c in comps if c["area"] >= FRAG_AREA_MIN_REL * H * W]
    comps = juntar_fragmentos(comps, H)
    comps = filtrar(comps, H, W, digitos=(tipo == "digitos"))
    return comps, rot


def reparar_linha(linha, n=DIGITOS_POR_LINHA):
    """SO PARA ROTULAR A BASE (a ordem 0..9 e conhecida). Se a linha tem de 1 a EXTRA_MAX
    componentes a mais que n, trata o menor deles: funde com o vizinho que ele sobrepoe
    horizontalmente (fragmento de digito, ex.: barra do 7) ou descarta (sujeira).
    O pipeline ao vivo (etapa 8) nao conhece a contagem e NAO usa esta funcao."""
    linha = sorted(linha, key=lambda c: c["x"])
    acoes = []
    if not (n < len(linha) <= n + EXTRA_MAX):
        return linha, acoes
    while len(linha) > n:
        i = int(np.argmin([c["area"] for c in linha]))
        c, outros = linha[i], linha[:i] + linha[i + 1:]
        ov = lambda d: min(c["x"] + c["w"], d["x"] + d["w"]) - max(c["x"], d["x"])
        viz = max(outros, key=ov)
        if ov(viz) >= 0.3 * c["w"]:
            linha = [d for d in outros if d is not viz] + [_fundir(viz, c)]
            acoes.append("fundido")
        else:
            linha = outros
            acoes.append("descartado")
        linha.sort(key=lambda d: d["x"])
    return linha, acoes


def espacamento_irregular(linha):
    """Intervalo muito maior que o tipico entre centros sugere digito perdido (e outro sobrando)."""
    cx = np.array([c["x"] + c["w"] / 2 for c in linha])
    d = np.diff(cx)
    return len(d) >= 3 and d.max() > ESPACAMENTO_MAX * np.median(d)


def segmentar(img_bgr, tipo, metodo=METODO, condicao="ref"):
    img, (x0, y0, x1, y1) = preparar(img_bgr, roi_da(condicao, tipo))
    cinza = canal_cinza(img)[y0:y1, x0:x1]
    binaria = morfologia(binarizar(cinza, metodo))
    comps, rot = componentes_da_binaria(binaria, tipo)
    return {"img": img, "roi": (x0, y0, x1, y1), "binaria": binaria, "rot": rot, "comps": comps}


# =====================================================================
# Normalizacao no estilo MNIST
# =====================================================================
def normalizar_mnist(mascara):
    """Maior lado = 20 px (preservando a proporcao), campo 28x28, centro de massa no centro."""
    h, w = mascara.shape
    esc = 20.0 / max(h, w)
    nw, nh = max(1, round(w * esc)), max(1, round(h * esc))
    pequeno = cv2.resize(mascara, (nw, nh), interpolation=cv2.INTER_AREA)
    campo = np.zeros((28, 28), np.uint8)
    y0, x0 = (28 - nh) // 2, (28 - nw) // 2
    campo[y0:y0 + nh, x0:x0 + nw] = pequeno
    m = cv2.moments(campo)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        M = np.float32([[1, 0, 14 - cx], [0, 1, 14 - cy]])
        campo = cv2.warpAffine(campo, M, (28, 28))
    return campo


def recortar(info, c):
    x, y, w, h = c["x"], c["y"], c["w"], c["h"]
    mascara = np.isin(info["rot"][y:y + h, x:x + w], c["ids"]).astype(np.uint8) * 255
    return normalizar_mnist(mascara)


# =====================================================================
# Depuracao visual
# =====================================================================
def desenhar_debug(info, linhas=None, simbolo=None):
    dbg = info["img"].copy()
    x0, y0, x1, y1 = info["roi"]
    cv2.rectangle(dbg, (x0, y0), (x1 - 1, y1 - 1), (255, 120, 0), 2)       # ROI
    for li, linha in enumerate(linhas or [], start=1):
        cor = (0, 200, 0) if len(linha) == DIGITOS_POR_LINHA else (0, 140, 255)
        for pi, c in enumerate(linha):
            p1 = (x0 + c["x"], y0 + c["y"])
            cv2.rectangle(dbg, p1, (p1[0] + c["w"], p1[1] + c["h"]), cor, 2)
            cv2.putText(dbg, str(pi), (p1[0], max(15, p1[1] - 6)), FONTE, 0.6, (0, 0, 255), 2)
        cv2.putText(dbg, f"L{li}: {len(linha)}", (x0 + linha[0]["x"], max(30, y0 + linha[0]["y"] - 30)),
                    FONTE, 0.8, cor, 2)
    if simbolo:
        p1 = (x0 + simbolo["x"], y0 + simbolo["y"])
        cv2.rectangle(dbg, p1, (p1[0] + simbolo["w"], p1[1] + simbolo["h"]), (0, 200, 0), 2)
    return dbg


def salvar_debug(saida, conjunto, foto, info, linhas=None, simbolo=None):
    """Salva a imagem com caixas (reduzida) e a binarizada da ROI, para diagnostico."""
    dbg = desenhar_debug(info, linhas, simbolo)
    if dbg.shape[1] > 1400:
        e = 1400 / dbg.shape[1]
        dbg = cv2.resize(dbg, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
    salvar_imagem(saida / "debug" / conjunto / f"{foto.stem}.jpg", dbg)
    salvar_imagem(saida / "debug" / conjunto / f"{foto.stem}_bin.png", info["binaria"])


def figura_etapas(foto, saida_png="figura_etapas.png", metodo=None, linhas_esperadas=3):
    """Figura do relatorio (4.4, item 5): original, binarizada, componentes e recortes 28x28."""
    _, _, condicao, _ = interpretar_nome(Path(foto))
    info = segmentar(ler_imagem(foto), "digitos", metodo or METODO, condicao)
    linhas = agrupar_linhas(info["comps"], linhas_esperadas)
    dbg = desenhar_debug(info, linhas)
    fig = plt.figure(figsize=(16, 6))
    gs = fig.add_gridspec(2, DIGITOS_POR_LINHA)
    for sl, imagem, titulo, cmap in [
        (gs[0, 0:3], cv2.cvtColor(info["img"], cv2.COLOR_BGR2RGB), "original", None),
        (gs[0, 3:6], info["binaria"], "binarizada (ROI)", "gray"),
        (gs[0, 6:10], cv2.cvtColor(dbg, cv2.COLOR_BGR2RGB), "componentes", None),
    ]:
        ax = fig.add_subplot(sl)
        ax.imshow(imagem, cmap=cmap)
        ax.set_title(titulo)
    primeira = next((l for l in linhas if len(l) == DIGITOS_POR_LINHA), [])
    for k, c in enumerate(primeira):
        ax = fig.add_subplot(gs[1, k])
        ax.imshow(recortar(info, c), cmap="gray")
        ax.set_title(f"{k}", fontsize=9)
    for ax in fig.axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(saida_png, dpi=150)
    plt.close(fig)
    print("Figura salva em", saida_png)


def comparar_binarizacao(foto, saida_png="comparacao_binarizacao.png"):
    """Otsu x adaptativa na mesma cena (exigido na secao 4.4, item 2)."""
    _, _, condicao, tipo = interpretar_nome(Path(foto))
    img, (x0, y0, x1, y1) = preparar(ler_imagem(foto), roi_da(condicao, tipo))
    cinza = canal_cinza(img)[y0:y1, x0:x1]
    fig, eixos = plt.subplots(1, 3, figsize=(15, 6))
    eixos[0].imshow(cinza, cmap="gray"); eixos[0].set_title("cinza (ROI)")
    eixos[1].imshow(binarizar(cinza, "otsu"), cmap="gray"); eixos[1].set_title("Otsu (global)")
    eixos[2].imshow(binarizar(cinza, "adaptativa"), cmap="gray"); eixos[2].set_title("adaptativa")
    for ax in eixos:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(saida_png, dpi=150)
    plt.close(fig)
    print("Comparacao salva em", saida_png)


# =====================================================================
# Processamento da base
# =====================================================================
def registro(base, arquivo="", rotulo="", linha="", posicao="", status="ok", obs=""):
    return {"arquivo": arquivo, "rotulo": rotulo, "escritor": base["escritor"],
            "condicao": base["condicao"], "conjunto": base["conjunto"], "caneta": base["caneta"],
            "linha": linha, "posicao": posicao, "origem": "real",
            "foto_original": base["foto_original"], "status": status, "obs": obs}


def tratar_digitos(foto, info, base, saida):
    esperadas = LINHAS_POR_ESCRITOR.get(base["escritor"], LINHAS_PADRAO)
    linhas = agrupar_linhas(info["comps"], esperadas)
    contagens = [len(l) for l in linhas]
    reparos = []
    for i, l in enumerate(linhas):
        linhas[i], acoes = reparar_linha(l)
        if acoes:
            reparos.append(f"L{i + 1}: {len(l)}->{len(linhas[i])} ({', '.join(acoes)})")
    validas = [l for l in linhas if len(l) == DIGITOS_POR_LINHA]
    salvar_debug(saida, base["conjunto"], foto, info, linhas=linhas)
    if len(validas) != esperadas:
        print(f"[REVISAR] {foto.name}: linhas com {contagens} (esperado {esperadas}x{DIGITOS_POR_LINHA})")
        return [registro(base, status=f"revisar: linhas {contagens}, esperado {esperadas}x{DIGITOS_POR_LINHA}")]
    obs = "; ".join(reparos)
    irregulares = [f"L{i + 1}" for i, l in enumerate(linhas) if espacamento_irregular(l)]
    if irregulares:
        obs = (obs + "; " if obs else "") + "espacamento irregular " + ",".join(irregulares)
    if obs:
        print(f"[CONFERIR] {foto.name}: {obs}")
    regs = []
    for li, linha in enumerate(validas, start=1):
        for pi, c in enumerate(linha):
            nome = f"{base['escritor']}_{base['caneta']}_{base['condicao']}_L{li}_P{pi}.png"
            salvar_imagem(saida / "recortes" / base["conjunto"] / str(pi) / nome, recortar(info, c))
            regs.append(registro(base, f"{base['conjunto']}/{pi}/{nome}", str(pi), li, pi, obs=obs))
    return regs


def tratar_simbolo(foto, info, base, saida):
    simb = unir_simbolo(info["comps"])
    salvar_debug(saida, base["conjunto"], foto, info, simbolo=simb)
    if simb is None:
        print(f"[REVISAR] {foto.name}: nenhum simbolo encontrado")
        return [registro(base, status="revisar: nenhum componente")]
    nome = f"{foto.stem}.png"
    salvar_imagem(saida / "recortes" / base["conjunto"] / "simbolo" / nome, recortar(info, simb))
    return [registro(base, f"{base['conjunto']}/simbolo/{nome}", "simbolo")]


def processar_conjunto(conjunto, raiz, saida, metodo):
    pasta = raiz / conjunto
    if not pasta.exists():
        print(f"Pasta nao encontrada: {pasta}")
        return []
    # limpa saidas antigas deste conjunto (nunca mexe em gan/)
    shutil.rmtree(saida / "recortes" / conjunto, ignore_errors=True)
    shutil.rmtree(saida / "debug" / conjunto, ignore_errors=True)
    registros = []
    for foto in sorted(pasta.rglob("*")):
        if foto.suffix.lower() not in EXTENSOES:
            continue
        try:
            escritor, caneta, condicao, tipo = interpretar_nome(foto)
        except ValueError as e:
            print("[IGNORADO]", e)
            continue
        base = {"escritor": escritor, "caneta": caneta, "condicao": condicao,
                "conjunto": conjunto, "foto_original": foto.name}
        img = ler_imagem(foto)
        if img is None:
            registros.append(registro(base, status="revisar: arquivo ilegivel"))
            print(f"[REVISAR] {foto.name}: arquivo ilegivel")
            continue
        info = segmentar(img, tipo, metodo, condicao)
        if tipo == "digitos":
            registros += tratar_digitos(foto, info, base, saida)
        else:
            registros += tratar_simbolo(foto, info, base, saida)
    return registros


# =====================================================================
# Carregar recortes para as proximas etapas (GAN, ajuste fino, avaliacao)
# =====================================================================
def carregar_recortes(saida="base_quadro_processada", conjuntos=("treino",),
                      origens=("real",), incluir_simbolos=False):
    """Retorna x (N,28,28) float32 em [0,1], y (N,) e o DataFrame correspondente."""
    saida = Path(saida)
    df = pd.read_csv(saida / "base_quadro.csv", dtype=str, keep_default_na=False)
    df = df[(df.status == "ok") & df.conjunto.isin(conjuntos) & df.origem.isin(origens)]
    if not incluir_simbolos:
        df = df[df.rotulo != "simbolo"]
    df = df.reset_index(drop=True)
    x = np.stack([cv2.imdecode(np.fromfile(str(saida / "recortes" / a), np.uint8), cv2.IMREAD_GRAYSCALE)
                  for a in df.arquivo]).astype("float32") / 255.0
    y = df.rotulo.astype(int).values if not incluir_simbolos else df.rotulo.values
    return x, y, df


# =====================================================================
# Linha de comando
# =====================================================================
def main():
    ap = argparse.ArgumentParser(description="Tratamento da Base do Quadro")
    ap.add_argument("--raiz", default="numeros")
    ap.add_argument("--saida", default="base_quadro_processada")
    ap.add_argument("--conjuntos", nargs="+", default=["treino", "validacao"],
                    choices=["treino", "validacao", "teste"])
    ap.add_argument("--metodo", default=METODO, choices=["adaptativa", "otsu"])
    ap.add_argument("--figura", help="gera a figura das etapas para esta foto")
    ap.add_argument("--comparar", help="compara Otsu x adaptativa para esta foto")
    args = ap.parse_args()

    if args.figura:
        figura_etapas(args.figura, metodo=args.metodo)
        return
    if args.comparar:
        comparar_binarizacao(args.comparar)
        return

    raiz, saida = Path(args.raiz), Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    registros = []
    for conjunto in args.conjuntos:
        print(f"\n=== {conjunto} ===")
        registros += processar_conjunto(conjunto, raiz, saida, args.metodo)

    novo = pd.DataFrame(registros).astype(str)
    csv = saida / "base_quadro.csv"
    if csv.exists():
        antigo = pd.read_csv(csv, dtype=str, keep_default_na=False)
        antigo = antigo[~antigo.conjunto.isin(args.conjuntos)]
        novo = pd.concat([antigo, novo], ignore_index=True)
    novo.to_csv(csv, index=False)

    ok = novo[novo.status == "ok"]
    rev = novo[novo.status != "ok"]
    conf = ok[ok.obs.fillna("") != ""] if "obs" in ok else ok.iloc[0:0]
    print("\nRecortes OK por conjunto e condicao:")
    print(ok.groupby(["conjunto", "condicao"]).size())
    print("\nRecortes por rotulo e conjunto:")
    print(pd.crosstab(ok.conjunto, ok.rotulo))
    print(f"\nFotos a revisar: {rev.foto_original.nunique()} | com reparo/aviso a conferir: {conf.foto_original.nunique()}")
    print("CSV salvo em", csv)


if __name__ == "__main__":
    main()
