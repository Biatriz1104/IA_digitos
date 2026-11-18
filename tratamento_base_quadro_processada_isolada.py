"""
tratamento_base_quadro_processada_isolada.py - Versão Corrigida para Números Isolados

Entrada : fotos_numeros/{treino,validacao,teste}/{0-9}/arquivo.jpg
Saida   : base_quadro_processada_isolada/
              recortes/<conjunto>/<rotulo>/<nome>.png   (28x28, estilo MNIST)
              debug/<conjunto>/<rotulo>/<foto>_debug.jpg (caixas corrigidas)
              base_quadro_isolada.csv
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# =====================================================================
# PARAMETROS AJUSTADOS PARA NÚMEROS ISOLADOS
# =====================================================================
EXTENSOES = {".jpg", ".jpeg", ".png"}
METODO = "adaptativa"               
BLOCO_REL = 1 / 20                  
C_ADAPT = 12                        
K_ABERTURA = 1                      
# Aumentamos levemente o fechamento para juntar partes de números (ex: o 5 pontilhado)
K_FECHAMENTO = 9                    
FONTE = cv2.FONT_HERSHEY_SIMPLEX


def ler_imagem(caminho):
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    return cv2.imdecode(dados, cv2.IMREAD_COLOR)


def salvar_imagem(caminho, img):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(caminho.suffix, img)
    if not ok:
        raise IOError(f"Falha ao codificar {caminho}")
    buf.tofile(str(caminho))


def interpretar_nome_isolado(foto):
    partes = foto.stem.lower().split("_")
    escritor = partes[0].upper() if len(partes) > 0 else "DESCONHECIDO"
    caneta = partes[1] if len(partes) > 1 else "desconhecida"
    condicao = "_".join(partes[2:]) if len(partes) > 2 else "ref"
    return escritor, caneta, condicao


def canal_cinza(img):
    if len(img.shape) == 2:
        return img
    return np.ascontiguousarray(img[:, :, 2])


def binarizar(cinza, metodo=METODO):
    suave = cv2.GaussianBlur(cinza, (5, 5), 0)
    if metodo == "otsu":
        _, b = cv2.threshold(suave, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return b
    bloco = int(cinza.shape[1] * BLOCO_REL) | 1
    return cv2.adaptiveThreshold(suave, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, bloco, C_ADAPT)


def morfologia(binaria):
    ka = cv2.getStructuringElement(cv2.MORPH_RECT, (K_ABERTURA, K_ABERTURA))
    # Kernel maior para unificar traços separados (como o 5 pontilhado)
    kf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K_FECHAMENTO, K_FECHAMENTO))
    b = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, ka)
    return cv2.morphologyEx(b, cv2.MORPH_CLOSE, kf)


def normalizar_mnist(mascara):
    h, w = mascara.shape
    if h == 0 or w == 0:
        return np.zeros((28, 28), np.uint8)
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


def processar_recorte_isolado(img_bgr):
    """
    Abordagem corrigida para números isolados:
    Foca no objeto central principal da foto, ignorando riscos compridos nas bordas 
    e unindo componentes próximos (ótimo para números pontilhados ou com falhas).
    """
    cinza = canal_cinza(img_bgr)
    binaria = morfologia(binarizar(cinza))
    
    H, W = binaria.shape
    n, rot, stats, centroids = cv2.connectedComponentsWithStats(binaria, connectivity=8)
    
    if n <= 1:
        return cv2.resize(binaria, (28, 28)), cv2.cvtColor(binaria, cv2.COLOR_GRAY2BGR)
    
    # Filtrar componentes que são ruídos óbvios de borda (ex: riscos verticais muito finos e longos)
    candidatos = []
    centro_img_x = W / 2
    centro_img_y = H / 2

    for i in range(1, n):
        x, y, w, h, area = stats[i]
        
        # Ignora componentes extremamente estreitos que atravessam a imagem de ponta a ponta (riscos no quadro)
        if h > 0.8 * H and w < 0.05 * W: 
            continue
        if w > 0.8 * W and h < 0.05 * H: 
            continue
            
        # Prioriza o que está mais próximo do centro da imagem
        cx, cy = centroids[i]
        dist_centro = np.sqrt((cx - centro_img_x)**2 + (cy - centro_img_y)**2)
        
        candidatos.append((i, area, dist_centro, stats[i]))

    if not candidatos:
        # Fallback se todos forem filtrados
        maior_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        x, y, w, h, _ = stats[maior_idx]
    else:
        # Escolhe o melhor componente baseado em tamanho e proximidade do centro
        # Ordena por área (relevância) mas penaliza um pouco se estiver muito longe do centro
        candidatos.sort(key=lambda item: -item[1] + item[2] * 0.5)
        melhor = candidatos[0]
        i_melhor = melhor[0]
        x, y, w, h, _ = melhor[3]

    # Cria imagem de debug contornando corretamente o dígito central
    dbg_img = cv2.cvtColor(binaria, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(dbg_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    mascara = np.isin(rot[y:y + h, x:x + w], [i_melhor]).astype(np.uint8) * 255
    return normalizar_mnist(mascara), dbg_img


def registro(base, arquivo="", rotulo="", linha="", posicao="", status="ok", obs=""):
    return {
        "arquivo": arquivo, "rotulo": str(rotulo), "escritor": base["escritor"],
        "condicao": base["condicao"], "conjunto": base["conjunto"], "caneta": base["caneta"],
        "linha": linha, "posicao": posicao, "origem": "real_isolado",
        "foto_original": base["foto_original"], "status": status, "obs": obs
    }


def processar_conjunto_isolado(conjunto, raiz, saida, metodo):
    pasta_conjunto = raiz / conjunto
    if not pasta_conjunto.exists():
        print(f"Pasta nao encontrada: {pasta_conjunto}")
        return []

    registros = []
    for pasta_classe in sorted(pasta_conjunto.iterdir()):
        if not pasta_classe.is_dir():
            continue
        
        rotulo_str = pasta_classe.name
        if not rotulo_str.isdigit() or not (0 <= int(rotulo_str) <= 9):
            continue  
        
        rotulo = int(rotulo_str)

        for foto in sorted(pasta_classe.glob("*")):
            if foto.suffix.lower() not in EXTENSOES:
                continue

            escritor, caneta, condicao = interpretar_nome_isolado(foto)
            base = {
                "escritor": escritor, "caneta": caneta, "condicao": condicao,
                "conjunto": conjunto, "foto_original": foto.name
            }

            img = ler_imagem(foto)
            if img is None:
                registros.append(registro(base, status="revisar: arquivo ilegivel"))
                continue

            img_processada, img_debug = processar_recorte_isolado(img)

            nome_saida = f"isolado_{escritor}_{caneta}_{condicao}_{foto.stem}.png"
            caminho_relativo_recorte = f"{conjunto}/{rotulo}/{nome_saida}"
            caminho_absoluto_recorte = saida / "recortes" / caminho_relativo_recorte
            caminho_absoluto_debug = saida / "debug" / conjunto / str(rotulo) / f"{foto.stem}_debug.jpg"

            salvar_imagem(caminho_absoluto_recorte, img_processada)
            salvar_imagem(caminho_absoluto_debug, img_debug)

            registros.append(registro(base, arquivo=caminho_relativo_recorte, rotulo=rotulo, status="ok", obs="numero_isolado"))

    return registros


def main():
    ap = argparse.ArgumentParser(description="Tratamento Isolado Corrigido")
    ap.add_argument("--raiz", default="fotos_numeros/fotos_numeros", help="Pasta raiz contendo treino, validacao, teste")
    ap.add_argument("--saida", default="base_quadro_processada_isolada", help="Pasta de destino isolada")
    ap.add_argument("--conjuntos", nargs="+", default=["treino", "validacao"],
                    choices=["treino", "validacao", "teste"])
    ap.add_argument("--metodo", default=METODO, choices=["adaptativa", "otsu"])
    args = ap.parse_args()

    # Já deixei o padrão da raiz apontando para fotos_numeros/fotos_numeros para facilitar para você!
    raiz, saida = Path(args.raiz), Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)

    todos_registros = []
    for conjunto in args.conjuntos:
        print(f"\n=== Processando conjunto isolado: {conjunto} ===")
        todos_registros += processar_conjunto_isolado(conjunto, raiz, saida, args.metodo)

    if not todos_registros:
        print("Nenhum registro processado. Verifique o caminho da pasta --raiz.")
        return

    novo_df = pd.DataFrame(todos_registros).astype(str)
    csv_path = saida / "base_quadro_isolada.csv"
    novo_df.to_csv(csv_path, index=False)

    print(f"\n[Sucesso] Processamento corrigido concluído!")
    print(f"Total de novas imagens processadas: {len(novo_df)}")
    print(f"Verifique a pasta de debug em: {saida / 'debug'} para confirmar se os cortes estão perfeitos!")


if __name__ == "__main__":
    main()