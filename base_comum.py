
"""
base_comum.py - utilidades compartilhadas por tratamento_quadro.py (sequencial)
e tratamento_isolado.py (um digito por foto).

As duas bases escrevem na MESMA pasta (base_quadro_processada/) e no MESMO CSV.
Cada script so limpa e regrava o que e dele, identificado pela coluna `formato`
("sequencial" ou "isolado") e pelo prefixo "iso_" nos nomes dos recortes.
"""
import shutil
from pathlib import Path

import pandas as pd

PREFIXO_ISOLADO = "iso_"


def limpar_saida(saida, conjunto, formato):
    """Apaga recortes e debug antigos deste conjunto, mas SO do formato indicado."""
    saida = Path(saida)
    pasta_rec = saida / "recortes" / conjunto
    if pasta_rec.exists():
        for p in pasta_rec.rglob("*.png"):
            eh_isolado = p.name.startswith(PREFIXO_ISOLADO)
            if eh_isolado == (formato == "isolado"):
                p.unlink()
    pasta_dbg = saida / "debug" / conjunto
    if formato == "isolado":
        shutil.rmtree(pasta_dbg / "iso", ignore_errors=True)
    elif pasta_dbg.exists():
        for p in pasta_dbg.iterdir():          # debug sequencial fica na raiz da pasta
            if p.is_file():
                p.unlink()


def atualizar_csv(csv, novo, conjuntos, formato):
    """Junta `novo` ao CSV existente, trocando apenas as linhas deste formato e destes conjuntos."""
    csv = Path(csv)
    novo = novo.copy()
    novo["formato"] = formato
    if csv.exists():
        antigo = pd.read_csv(csv, dtype=str, keep_default_na=False)
        if "formato" not in antigo.columns:     # CSV antigo: tudo era sequencial
            antigo["formato"] = "sequencial"
        manter = ~(antigo.conjunto.isin(conjuntos) & (antigo.formato == formato))
        novo = pd.concat([antigo[manter], novo], ignore_index=True)
    novo.to_csv(csv, index=False)
    return novo


def checar_escritores(df):
    """Avisa se o mesmo escritor aparece em mais de um conjunto (vazamento treino/teste)."""
    ok = df[df.status == "ok"]
    por_conjunto = ok.groupby("conjunto").escritor.unique()
    print("\nEscritores por conjunto:")
    for conj, escs in por_conjunto.items():
        print(f"  {conj}: {', '.join(sorted(escs))}")
    n = ok.groupby("escritor").conjunto.nunique()
    for esc in n[n > 1].index:
        onde = sorted(ok[ok.escritor == esc].conjunto.unique())
        print(f"[ATENCAO] escritor {esc} aparece em mais de um conjunto: {onde}")
