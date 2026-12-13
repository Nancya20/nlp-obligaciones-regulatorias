"""Mide los dos fallos del campo `articulo` de los fragmentos de la Fase 1 (`src/segment/segmentador.py`).

Fallo 1 — rótulo suelto: «Artículo N.-» va solo en su línea (título y cuerpo en las siguientes); la expresión del segmentador exige
texto tras el rótulo, no lo reconoce, y los fragmentos siguientes heredan el `articulo` anterior (o quedan vacíos si es el primero).
Fallo 2 — citas en los considerandos: un «Art. 130.-» citado de otra norma antes de la fórmula resolutiva (RESUELVE, EXPIDE,
ACUERDA, DECRETA) fija `articulo`, que se hereda hasta el primer artículo propio y etiqueta los fragmentos del contexto.

Dos mediciones, con reglas de acceso distintas:
- Desarrollo (train, val, aux_train): se vuelve a segmentar el texto limpio en memoria con el segmentador actual y con tres variantes
  acumulativas de la corrección propuesta (medición histórica sobre la copia del segmentador anterior, `segmentador_previo_a_la_correccion.py`; la corrección ya está aplicada en `src/segment`):
    V1 rótulo suelto fija `articulo`; V2 además `articulo` se reinicia al llegar a la fórmula resolutiva; V3 además los fragmentos
    anteriores a la fórmula (con considerandos reconocibles antes) no llevan `articulo`. Cada fragmento se atribuye a la primera
    variante que lo cambia. Los offsets y el número de fragmentos no cambian (ids estables): se verifica.
- Resto de splits (test, gold, excluidos…): SOLO columnas de metadatos de `fragmentos.parquet` (la columna `texto` no se lee), con
  cuatro señales indirectas (E: fragmentos candidatos clasificados como considerandos que llevan `articulo`; es una COTA SUPERIOR de las citas, porque incluye artículos propios de los documentos donde la sección «considerandos» no se cierra; A: vacío antes del primer artículo con numeración que no empieza en 1; B: huecos pequeños de numeración
  que empieza en 1; D: corrida inicial con un número alto que luego baja). Es una COTA INFERIOR: no ve el texto.
  Pasa por `autorizar_test(..., "fase1_inventario")` (queda registrado en reports/test_access.log).

Uso: python -m src.analysis.medicion_articulo_origen [--salida experiments/segmentacion]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
SPLITS_DESARROLLO = ("train", "val", "aux_train")

_PARCHE_ROTULO = [
    ('RE_VINETA = re.compile(r"^[-•●▪–]\\s+")',
     'RE_VINETA = re.compile(r"^[-•●▪–]\\s+")\nRE_ROTULO_SOLO = re.compile(r"^Art(?:[íi]culo|\\.)\\s*(\\d+[A-Za-z0-9\\.\\-]*?)\\s*[\\.\\-–—]*\\s*$")'),
    ('        nivel, art, desp, contenido = _quitar_etiqueta(par)\n',
     '        m_solo = RE_ROTULO_SOLO.match(par)\n        if m_solo and seccion != "considerandos":\n'
     '            articulo, lead_in_id = m_solo.group(1).rstrip(".-"), None\n        nivel, art, desp, contenido = _quitar_etiqueta(par)\n')]
_PARCHE_REINICIO = [
    ('        if RE_SEC_DISPOSITIVA.match(p):\n            seccion = "dispositivo"\n',
     '        if RE_SEC_DISPOSITIVA.match(p):\n            seccion = "dispositivo"\n            articulo = None\n')]
_PARCHE_PREAMBULO = [
    ('    pos = 0\n    for idx_p, par in enumerate(texto.split("\\n")):\n',
     '    pos = 0\n    formula = _indice_formula(texto)\n    for idx_p, par in enumerate(texto.split("\\n")):\n'),
    ('        nivel, art, desp, contenido = _quitar_etiqueta(par)\n        if nivel == "articulo":\n            articulo, lead_in_id = art, None\n',
     '        nivel, art, desp, contenido = _quitar_etiqueta(par)\n        en_preambulo = formula is not None and idx_p < formula\n'
     '        if nivel == "articulo":\n            articulo, lead_in_id = (None if en_preambulo else art), None\n'),
    ('"char_start": fa, "char_end": fb, "texto": trozo, "articulo": articulo,',
     '"char_start": fa, "char_end": fb, "texto": trozo, "articulo": None if en_preambulo else articulo,')]
VARIANTES = {"V1": _PARCHE_ROTULO, "V2": _PARCHE_ROTULO + _PARCHE_REINICIO,
             "V3": _PARCHE_ROTULO + _PARCHE_REINICIO + _PARCHE_PREAMBULO}


def _indice_formula(texto: str):
    """Misma regla que el parser jerárquico: primera fórmula resolutiva, solo si antes hay considerandos reconocibles."""
    from ..segment.segmentador import RE_QUE, RE_SEC_CONSIDERANDO, RE_SEC_DISPOSITIVA
    hay = False
    for i, ln in enumerate(texto.split("\n")):
        p = ln.strip()
        if RE_SEC_DISPOSITIVA.match(p):
            return i if hay else None
        if RE_SEC_CONSIDERANDO.match(p) or RE_QUE.match(p):
            hay = True
    return None


def cargar_variantes() -> dict:
    """Segmentador actual y variantes, ejecutadas desde copias en memoria de su código fuente."""
    original = (RAIZ / "src" / "analysis" / "segmentador_previo_a_la_correccion.py").read_text(encoding="utf-8")
    fuentes = {"actual": original}
    for nombre, parches in VARIANTES.items():
        s = original
        for a, b in parches:
            if s.count(a) != 1:
                raise RuntimeError(f"el parche {nombre} no aplica de forma única (¿cambió segmentador.py?): {a[:60]!r}")
            s = s.replace(a, b)
        fuentes[nombre] = s
    out = {}
    for nombre, s in fuentes.items():
        ns = {"__name__": "src.segment.segmentador_medicion", "__package__": "src.segment", "_indice_formula": _indice_formula}
        exec(compile(s, f"segmentador_{nombre}", "exec"), ns)
        out[nombre] = ns["segmentar"]
    return out


def _contar(t: str) -> int:
    return int(len(t.split()) * 1.4) + 1            # contador de tokens aproximado, el mismo en todas las variantes


def comparar_documento(texto: str, seg: dict, min_chars: int = 40, min_palabras: int = 6) -> dict:
    """Fragmentos cuyo `articulo` cambia, atribuidos a la primera variante que los cambia. Verifica ids estables."""
    from ..segment.segmentador import es_candidato
    base = seg["actual"](texto, [], _contar, 480, 32)
    v = {k: seg[k](texto, [], _contar, 480, 32) for k in VARIANTES}
    estable = all(len(x) == len(base) and all((a["char_start"], a["char_end"]) == (b["char_start"], b["char_end"])
                                              for a, b in zip(base, x)) for x in v.values())
    cand = [es_candidato(f["texto"], min_chars, min_palabras)[0] for f in base]
    r = {"n_frag": len(base), "n_cand": sum(cand), "ids_estables": estable}
    previo = base
    for k in ("V1", "V2", "V3"):
        idx = [i for i, (a, b) in enumerate(zip(previo, v[k])) if a["articulo"] != b["articulo"]]
        r[f"{k}_frag"] = len(idx)
        r[f"{k}_cand"] = sum(cand[i] for i in idx)
        previo = v[k]
    return r


def medir_desarrollo(inv: pd.DataFrame, dir_textos: Path) -> pd.DataFrame:
    seg = cargar_variantes()
    filas = []
    for doc_id, f in inv[inv["split"].isin(SPLITS_DESARROLLO)].iterrows():
        p = dir_textos / f"{doc_id}.txt"
        if not p.exists():
            continue
        r = comparar_documento(p.read_text(encoding="utf-8"), seg)
        filas.append({"doc_id": doc_id, "split": f["split"], "dominio": f.get("dominio"), **r})
    return pd.DataFrame(filas)


def _num(a):
    m = re.match(r"^(\d+)", str(a)) if a is not None and not pd.isna(a) else None
    return int(m.group(1)) if m else None


def senales_metadatos(ruta: Path = RAIZ / "data" / "interim" / "fragmentos.parquet") -> pd.DataFrame:
    """Señales A, B y D por documento con SOLO columnas de metadatos (cota inferior; no lee `texto`)."""
    import pyarrow.parquet as pq
    from ..guard import autorizar_test
    autorizar_test(f"{ruta.as_posix()} (solo columnas de metadatos, sin texto: señales de artículo vacío o heredado)", "fase1_inventario")
    cols = ["doc_id", "orden", "articulo", "seccion", "candidato", "split", "dominio", "pool_gold"]
    df = pq.read_table(ruta, columns=cols).to_pandas()
    assert "texto" not in df.columns
    df = df.sort_values(["doc_id", "orden"])
    df["vacio"] = df["articulo"].isna() | (df["articulo"].astype(str).str.strip() == "")
    d = df[(df["seccion"] == "dispositivo") & df["candidato"].fillna(False)]
    # E: candidatos en `considerandos` con artículo: cota superior de las citas (también cuenta artículos propios si la sección no se cierra)
    e = df[(df["seccion"] == "considerandos") & df["candidato"].fillna(False) & ~df["vacio"]]
    filas_e = e.groupby("doc_id").agg(frag_E=("orden", "size"), pool_gold_E=("pool_gold", lambda s: int(s.fillna(False).sum())))
    filas = []
    for doc, g in d.groupby("doc_id", sort=False):
        llenos = g[~g.vacio]
        fila = {"doc_id": doc, "split": g["split"].iloc[0], "n_disp_cand": len(g), "A": False, "B": False, "D": False,
                "frag_A": 0, "frag_B": 0, "frag_D": 0, "pool_gold_afectados": 0}
        nums = sorted({_num(a) for a in llenos["articulo"] if _num(a) is not None})
        if nums and max(nums) <= 400:
            primero = _num(llenos.iloc[0]["articulo"])
            antes = int(g.loc[g.index < llenos.index[0], "vacio"].sum())
            huecos = len(set(range(1, max(nums) + 1)) - set(nums))
            fila["A"] = bool(primero > 1 and antes > 0)
            fila["B"] = bool(primero == 1 and 1 <= huecos <= 3)
            fila["frag_A"] = antes if fila["A"] else 0
            fila["frag_B"] = round(huecos * len(g) / len(nums)) if fila["B"] else 0
            fila["pool_gold_afectados"] = int((g.vacio & g.pool_gold.fillna(False)).sum()) if fila["A"] else 0
        seq = [_num(a) for a in g["articulo"]]
        validos = [n for n in seq if n is not None]
        if len(validos) >= 2:
            k0, corrida = validos[0], 0
            for n in seq:
                if n is None or n == k0:
                    corrida += 1
                else:
                    break
            posteriores = [n for n in validos if n != k0]
            if posteriores and k0 > min(posteriores) and k0 > 1:
                fila["D"], fila["frag_D"] = True, corrida
                fila["pool_gold_afectados"] += int(g.iloc[:corrida].pool_gold.fillna(False).sum())
        fila["senal"] = fila["A"] or fila["B"] or fila["D"]
        fila["frag_estimados"] = max(fila["frag_A"], fila["frag_B"], fila["frag_D"]) if fila["senal"] else 0
        filas.append(fila)
    out = pd.DataFrame(filas).merge(filas_e, left_on="doc_id", right_index=True, how="outer")
    out[["frag_E", "pool_gold_E"]] = out[["frag_E", "pool_gold_E"]].fillna(0).astype(int)
    split_doc = df.drop_duplicates("doc_id").set_index("doc_id")["split"]
    out["split"] = out["split"].fillna(out["doc_id"].map(split_doc))
    out["senal"] = out["senal"].fillna(False).astype(bool)
    for c in ("A", "B", "D"):
        out[c] = out[c].fillna(False).astype(bool)
    out[["n_disp_cand", "frag_estimados", "pool_gold_afectados", "frag_A", "frag_B", "frag_D"]] =         out[["n_disp_cand", "frag_estimados", "pool_gold_afectados", "frag_A", "frag_B", "frag_D"]].fillna(0)
    out["senal_E"] = out.frag_E > 0
    return out


def resumen_desarrollo(x: pd.DataFrame) -> pd.DataFrame:
    g = x.groupby("split").agg(docs=("doc_id", "size"), frag=("n_frag", "sum"), cand=("n_cand", "sum"),
                               V1_frag=("V1_frag", "sum"), V2_frag=("V2_frag", "sum"), V3_frag=("V3_frag", "sum"),
                               V1_cand=("V1_cand", "sum"), V2_cand=("V2_cand", "sum"), V3_cand=("V3_cand", "sum"))
    for k in ("V1", "V2", "V3"):
        g[f"docs_{k}"] = x.groupby("split").apply(lambda t, k=k: int((t[f"{k}_frag"] > 0).sum()), include_groups=False)
    g["docs_algun_fallo"] = x.assign(a=(x.V1_frag + x.V2_frag + x.V3_frag) > 0).groupby("split").a.sum().astype(int)
    g["pct_frag_cambia"] = (100 * (g.V1_frag + g.V2_frag + g.V3_frag) / g.frag).round(2)
    g["pct_cand_cambia"] = (100 * (g.V1_cand + g.V2_cand + g.V3_cand) / g.cand).round(2)
    return g


def main() -> None:
    sys.path.insert(0, str(RAIZ))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--salida", type=Path, default=RAIZ / "experiments" / "segmentacion")
    ap.add_argument("--textos", type=Path, default=RAIZ / "data" / "interim" / "textos")
    a = ap.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    inv = pd.read_parquet(RAIZ / "data" / "interim" / "inventario_docs.parquet").set_index("doc_id")
    x = medir_desarrollo(inv, a.textos)
    x.to_csv(a.salida / "medicion_articulo_desarrollo_por_doc.csv", index=False, encoding="utf-8")
    r = resumen_desarrollo(x)
    r.to_csv(a.salida / "medicion_articulo_desarrollo_por_split.csv", encoding="utf-8")
    print("DESARROLLO (texto, segmentador actual vs variantes en memoria); ids estables en todos los documentos:", bool(x.ids_estables.all()))
    print(r.to_string())
    s = senales_metadatos()
    s.to_csv(a.salida / "medicion_articulo_metadatos_por_doc.csv", index=False, encoding="utf-8")
    t = s.groupby("split").agg(docs=("doc_id", "size"), docs_con_senal=("senal", "sum"), A=("A", "sum"), B=("B", "sum"), D=("D", "sum"),
                               frag_estimados=("frag_estimados", "sum"), frag_disp_cand=("n_disp_cand", "sum"),
                               pool_gold_afectados=("pool_gold_afectados", "sum"), docs_E=("senal_E", "sum"),
                               frag_E=("frag_E", "sum"), pool_gold_E=("pool_gold_E", "sum"))
    t["pct_docs"] = (100 * t.docs_con_senal / t.docs).round(1)
    t["pct_frag"] = (100 * t.frag_estimados / t.frag_disp_cand).round(2)
    t.to_csv(a.salida / "medicion_articulo_metadatos_por_split.csv", encoding="utf-8")
    print("\nTODOS LOS SPLITS, solo metadatos (cota inferior):")
    print(t.astype({"docs_con_senal": int, "A": int, "B": int, "D": int, "frag_estimados": int, "pool_gold_afectados": int, "docs_E": int}).to_string())


if __name__ == "__main__":
    main()
