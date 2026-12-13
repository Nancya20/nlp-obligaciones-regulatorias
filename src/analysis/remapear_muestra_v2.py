"""Remapeo de la muestra congelada v3 (y del piloto) al corpus v2, sin re-muestrear.
Criterio (decisión de la autora, 2026-10-27):
  - fragmento de v1 con un fragmento de v2 de texto idéntico (hash) -> ese fragmento ("exacto");
  - fragmento de v1 cuyo texto cambia -> se REEMPLAZA por su(s) fragmento(s) v2: los que se solapan con él, medido en palabras
    (alineación difflib sobre los fragmentos v2 vecinos del mismo documento); se registra el solapamiento de cada uno y la similitud.
    Un fragmento v1 puede dar varios v2 (la muestra queda en más de 200) y nunca se descarta.
El texto de los fragmentos de test está en BLANCO en fragmentos.parquet (`texto` = NaN), así que el texto se obtiene SIEMPRE rebanando
`data/<version>/textos/<doc>.txt` con char_start:char_end (con `assert` contra `texto` en los fragmentos no protegidos).
No modifica data/sampling/test_telecom_v3_t2_rng_estable. Escribe en data/sampling/test_telecom_v3_sobre_v2/:
  muestra.parquet, remapeo_muestra_v3_a_v2.csv (una fila por par frag_id_v1 -> frag_id_v2), MANIFEST.json,
  inception_piloto_v2/{documentos/, manifest_documentos.csv, remapeo_piloto.csv}
Solo imprime conteos, ids, longitudes, solapamientos y hashes (nunca texto).
Uso: python -m src.analysis.remapear_muestra_v2"""
import difflib
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, ".")
from src.annotation.exportar_documentos_inception import COLUMNAS_MANIFEST, nombre_documento  # noqa: E402
from src.guard import autorizar_test  # noqa: E402

ALIAS = {"tel-a6cd23569c": "tel-f16c34db29"}          # mismo documento (texto idéntico), el PDF cambió de bytes
VENTANA = 8                                           # fragmentos v2 vecinos (por índice) que se miran para un fragmento cuyo texto cambia
BLOQUE_MIN = 5                                        # solo cuentan tramos de >= 5 palabras CONSECUTIVAS en común (las palabras sueltas como «de» o «la» no son solapamiento)
MIN_PALABRAS_SOLAPE = 5                               # palabras en común (en tramos) mínimas para considerar que un fragmento v2 se solapa
FRACCION_V1 = 0.5                                     # entra el fragmento v2 que cubre >= 50 % de las palabras de v1 (v1 casi contenido en él)
FRACCION_V2 = 0.8                                     # o el que está cubierto >= 80 % por v1 con >= PALABRAS_V2 palabras en común (v2 contenido en el tramo v1)
PALABRAS_V2 = 10                                      # evita fragmentos cortos que solo repiten una frase del documento


def H(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def palabras(t: str) -> list[str]:
    return re.findall(r"\w+", t.lower())


def solape(w1: list[str], w2: list[str]) -> tuple[int, float, float, float]:
    """(palabras en común en tramos de >= BLOQUE_MIN consecutivas, fracción de w1 cubierta, fracción de w2 cubierta, similitud difflib)."""
    sm = difflib.SequenceMatcher(None, w1, w2, autojunk=False)
    n = sum(b.size for b in sm.get_matching_blocks() if b.size >= BLOQUE_MIN)
    return n, n / max(len(w1), 1), n / max(len(w2), 1), sm.ratio()


def main() -> None:
    autorizar_test("muestra v3 y piloto: remapeo al corpus v2; solo conteos, ids, longitudes, solapamientos y hashes", "fase1_inventario")
    origen = Path("data/sampling/test_telecom_v3_t2_rng_estable")
    destino = Path("data/sampling/test_telecom_v3_sobre_v2")
    muestra = pd.read_parquet(origen / "muestra.parquet")
    f1 = pd.read_parquet("data/interim/fragmentos.parquet", columns=["frag_id", "doc_id", "orden", "char_start", "char_end"]).set_index("frag_id")
    f2 = pd.read_parquet("data/interim_v2/fragmentos.parquet", columns=["frag_id", "doc_id", "orden", "char_start", "char_end", "pagina", "seccion", "split", "texto"])
    cache: dict = {}

    def doc_texto(version: str, d: str) -> str:
        if (version, d) not in cache:
            cache[(version, d)] = Path(f"data/{version}/textos/{d}.txt").read_text(encoding="utf-8")
        return cache[(version, d)]

    f2["t"] = [doc_texto("interim_v2", r.doc_id)[int(r.char_start):int(r.char_end)] for r in f2.itertuples()]
    vis = f2[f2.texto.notna()]
    assert (vis.t == vis.texto).all(), "la rebanada no coincide con el texto de fragmentos.parquet (v2)"
    f2["h"] = f2.t.map(H)
    por_doc = {d: g.sort_values("orden").reset_index(drop=True) for d, g in f2.groupby("doc_id")}
    usados: set = set()
    filas = []
    for r in muestra.itertuples():
        d1, d2 = r.doc_id, ALIAS.get(r.doc_id, r.doc_id)
        a = f1.loc[r.frag_id]
        t1 = doc_texto("interim", d1)[int(a.char_start):int(a.char_end)]
        assert t1.strip(), f"texto v1 vacío: {r.frag_id}"
        base = {"frag_id_v1": r.frag_id, "doc_id_v1": d1, "doc_id_v2": d2, "len_v1": len(t1), "palabras_v1": len(palabras(t1)), "hash_v1": H(t1)[:16]}
        g = por_doc.get(d2)
        if g is None:
            filas.append({**base, "frag_id_v2": "", "estado": "documento_ausente_en_v2", "motivo": "el documento no está en v2"})
            continue
        exacto = g[(g.h == H(t1)) & (~g.frag_id.isin(usados))]
        if len(exacto):
            x = exacto.iloc[0]
            usados.add(x.frag_id)
            filas.append({**base, "frag_id_v2": x.frag_id, "estado": "igual_texto_igual_id" if x.frag_id == r.frag_id else "igual_texto_otro_id",
                          "len_v2": len(t1), "palabras_v2": len(palabras(t1)), "hash_v2": H(t1)[:16], "solapamiento_v1": 1.0, "solapamiento_v2": 1.0, "similitud": 1.0,
                          "motivo": "texto idéntico (hash); mismo frag_id" if x.frag_id == r.frag_id else
                          f"texto idéntico (hash); el índice del fragmento pasa de {int(a.orden)} a {int(x.orden)} por fragmentos añadidos o fusionados antes"})
            continue
        # texto cambiado: fragmentos v2 vecinos (por índice) que se solapan en palabras
        w1 = palabras(t1)
        cand = g[(g.orden >= int(a.orden) - VENTANA) & (g.orden <= int(a.orden) + VENTANA)]
        puntos = []
        for x in cand.itertuples():
            n, c1, c2, s = solape(w1, palabras(x.t))
            if n >= MIN_PALABRAS_SOLAPE:
                puntos.append((x, n, c1, c2, s))
        assert puntos, f"{r.frag_id}: ningún fragmento v2 vecino se solapa"
        mejor = max(puntos, key=lambda p: p[1])[0].frag_id
        for x, n, c1, c2, s in sorted(puntos, key=lambda p: p[0].orden):
            if x.frag_id != mejor and not (c1 >= FRACCION_V1 or (c2 >= FRACCION_V2 and n >= PALABRAS_V2)):
                continue
            filas.append({**base, "frag_id_v2": x.frag_id, "estado": "texto_cambia_reemplazado_por_v2", "len_v2": len(x.t), "palabras_v2": len(palabras(x.t)),
                          "hash_v2": H(x.t)[:16], "solapamiento_v1": round(c1, 3), "solapamiento_v2": round(c2, 3), "similitud": round(s, 3),
                          "motivo": "el texto v1 cambia por la limpieza corregida; se reemplaza por el fragmento v2 que se solapa "
                                    f"({n} palabras en común en tramos de >= 5 consecutivas, cubre {c1:.0%} de las palabras de v1 y {c2:.0%} de las de v2)"})
    rm = pd.DataFrame(filas)
    destino.mkdir(parents=True, exist_ok=True)
    rm.to_csv(destino / "remapeo_muestra_v3_a_v2.csv", index=False, encoding="utf-8-sig")

    v2i = f2.drop_duplicates("frag_id").set_index("frag_id")
    util = rm[rm.frag_id_v2.fillna("") != ""]
    partes = []
    for p in util.itertuples():
        fila = muestra[muestra.frag_id == p.frag_id_v1].iloc[0].copy()
        fila["frag_id_origen_v1"] = p.frag_id_v1
        fila["origen_remapeo"] = "exacto" if p.estado.startswith("igual") else "reemplazo_v2"
        fila["frag_id"] = p.frag_id_v2
        fila["doc_id"] = v2i.at[p.frag_id_v2, "doc_id"]
        for c in ("char_start", "char_end", "pagina", "seccion"):
            if c in fila.index:
                fila[c] = v2i.at[p.frag_id_v2, c]
        if "texto" in fila.index:
            fila["texto"] = v2i.at[p.frag_id_v2, "t"]
        partes.append(fila)
    nueva = pd.DataFrame(partes).reset_index(drop=True)
    repetidos = nueva[nueva.frag_id.duplicated(keep=False)]
    if len(repetidos):
        print("fragmentos v2 pedidos por más de un fragmento v1 (se conserva una sola fila; la tabla de equivalencia guarda todos los pares):",
              sorted(repetidos.frag_id.unique()), "<-", sorted(repetidos.frag_id_origen_v1))
    nueva = nueva.drop_duplicates("frag_id").reset_index(drop=True)
    nueva.to_parquet(destino / "muestra.parquet", index=False)
    huella_m = hashlib.sha256((destino / "muestra.parquet").read_bytes()).hexdigest()
    tabla = hashlib.sha256((destino / "remapeo_muestra_v3_a_v2.csv").read_bytes()).hexdigest()

    print("muestra v3:", len(muestra), "fragmentos,", muestra.doc_id.nunique(), "documentos")
    print("por estado (pares):", rm.estado.value_counts().to_dict())
    cam = rm[rm.estado.str.startswith("texto_cambia")]
    print("fragmentos v1 con texto cambiado:", cam.frag_id_v1.nunique(), "-> fragmentos v2:", len(cam))
    print(cam[["frag_id_v1", "frag_id_v2", "len_v1", "len_v2", "palabras_v1", "palabras_v2", "hash_v1", "hash_v2", "solapamiento_v1", "solapamiento_v2", "similitud"]].to_string(index=False))
    print("muestra remapeada:", len(nueva), "filas; split v2:", nueva.frag_id.map(v2i.split).value_counts().to_dict())

    pil = pd.read_csv(origen / "inception_piloto" / "manifest_documentos.csv", encoding="utf-8-sig")
    rp = pil[["frag_id"]].rename(columns={"frag_id": "frag_id_v1"}).merge(rm, on="frag_id_v1", how="left")
    print("piloto:", len(pil), "fragmentos v1 ->", len(rp[rp.frag_id_v2.fillna('') != '']), "fragmentos v2;", rp.estado.value_counts().to_dict())
    print(rp[rp.estado.str.startswith("texto_cambia")][["frag_id_v1", "frag_id_v2", "solapamiento_v1", "solapamiento_v2", "similitud"]].to_string(index=False))
    d2dir = destino / "inception_piloto_v2"
    (d2dir / "documentos").mkdir(parents=True, exist_ok=True)
    salida = []
    for p in rp.itertuples():
        if not p.frag_id_v2 or pd.isna(p.frag_id_v2):
            continue
        x = v2i.loc[p.frag_id_v2]
        nm = nombre_documento(p.frag_id_v2)
        (d2dir / "documentos" / nm).write_text(x.t, encoding="utf-8")
        old = pil[pil.frag_id == p.frag_id_v1].iloc[0]
        salida.append({"frag_id": p.frag_id_v2, "nombre_documento": nm, "archivo": old.archivo, "pagina": x.pagina, "seccion": x.seccion,
                       "char_start": x.char_start, "char_end": x.char_end})
    pd.DataFrame(salida, columns=COLUMNAS_MANIFEST).to_csv(d2dir / "manifest_documentos.csv", index=False, encoding="utf-8-sig")
    rp.to_csv(d2dir / "remapeo_piloto.csv", index=False, encoding="utf-8-sig")
    (destino / "MANIFEST.json").write_text(json.dumps({
        "version": "v3_sobre_v2", "origen": str(origen), "origen_muestra_sha256": hashlib.sha256((origen / "muestra.parquet").read_bytes()).hexdigest(),
        "corpus": "data/interim_v2", "muestra_sha256": huella_m, "filas_muestra": len(nueva),
        "tabla_equivalencia_v1_v2": "remapeo_muestra_v3_a_v2.csv", "tabla_equivalencia_sha256": tabla,
        "manifest_piloto_sha256": hashlib.sha256((d2dir / "manifest_documentos.csv").read_bytes()).hexdigest(), "piloto_fragmentos": len(salida),
        "estados": rm.estado.value_counts().to_dict(), "alias_documentos": ALIAS,
        "criterio_texto_cambiado": f"reemplazo por los fragmentos v2 vecinos (ventana {VENTANA}) con >= {MIN_PALABRAS_SOLAPE} palabras en comun en tramos de >= {BLOQUE_MIN} consecutivas y cubren >= {FRACCION_V1:.0%} de las palabras de v1, o estan cubiertos >= {FRACCION_V2:.0%} por v1 con >= {PALABRAS_V2} palabras en comun (el mejor siempre entra)",
        "nota": "el texto de test esta en blanco en fragmentos.parquet; se reconstruye rebanando textos/<doc>.txt"}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("huella muestra:", huella_m, "| huella tabla de equivalencia:", tabla)


if __name__ == "__main__":
    main()
