"""Subconjunto anti-contaminación (sección 3.7 del plan): fragmentos `telecom` publicados DESPUÉS del cutoff más
tardío de la lista de LLM aprobada + el margen (`anti_contaminacion.margen_meses`, 3 meses), deduplicados contra
TODO lo anterior a esa fecha. Es una fecha independiente de T2 — se calcula igual aunque T1/T2 no estén fijados.

Si el subconjunto resultante tiene menos de `anti_contaminacion.minimo_fragmentos` (50), pasa a análisis secundario
y el control principal de contaminación es la prueba de perturbación (`src/eval/perturbacion.py`), preparada para
ese caso.

Reutiliza `contar_test_periodo()` de `src/run_fase1.py` pasándole la fecha de corte como si fuera "T2": la función
ya deduplica contra todo lo anterior a esa fecha, que es exactamente lo que pide esta sección — no hace falta
duplicar esa lógica.

Uso:  python -m src.analysis.subconjunto_anticontaminacion
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..config import cargar
from ..run_fase1 import contar_test_periodo


def fecha_gobernante(cfg: dict, modelos: list[str] | None = None) -> tuple[pd.Timestamp, dict]:
    """Cutoff más tardío entre `modelos` (por defecto, todos los de `anti_contaminacion.propuestos_llm` que tengan
    cutoff declarado o estimado) + `margen_meses`. Devuelve (fecha, {modelo: cutoff usado})."""
    ac = cfg["anti_contaminacion"]
    props = {p["nombre"]: p for p in ac["propuestos_llm"]}
    nombres = modelos if modelos else list(props)
    cutoffs = {}
    for n in nombres:
        p = props[n]
        c = p.get("cutoff") or p.get("lanzamiento")
        if c:
            cutoffs[n] = c
    if not cutoffs:
        raise ValueError("ningún modelo de la lista tiene cutoff ni lanzamiento declarado")
    mas_tardio = max(cutoffs.values())
    fecha = pd.Timestamp(mas_tardio) + pd.DateOffset(months=int(ac["margen_meses"]))
    return fecha, cutoffs


def calcular(cfg: dict, cand: pd.DataFrame, tel_docs: pd.DataFrame, modelos: list[str] | None = None) -> dict:
    fecha, cutoffs = fecha_gobernante(cfg, modelos)
    minimo = int(cfg["anti_contaminacion"]["minimo_fragmentos"])
    res = contar_test_periodo(cand, tel_docs, fecha, True, "completa", solo_normativo=True)
    res["fecha_gobernante"] = str(fecha.date())
    res["cutoffs_usados"] = cutoffs
    res["minimo_fragmentos"] = minimo
    res["n"] = res["frag_restantes"]
    res["control_principal"] = "n >= minimo: subconjunto anti-contaminación" if res["n"] >= minimo else "n < minimo: prueba de perturbación (control principal), subconjunto como análisis secundario"
    return res


def main() -> None:
    cfg = cargar()
    raiz: Path = cfg["_raiz"]
    interim = raiz / "data" / "interim"
    docs = pd.read_parquet(interim / "inventario_docs.parquet")
    frags = pd.read_parquet(interim / "fragmentos.parquet")
    cand = frags[frags.candidato].copy()
    tel_docs = docs[docs.procesado & docs.doc_id.notna() & docs.excluido_motivo.isna() & (docs.dominio == "telecom")]

    # C1-C4 usan GPT-5.5 y Claude Opus 5 (decisión de la autora, 2026-09-21): Salamandra NO entra aquí (condicional
    # al asesor, no es parte de C1-C4); si se aprobara luego, se recalcula pasando también su nombre.
    c1_c4 = calcular(cfg, cand, tel_docs, modelos=["GPT-5.5 (OpenAI)", "Claude Opus 5 (Anthropic)"])
    solo_gpt = calcular(cfg, cand, tel_docs, modelos=["GPT-5.5 (OpenAI)"])

    rep = raiz / "reports"
    rep.mkdir(exist_ok=True)
    L = ["# Subconjunto anti-contaminación (sección 3.7 del plan)\n",
         "**PROVISIONAL**: depende de qué lista de LLM apruebe la autora (`docs/decisiones/lista_llm.md`); T1/T2 no "
         "intervienen en este cálculo (es una fecha independiente).\n"]
    for etiqueta, r in (("C1-C4: GPT-5.5 + Claude Opus 5", c1_c4), ("Solo GPT-5.5 (referencia, si Claude Opus 5 no entrara)", solo_gpt)):
        L.append(f"## {etiqueta}\n")
        L.append(f"Cutoffs usados: {r['cutoffs_usados']} · margen: {cfg['anti_contaminacion']['margen_meses']} meses · "
                 f"**fecha gobernante: {r['fecha_gobernante']}**\n")
        L.append(f"- Documentos en el periodo: {r['docs_en_periodo']} (con fragmentos restantes: {r['docs_con_fragmentos_restantes']})\n"
                 f"- Fragmentos candidatos antes de deduplicar: {r['frag_candidatos_antes_dedup']}\n"
                 f"- Descartados por casi-duplicado (texto previo a la fecha / dominio general / sin fecha / dentro del propio subconjunto): "
                 f"{r['casi_dup_de_texto_previo_a_T2']} / {r['casi_dup_de_texto_general']} / {r['casi_dup_de_texto_sin_fecha']} / {r['dup_internos_del_periodo']}\n"
                 f"- **n = {r['n']}** (mínimo exigido: {r['minimo_fragmentos']}) → **{r['control_principal']}**\n"
                 f"- De ellos, leídos por OCR: {r['restantes_ocr']} (en {r['docs_restantes_ocr']} documentos)\n")
    (rep / "subconjunto_anticontaminacion.md").write_text("\n".join(L), encoding="utf-8")
    (rep / "subconjunto_anticontaminacion.json").write_text(json.dumps({"c1_c4": c1_c4, "solo_gpt": solo_gpt}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"C1-C4: n={c1_c4['n']} (fecha gobernante {c1_c4['fecha_gobernante']}) · solo GPT-5.5: n={solo_gpt['n']} (fecha {solo_gpt['fecha_gobernante']})")
    print("reports/subconjunto_anticontaminacion.md")


if __name__ == "__main__":
    main()
