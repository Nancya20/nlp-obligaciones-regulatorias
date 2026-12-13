"""Tablas, figura y cifras FINALES del artículo, generadas desde resultados_finales.json (salida de `python -m src.evaluacion.evaluacion_final`). Nunca se escribe una cifra a mano.

Uso:  python -X utf8 generar_tablas_finales.py --json RUTA/resultados_finales.json [--salida tablas_finales] [--tesis ARCHIVO ...]
  Escribe en la carpeta de salida: tab_generales.tex, tab_contrastes.tex, tab_post_corte.tex y tab_piloto.tex (conjuntos aparte, descriptivos, con su propio gold), fig_f1_brazos.png, cifras_finales.tex (macros) y MANIFEST_finales.json (SHA-256 de cada salida y del JSON).
  Verificación cruzada: cada cifra de las tablas se vuelve a leer del JSON, y con --tesis se comprueba que cada F1 formateado aparece literalmente en esos documentos de la tesis (los que falten se listan).
Si el JSON es SINTÉTICO (modo = SINTETICO...), todas las salidas llevan la marca de prueba y el script lo avisa: no son resultados del estudio.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from redondeo import hu  # noqa: E402  (redondeo half-up único)

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

NOMBRES = {"B1": "B1 (reglas)", "B2": "B2 (TF-IDF + SVM)", "Z-gpt": "Zero-shot GPT-5.5", "Z-claude": "Zero-shot Claude Opus 5", "F-gpt": "Few-shot GPT-5.5", "F-claude": "Few-shot Claude Opus 5",
           "R-gpt": "RAG GPT-5.5", "R-claude": "RAG Claude Opus 5", "E-robertalex": "RoBERTalex", "E-beto": "BETO"}


def n(x, d=3):
    return "n.c." if x is None else hu(x, d).replace(".", ",")


def miles(x):
    return f"{int(x):,}".replace(",", "\\,")


def ic(lo, hi):
    return "n.c." if lo is None or hi is None else f"[{n(lo)}; {n(hi)}]"


def fila(rs, clase):
    return next((r for r in rs or [] if r["clase"] == clase), None)


def celdas(b, r):
    es = fila(r["es_obligacion"], "si")
    tm = fila(r["tipo"], "macro-F1")
    return {"es": (es or {}).get("f1"), "es_ic": ic((es or {}).get("f1_lo"), (es or {}).get("f1_hi")), "tipo": (tm or {}).get("f1"), "tipo_ic": ic((tm or {}).get("f1_lo"), (tm or {}).get("f1_hi")),
            "sp": (r.get("sin_prediccion") or {}).get("tasa_sin_prediccion"), "costo": r.get("costo_usd")}


def tabla_brazos(brazos, con_costo):
    cab = "Sistema & F1 \\texttt{es\\_obligacion} [IC 95\\,\\%] & F1 macro tipo [IC 95\\,\\%] & Sin predicci\\'on" + (" & Costo (USD)" if con_costo else "") + " \\\\"
    cuerpo = []
    for b, r in brazos.items():
        c = celdas(b, r)
        sp = "n.c." if c["sp"] is None else n(100 * c["sp"], 1) + "\\,\\%"
        cuerpo.append(f"{NOMBRES.get(b, b)} & {n(c['es'])} {c['es_ic']} & {n(c['tipo'])} {c['tipo_ic']} & {sp}" + (f" & {n(c['costo'], 2)}" if con_costo else "") + " \\\\")
    return "\\begin{tabular}{l" + "c" * (4 if con_costo else 3) + "}\n\\toprule\n" + cab + "\n\\midrule\n" + "\n".join(cuerpo) + "\n\\bottomrule\n\\end{tabular}\n"


def signo(x, d=3):
    return ("$-$" if x < 0 else "$+$") + hu(abs(x), d).replace(".", ",")


CRITERIOS = {"completo": "completo", "tipo": "tipo", "extraccion": "extracci\\'on"}   # criterio evaluado por contraste (src.eval.comparacion; plan de an\'alisis)


def fila_contraste(c, extra=None):
    cid = c["id"].replace("_", "\_")
    rech = "s\\'i" if c["rechaza"] else "no"
    gana = NOMBRES.get(c["gana"], c["gana"] or "---")
    if extra is None:
        return f"{cid} & {c['n']} & {c['b_a_acierta_b_falla']}--{c['c_a_falla_b_acierta']} & {n(c['p'], 4)} & {n(c['p_holm'], 4)} & {rech} & {gana} \\\\"
    dmd = extra["diferencia_minima_detectable_alfa_005"]["diferencia"]
    dif = f"{signo(extra['diferencia'])} [{signo(extra['ic95_lo'])}; {signo(extra['ic95_hi'])}]"
    dec = "no" if not c["rechaza"] else f"s\\'i ({gana})"
    crit = CRITERIOS.get(c.get("criterio"), c.get("criterio", "---"))
    return f"{cid} & {crit} & {c['n']} & {c['b_a_acierta_b_falla']}--{c['c_a_falla_b_acierta']} & {dif} & {'n.d.' if dmd is None else n(dmd, 3)} & {n(c['p'], 4)} & {n(c['p_holm'], 4)} & {dec} \\\\"


def tabla_completo(c, e130=None):
    """Acierto «completo» por brazo (métrica descriptiva declarada, fuera de la familia de Holm) en la principal, las unánimes y el gold experto; `c` es completo_descriptivo.json."""
    def cel(x):
        return "n.c." if x is None else f"{n(x['completo'])} {ic(x['ic95_lo'], x['ic95_hi'])}"
    cols = ("principal", "sensibilidad_unanimes", "gold_experto")
    def c130(b):
        x = e130["evaluables"]["brazos"][b]["completo"]
        return f"{n(x['proporcion'])} {ic(x['ic95_lo'], x['ic95_hi'])}"
    cuerpo = [f"{NOMBRES.get(b, b)} & " + " & ".join(cel(c[k]["brazos"].get(b)) for k in cols) + (f" & {c130(b)}" if e130 else "") + " \\\\" for b in c["principal"]["brazos"]]
    return ("\\begin{tabular}{lcccc}\n\\toprule\nSistema & Principal [IC 95\\,\\%] & Un\\'animes [IC 95\\,\\%] & Gold experto [IC 95\\,\\%] & 130 evaluables [IC 95\\,\\%] \\\\\n\\midrule\n" if e130 else "\\begin{tabular}{lccc}\n\\toprule\nSistema & Principal [IC 95\\,\\%] & Un\\'animes [IC 95\\,\\%] & Gold experto [IC 95\\,\\%] \\\\\n\\midrule\n") + "\n".join(cuerpo) + "\n\\bottomrule\n\\end{tabular}\n"


def no_predice_destinatario(m: dict) -> bool:
    """Un sistema que no predice ningún destinatario tiene F1 macro 0 con IC [0; 0] (ninguna de las tres clases acierta nunca) y su Jaccard solo mide coincidencias de conjuntos vacíos: no se compara."""
    return m.get("f1") == 0 and m.get("f1_lo") == 0 and m.get("f1_hi") == 0


def tabla_destinatario(brazos):
    """Destinatario por brazo en la principal (descriptivo, sin umbral): F1 macro y Jaccard, cada uno con su IC 95 % por documento (tomado del JSON)."""
    cuerpo = []
    for b, r in brazos.items():
        m = fila(r["destinatario"]["f1"], "macro-F1") or {}
        j = next((s for s in r["destinatario"]["similitud"] if s["conjunto"] == "destinatarios" and s["metrica"] == "jaccard"), None) or {}
        if no_predice_destinatario(m):                       # el sistema no predice destinatario (F1 de las tres clases = 0, IC [0; 0]): «n.a.» y no 0,000
            cuerpo.append(f"{NOMBRES.get(b, b)} & n.a. & n.a. \\\\")
            continue
        cuerpo.append(f"{NOMBRES.get(b, b)} & {n(m.get('f1'))} {ic(m.get('f1_lo'), m.get('f1_hi'))} & {n(j.get('media'))} {ic(j.get('lo'), j.get('hi'))} \\\\")
    return "\\begin{tabular}{lcc}\n\\toprule\nSistema & F1 macro destinatario [IC 95\\,\\%] & Jaccard [IC 95\\,\\%] \\\\\n\\midrule\n" + "\n".join(cuerpo) + "\n\\bottomrule\n\\end{tabular}\n"


def tabla_sensibilidad(res, comp):
    """F1 de extracción en las tres referencias (principal, unánimes y adjudicación experta). El acierto completo está en `tab_completo` (una sola tabla, sin duplicados)."""
    refs = (("principal", res["brazos"]), ("unanimes", res["conjuntos_aparte"]["sensibilidad_unanimes"]["brazos"]), ("experto", res["conjuntos_aparte"]["gold_experto"]["brazos"]))
    ccomp = (comp["principal"], comp["sensibilidad_unanimes"], comp["gold_experto"])
    cuerpo = []
    for b in res["brazos"]:
        ext = [n(fila(v[b]["es_obligacion"], "si")["f1"]) for _, v in refs]
        cuerpo.append(f"{NOMBRES.get(b, b)} & " + " & ".join(ext) + " \\\\")
    cab = "Sistema & Principal & Un\\'animes & Experto \\\\"
    return "\\begin{tabular}{lccc}\n\\toprule\n" + cab + "\n\\midrule\n" + "\n".join(cuerpo) + "\n\\bottomrule\n\\end{tabular}\n"


def _flt(x):
    return None if x in (None, "") else float(x)


def _ic_f1(r):
    """Celda «F1 [IC 95 %]» de la clase «si» de es_obligacion de un brazo (del JSON de la puerta 3)."""
    e = fila(r["es_obligacion"], "si") or {}
    return f"{n(e.get('f1'))} {ic(e.get('f1_lo'), e.get('f1_hi'))}"


def tabla_sens_ic(res):
    """Segunda tabla de sensibilidad: F1 de extraccion con IC 95 % por documento en la principal, los unanimes y la adjudicacion experta (todo del JSON)."""
    refs = (res["brazos"], res["conjuntos_aparte"]["sensibilidad_unanimes"]["brazos"], res["conjuntos_aparte"]["gold_experto"]["brazos"])
    cuerpo = [f"{NOMBRES.get(b, b)} & " + " & ".join(_ic_f1(r[b]) for r in refs) + " \\\\" for b in res["brazos"]]
    cab = "Sistema & Principal [IC 95\\,\\%] & Un\\'animes [IC 95\\,\\%] & Gold experto [IC 95\\,\\%] \\\\"
    return "\\begin{tabular}{lccc}\n\\toprule\n" + cab + "\n\\midrule\n" + "\n".join(cuerpo) + "\n\\bottomrule\n\\end{tabular}\n"


def _pc(x):
    return "n.c." if x is None else n(x, 1) + "\\,\\%"


def tabla_errores_causas(a):
    """Tabla COMPLETA para la tesis: errores LEIDOS por codigo de causa y brazo (conteos de analisis_errores.json, sin texto), con los no leidos (fuera de la muestra), los compartidos, la causa G (la investigadora lee que el sistema
    acierta y el gold no) en compartidos y exclusivos y el gold discutible (si / no / dudoso). Un error compartido aparece en las columnas de R-gpt y de F-claude (la columna «LLM unicos» lo cuenta una vez)."""
    brazos = a["brazos"]
    pb, perfil = a["por_brazo"], a["perfil"]
    cuerpo = [f"{c} & " + " & ".join(str(pb[b]["causas"][c]) for b in brazos) + f" & {perfil['llm_causas'][c]} \\\\" for c in a["codigos"]]
    cuerpo.append("\\midrule")
    cuerpo.append("Errores en el archivo & " + " & ".join(str(pb[b]["errores"]) for b in brazos) + " & --- \\\\")
    cuerpo.append("No le\\'idos (fuera de la muestra) & " + " & ".join(str(pb[b]["no_leidas"]) for b in brazos) + " & --- \\\\")
    cuerpo.append("Le\\'idos & " + " & ".join(str(pb[b]["leidas"]) for b in brazos) + f" & {perfil['llm_errores_unicos_leidos']} \\\\")
    cuerpo.append("Compartidos (R-gpt y F-claude) & " + " & ".join(str(pb[b]["compartidos"]) if pb[b]["compartidos_pct"] is not None else "---" for b in brazos) + f" & {a['compartidos']['errores']} \\\\")
    cuerpo.append("Causa G: compartidos & " + " & ".join(str(pb[b]["causa_g"]["compartidos"]) if pb[b]["compartidos_pct"] is not None else "---" for b in brazos) + " & --- \\\\")
    cuerpo.append("Causa G: exclusivos & " + " & ".join(str(pb[b]["causa_g"]["exclusivos"]) if pb[b]["compartidos_pct"] is not None else "---" for b in brazos) + " & --- \\\\")
    for v, etiqueta in (("sí", "s\\'i"), ("no", "no"), ("dudoso", "dudoso")):
        cuerpo.append(f"Gold discutible: {etiqueta} & " + " & ".join(str(pb[b]["gold_discutible"][v]) for b in brazos) + f" & {perfil['llm_gold_discutible'][v]} \\\\")
    cab = "C\\'odigo de causa & " + " & ".join(NOMBRES.get(b, b) for b in brazos) + " & LLM (errores \\'unicos) \\\\"
    return "\\begin{tabular}{l" + "r" * (len(brazos) + 1) + "}\n\\toprule\n" + cab + "\n\\midrule\n" + "\n".join(cuerpo) + "\n\\bottomrule\n\\end{tabular}\n"


def tabla_errores_resumen(a):
    """Tabla del paper (subseccion A): la TAXONOMIA de causas con sus conteos por sistema (filas leidas; un error compartido cuenta en R-gpt y en F-claude) y, debajo, errores leidos, compartidos y gold discutible.
    Solo conteos del JSON del analisis; ningun identificador de fragmento (esos van a un anexo de la tesis)."""
    brazos, pb = a["brazos"], a["por_brazo"]
    cuerpo = [f"{c} & " + " & ".join(str(pb[b]["causas"][c]) for b in brazos) + f" & {sum(pb[b]['causas'][c] for b in brazos)} \\\\" for c in a["codigos"]]
    cuerpo.append("\\midrule")
    cuerpo.append("Errores le\\'idos & " + " & ".join(str(pb[b]["leidas"]) for b in brazos) + f" & {sum(pb[b]['leidas'] for b in brazos)} \\\\")
    cuerpo.append("Compartidos & " + " & ".join(str(pb[b]["compartidos"]) if pb[b]["compartidos_pct"] is not None else "---" for b in brazos) + f" & {sum(pb[b]['compartidos'] for b in brazos if pb[b]['compartidos_pct'] is not None)} \\\\")
    cuerpo.append("Gold discutible (s\\'i) & " + " & ".join(str(pb[b]["gold_discutible"]["sí"]) for b in brazos) + f" & {sum(pb[b]['gold_discutible']['sí'] for b in brazos)} \\\\")
    cab = "Causa & " + " & ".join(NOMBRES.get(b, b) for b in brazos) + " & Total \\\\"
    return "\\begin{tabular}{l" + "r" * (len(brazos) + 1) + "}\n\\toprule\n" + cab + "\n\\midrule\n" + "\n".join(cuerpo) + "\n\\bottomrule\n\\end{tabular}\n"



def tabla_errores_cruzada(a):
    """Tabla cruzada por sistema (tesis): errores del sistema en TODO el conjunto de referencia (total, FP, FN y confusion de tipo, de las etiquetas y las predicciones) frente a las revisiones LEIDAS y su conteo por codigo de causa.
    Los conteos por causa son de la muestra leida y NO son tasas comparables entre sistemas (se dice en la nota de la tabla)."""
    brazos = a["cruzada"]["por_brazo"]
    cols = a["brazos"]
    cuerpo = []
    for etiqueta, clave in (("Errores en el conjunto: total", "total"), ("Falsos positivos", "FP"), ("Falsos negativos", "FN"), ("Confusi\\'on de tipo", "CT")):
        cuerpo.append(f"{etiqueta} & " + " & ".join(str(brazos[b]["errores_en_el_conjunto"][clave]) for b in cols) + " \\\\")
    cuerpo.append("\\midrule")
    cuerpo.append("Revisiones le\\'idas & " + " & ".join(str(brazos[b]["revisiones_leidas"]) for b in cols) + " \\\\")
    for c in a["codigos"]:
        cuerpo.append(f"Causa {c} (en las le\\'idas) & " + " & ".join(str(brazos[b]["causas_en_las_leidas"][c]) for b in cols) + " \\\\")
    cab = "& " + " & ".join(NOMBRES.get(b, b) for b in cols) + " \\\\"
    return "\\begin{tabular}{l" + "r" * len(cols) + "}\n\\toprule\n" + cab + "\n\\midrule\n" + "\n".join(cuerpo) + "\n\\bottomrule\n\\end{tabular}\n"


def tabla_matriz_pr(matrices, pr):
    """Matrices de confusion y precision/recall en UNA tabla: por sistema, la matriz de extraccion (VP, FP, FN, VN; sin prediccion cuenta como «no»), la precision y el recall de la clase «si» y de cada tipo, y el F1 micro del tipo
    (TP, FP y FN sumados sobre los tres tipos, sin redondeos intermedios). Una fila final trae el soporte (n de cada clase en el conjunto de referencia). `matrices` es matrices_de_confusion.json y `pr` las filas de
    precision_recall_por_clase.csv (ambos de cierre_pendientes). Las matrices completas del tipo van en la tesis."""
    por = {(r["brazo"], r["eje"], r["clase"]): r for r in pr}
    cuerpo = []
    for b, m in matrices.items():
        e = m["es_obligacion"]
        celdas = [str(e.get("si|si", 0)), str(e.get("no|si", 0)), str(e.get("si|no", 0) + e.get("si|SIN_PREDICCION", 0)), str(e.get("no|no", 0))]
        tp = fp = fn = 0
        for eje, clase in (("es_obligacion", "si"), ("tipo", "mandato"), ("tipo", "prohibicion"), ("tipo", "habilitacion")):
            r = por[(b, eje, clase)]
            celdas += [n(_flt(r["precision"])), n(_flt(r["recall"]))]
            if eje == "tipo":
                tp, fp, fn = tp + int(r["tp"]), fp + int(r["fp"]), fn + int(r["fn"])
        micro = 2 * tp / (2 * tp + fp + fn)
        cuerpo.append(f"{NOMBRES.get(b, b)} & " + " & ".join(celdas) + f" & {n(micro)} \\\\")
    b0 = next(iter(matrices))
    sop = [int(por[(b0, e_, c_)]["soporte"]) for e_, c_ in (("es_obligacion", "si"), ("tipo", "mandato"), ("tipo", "prohibicion"), ("tipo", "habilitacion"))]
    fila_sop = ("Soporte ($n$ por clase) & \\multicolumn{4}{c}{---} & \\multicolumn{2}{c}{" + str(sop[0]) + "} & \\multicolumn{2}{c}{" + str(sop[1]) + "} & \\multicolumn{2}{c}{" + str(sop[2]) + "} & \\multicolumn{2}{c}{" + str(sop[3]) + "} & " + str(sum(sop[1:])) + " \\\\")
    cab1 = ("Sistema & \\multicolumn{4}{c}{Extracci\\'on (matriz)} & \\multicolumn{2}{c}{Extracci\\'on: s\\'i} & \\multicolumn{2}{c}{Mandato} & \\multicolumn{2}{c}{Prohibici\\'on} & \\multicolumn{2}{c}{Habilitaci\\'on} & Tipo \\\\")
    cab2 = " & VP & FP & FN & VN & P & R & P & R & P & R & P & R & F1 micro \\\\"
    return "\\begin{tabular}{lrrrrcccccccc c}\n\\toprule\n".replace("cccccccc c", "ccccccccc") + cab1 + "\n" + cab2 + "\n\\midrule\n" + "\n".join(cuerpo) + "\n\\midrule\n" + fila_sop + "\n\\bottomrule\n\\end{tabular}\n"


def tabla_costos(filas):
    """Costo y tiempo por brazo (costos_y_tiempos.csv de cierre_pendientes). Los brazos locales no tienen llamadas a API: los campos vacios salen como guion."""
    def v(x, d):
        return "---" if x in (None, "") else n(float(x), d)
    cuerpo = [f"{NOMBRES.get(r['brazo'], r['brazo'])} & {v(r['costo_usd'], 2)} & {v(r['tokens_entrada_medios'], 0)} & {v(r['tokens_salida_medios'], 0)} & {v(r['latencia_media_por_llamada_s'], 1)} & {v(r['tiempo_pared_s_por_fragmento'], 2)} \\\\" for r in filas]
    cab = "Sistema & Costo (USD) & Tokens de entrada & Tokens de salida & Latencia por llamada (s) & Tiempo por fragmento (s) \\\\"
    return "\\begin{tabular}{lccccc}\n\\toprule\n" + cab + "\n\\midrule\n" + "\n".join(cuerpo) + "\n\\bottomrule\n\\end{tabular}\n"


def tabla_costo_mil(costos, enc):
    """Escenario comun de 1 000 fragmentos con SOLO cifras ya registradas: entrenamiento (tiempo y pico de GPU de las corridas de los codificadores), inferencia (USD de API = 1 000 x costo registrado / fragmentos de la prueba;
    tiempo local por fragmento de B1 y B2 de costos_y_tiempos), infraestructura (la revision humana, no medida, va en el pie de la tabla). B1 y B2 no tienen entrenamiento medido de coste (B1 son reglas; B2 se entrena en segundos en CPU: no hay tiempo registrado aparte)."""
    def usd(b):
        c = costos[b]
        return n(1000 * c["costo_usd"] / c["n"], 2)
    def gib(prefijo):
        return n(max(c["gpu_pico_mib"] for c in enc["corridas"] if c["corrida"].startswith(prefijo)) / 1024, 1)
    rob = enc["por_modelo"]["robertalex"]["segundos_totales_media"]
    filas = [
        ("B1 (reglas)", "ninguno", "CPU; menos de 1 s" if 1000 * costos['B1']['tiempo_pared_s'] / costos['B1']['n'] < 1 else f"CPU; {n(1000 * costos['B1']['tiempo_pared_s'] / costos['B1']['n'], 0)} s", "CPU"),
        ("B2 (TF-IDF + SVM)", "sin tiempo aparte", f"CPU; {n(1000 * costos['B2']['tiempo_pared_s'] / costos['B2']['n'], 0)} s", "CPU"),
        ("RoBERTalex", f"{n(rob, 0)} s; GPU {gib('robertalex')} GiB", "CPU; sin tiempo", "GPU y CPU"),
        ("Zero-shot GPT-5.5", "ninguno", f"API: USD {usd('Z-gpt')}", "API"),
        ("Few-shot GPT-5.5", "ninguno", f"API: USD {usd('F-gpt')}", "API"),
        ("RAG con GPT-5.5", "ninguno", f"API: USD {usd('R-gpt')}", "API e \\'indice local"),
    ]
    # La revision humana (no medida en ningun sistema) no es columna: va en el pie de la tabla (main.tex), para que la tabla quepa sin \resizebox.
    cab = "Sistema & Entrenamiento & Inferencia, 1\\,000 fragm. & Infraestructura \\\\"
    return "\\begin{tabular}{llll}\n\\toprule\n" + cab + "\n\\midrule\n" + "\n".join(" & ".join(f) + " \\\\" for f in filas) + "\n\\bottomrule\n\\end{tabular}\n"


CORTOS = {"H1:R-gpt_vs_Z-gpt": "H1 RAG vs ZS (GPT)", "H1:R-claude_vs_Z-claude": "H1 RAG vs ZS (Claude)", "H1:E-robertalex_vs_Z-gpt": "H1 RoBERTalex vs ZS (GPT)",
          "H1:E-robertalex_vs_Z-claude": "H1 RoBERTalex vs ZS (Claude)", "H1:E-beto_vs_Z-gpt": "H1 BETO vs ZS (GPT)", "H1:E-beto_vs_Z-claude": "H1 BETO vs ZS (Claude)",
          "H2:mejorE_vs_mejorR_tipo": "H2 mejor E vs mejor R (tipo)", "H3:mejorR_vs_mejorE_extraccion": "H3 mejor R vs mejor E (extracci\\'on)",
          "MEJOR_E_vs_B2": "Mejor E vs B2", "MEJOR_R_vs_B2": "Mejor R vs B2"}
SOSTIENEN = ("se mantiene", "se refuerza")


def conclusion_sens(u, e, e134=None):
    """Conclusion de un contraste con UN solo criterio: LA DA SIEMPRE LA EVALUACION PRINCIPAL (prefijada) y la sensibilidad solo la califica. `u`: unanimes (80); `e`: gold experto en los adjudicados (54); `e134`: gold experto en los 134.
    Significativa en el principal: «Significativa; se mantiene en las tres referencias» si se mantiene o se refuerza en todos los analisis; «Significativa; sensible al gold» si en alguno se debilita, se invierte o no tiene sentido comparable.
    No significativa en el principal: «No significativa» si tampoco lo es en ningun analisis; si lo es con la etiqueta experta (en los 54 o en los 134): «No significativa; significativa solo con el gold experto (secundario)», y
    «, en sentido contrario» cuando gana el segundo sistema del contraste (p. ej. el zero-shot frente al codificador); si lo es solo en los unanimes: «...solo en los unanimes (secundario)»."""
    analisis = [x for x in (e, e134) if x is not None]
    if u["referencia"]["rechaza"]:
        return "Significativa; se mantiene en las tres referencias" if all(x["veredicto"] in SOSTIENEN for x in [u] + analisis) else "Significativa; sensible al gold"
    sig = [x for x in analisis if x["sensibilidad"]["rechaza"]]
    if sig:
        contrario = any(x["sensibilidad"].get("gana") is not None and x["sensibilidad"].get("gana") == x.get("b") for x in sig)
        return "No significativa; significativa solo con el gold experto (secundario" + ("; en sentido contrario" if contrario else "") + ")"
    if u["sensibilidad"]["rechaza"]:
        return "No significativa; significativa solo en los un\\'animes (secundario)"
    return "No significativa"


def tabla_sens_contrastes(sc):
    """Version COMPACTA para el paper (cabe en \textwidth sin escalar): contraste con etiqueta corta, p de Holm en el principal (* = significativo), etiqueta en los unanimes, etiqueta del experto en los adjudicados y
    conclusion. Sin los pares b-c ni el experto de los 134 (van a la tesis). `sc` es sensibilidad_contrastes.json."""
    cuerpo = []
    for u, e, e134 in zip(sc["sensibilidad_unanimes"], sc["gold_experto_en_adjudicados"], sc["gold_experto_134"]):
        assert u["id"] == e["id"] == e134["id"]
        sig = "*" if u["referencia"]["rechaza"] else ""
        cuerpo.append(f"{CORTOS[u['id']]} & {n(u['referencia']['p_holm'], 3)}{sig} & {u['veredicto']} & {e['veredicto']} & {e134['veredicto']} & {conclusion_sens(u, e, e134)} \\\\")
    c = ">{\\raggedright\\arraybackslash}p"
    cc = ">{\\centering\\arraybackslash}p"
    spec = f"{c}{{3.6cm}}{cc}{{1.4cm}}{c}{{2.2cm}}{c}{{2.2cm}}{c}{{2.2cm}}{c}{{3.8cm}}"
    cab = ("Contraste & $p$ de Holm\\newline (principal) & Etiqueta\\newline (un\\'animes, " + f"{sc['n_unanimes']}" + ") & Etiqueta (experto en los\\newline " + f"{sc['n_adjudicados']} adjudicados)" + " & Etiqueta (experto,\\newline " + f"{sc['n_gold_experto']})" + " & Conclusi\\'on \\\\")
    return "\\begingroup\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{" + spec + "}\n\\toprule\n" + cab + "\n\\midrule\n" + "\n".join(cuerpo) + "\n\\bottomrule\n\\end{tabular}\\endgroup\n"


def tabla_tiempos(t):
    """Tesis: latencia por fragmento (media y mediana), tiempo de pared por fragmento, intervalo mediano entre llamadas y el mayor hueco entre llamadas de cada sistema con modelos de lenguaje."""
    filas = []
    for b, v in t.items():
        filas.append(f"{NOMBRES.get(b, b)} & {n(v['latencia_media_por_fragmento_s'], 2)} & {n(v['latencia_mediana_por_fragmento_s'], 2)} & {n(v['tiempo_pared_s_por_fragmento'], 2)} & "
                     f"{n(v['intervalo_mediano_entre_llamadas_s'], 1)} & {n(v['hueco_mas_largo_entre_llamadas_s'], 0)} \\\\")
    cab = "Sistema & Latencia media (s) & Latencia mediana (s) & Pared por fragmento (s) & Intervalo mediano entre llamadas (s) & Mayor hueco (s) \\\\"
    return "\\begin{tabular}{lrrrrr}\n\\toprule\n" + cab + "\n\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n"


def tabla_revision_independiente(r):
    """Tesis: revision independiente de los 54 fragmentos no unanimes; acuerdo observado por eje, las cuatro coincidencias y el kappa de es_obligacion con su advertencia."""
    nombres = {"es_obligacion": r"\texttt{es\_obligacion}", "tipo": "Tipo", "destinatario": "Destinatario"}
    filas = []
    for eje, e in r["ejes"].items():
        p, x = e["acuerdo_observado_frente_al_gold_principal"], e["acuerdo_observado_frente_a_la_adjudicacion_experta"]
        filas.append(f"{nombres[eje]} & {e['n']} & {p['coinciden']} ({n(100 * p['coinciden'] / p['n'], 1)}\\,\\%) & {x['coinciden']} ({n(100 * x['coinciden'] / x['n'], 1)}\\,\\%) & {e['coincide_con_ambos']} & "
                     f"{e['coincide_solo_con_el_gold_principal']} & {e['coincide_solo_con_la_adjudicacion_experta']} & {e['coincide_con_ninguno']} \\\\")
    k = r["kappa_cohen_es_obligacion_solo_tesis"]
    filas.append(r"\midrule")
    filas.append(r"\multicolumn{8}{l}{$\kappa$ de Cohen en \texttt{es\_obligacion} (solo tesis; subconjunto seleccionado por el desacuerdo, no comparable con el $\kappa$ del conjunto completo): "
                 + f"{n(k['frente_al_gold_principal'], 3)} frente al gold principal y {n(k['frente_a_la_adjudicacion_experta'], 3)} frente a la adjudicaci" + r"\'on experta.} \\")
    return (r"\begin{tabular}{lrrrrrrr}" + "\n" + r"\toprule" + "\n" + r"Eje & $n$ & Con el gold principal & Con la adjudicaci\'on experta & Con ambos & Solo con el principal & Solo con la experta & Con ninguno \\" + "\n"
            + r"\midrule" + "\n" + "\n".join(filas) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--post-corte", type=Path, default=None, help="resultados_post_corte.json: agrega tab_post_corte.tex (descriptiva) y su huella al manifiesto")
    ap.add_argument("--completo", type=Path, default=None, help="completo_descriptivo.json: agrega tab_completo.tex y tab_destinatario.tex y su huella al manifiesto")
    ap.add_argument("--evaluables-130", type=Path, default=None, help="evaluables_130.json (agregados de los fragmentos evaluables en tipo, descriptivo): agrega la columna «130 evaluables» a tab_completo.tex")
    ap.add_argument("--sens-contrastes", type=Path, default=None, help="sensibilidad_contrastes.json: agrega tab_sens_contrastes.tex y su huella al manifiesto")
    ap.add_argument("--errores", type=Path, default=None, help="analisis_errores.json (cifras agregadas de la lectura de errores): agrega tab_errores_causas.tex (tesis) y tab_errores_resumen.tex (paper)")
    ap.add_argument("--cierre", type=Path, default=None, help="carpeta cierre_pendientes (matrices_de_confusion.json, precision_recall_por_clase.csv, costos_y_tiempos.csv): agrega tab_matriz_pr.tex y tab_costos.tex")
    ap.add_argument("--bloque-a", type=Path, default=None, help="analisis_tutor.json: agrega la diferencia con su IC por documento y la diferencia minima detectable a tab_contrastes.tex y tab_integral_tesis.tex")
    ap.add_argument("--fuga-tamano", type=Path, default=None, help="fuga_frente_a_tamano.json: agrega tab_fuga_tamano_tesis.tex (tesis)")
    ap.add_argument("--encoders-json", type=Path, default=None, help="encoders_vm_corridas_v1.json: con --cierre agrega tab_costo_mil.tex (escenario de 1 000 fragmentos)")
    ap.add_argument("--revision-independiente", type=Path, default=None, help="revision_independiente.json: agrega tab_revision_independiente_tesis.tex (tesis)")
    ap.add_argument("--tiempos", type=Path, default=None, help="diagnostico_tiempos.json: agrega tab_tiempos_tesis.tex (medianas de latencia y de intervalo por llamada; para la tesis)")
    ap.add_argument("--salida", type=Path, default=Path(__file__).resolve().parent / "tablas_finales")
    ap.add_argument("--tesis", type=Path, nargs="*", default=[])
    a = ap.parse_args(argv)
    res = json.loads(a.json.read_text(encoding="utf-8"))
    sintetico = str(res.get("modo", "")).startswith("SINTETICO")
    a.salida.mkdir(parents=True, exist_ok=True)
    marca = "% PRUEBA SINTETICA: no son resultados del estudio\n" if sintetico else ""
    (a.salida / "tab_generales.tex").write_text(marca + tabla_brazos(res["brazos"], True), encoding="utf-8")
    aparte = res.get("conjuntos_aparte") or {}
    for nombre, c in aparte.items():                  # conjuntos separados de la principal (post_corte, piloto): cada uno con su gold y descriptivo
        (a.salida / f"tab_{nombre}.tex").write_text(marca + tabla_brazos(c["brazos"], False), encoding="utf-8")
    ta = json.loads(a.bloque_a.read_text(encoding="utf-8")) if a.bloque_a else None
    extra = {x["id"]: x for x in ta["contrastes"]} if ta else {}
    filas = [fila_contraste(c, extra.get(c["id"])) if ta else fila_contraste(c) for c in res["contrastes"]]
    if ta:
        cab = "Contraste & Criterio & $n$ & $b$--$c$ & Dif. [IC 95\\,\\%] & DMS & $p$ & $p$ (Holm) & Decisi\\'on \\\\"
        cuerpo = "\\begin{tabular}{llrcccrrl}\n\\toprule\n" + cab + "\n\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n"
    else:
        cuerpo = "\\begin{tabular}{lrcrrcl}\n\\toprule\nContraste & $n$ & $b$--$c$ & $p$ & $p$ (Holm) & Rechaza & Gana \\\\\n\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n"
    (a.salida / "tab_contrastes.tex").write_text(marca + cuerpo, encoding="utf-8")
    if ta:
        ig = ta["integral"]
        fi = [f"{NOMBRES.get(b, b)} & {v['aciertos']} & {v['n']} & {n(v['proporcion'], 3)} [{n(v['ic95_lo'], 3)}; {n(v['ic95_hi'], 3)}] \\\\" for b, v in ig.items()]
        (a.salida / "tab_integral_tesis.tex").write_text(marca + "\\begin{tabular}{lrrr}\n\\toprule\nSistema & Aciertos & $n$ & Proporci\\'on [IC 95\\,\\%] \\\\\n\\midrule\n" + "\n".join(fi) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
        fm = [f"{nom} & {n(x['diferencia'], 3)} [{n(x['ic95_lo'], 3)}; {n(x['ic95_hi'], 3)}] & {'n.d.' if x['diferencia_minima_detectable_alfa_005']['diferencia'] is None else n(x['diferencia_minima_detectable_alfa_005']['diferencia'], 3)} & "
              f"{'n.d.' if x['diferencia_minima_detectable_alfa_holm_primer_paso']['diferencia'] is None else n(x['diferencia_minima_detectable_alfa_holm_primer_paso']['diferencia'], 3)} \\\\"
              for nom, x in ((x['id'].replace('_', '\\_'), x) for x in ta["contrastes"])]
        (a.salida / "tab_potencia_tesis.tex").write_text(marca + "\\begin{tabular}{lrrr}\n\\toprule\nContraste & Dif. [IC 95\\,\\%] & DMS ($\\alpha=0{,}05$, sin Holm) & DMS ($\\alpha=0{,}005$) \\\\\n\\midrule\n" + "\n".join(fm) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    if a.fuga_tamano:
        ft = json.loads(a.fuga_tamano.read_text(encoding="utf-8"))
        m, lec = ft["f1_macro_medio"], ft["lectura"]
        filas_ft = [("Por fragmento", n(m["fragmento"], 4)), ("Por documento, sin purga", n(m["documento"], 4)), (f"Por documento, con la purga real ({n(100 * ft['purga']['proporcion_descartada'], 1)}\\,\\% del entrenamiento)", n(m["purga_real"], 4)),
                    (f"Por documento, recorte aleatorio del mismo tama\\~no (media de {len(ft['semillas_recorte'])} semillas)", f"{n(lec['f1_recorte_aleatorio_media'], 4)} (rango {n(lec['f1_recorte_aleatorio_min'], 4)}--{n(lec['f1_recorte_aleatorio_max'], 4)})")]
        (a.salida / "tab_fuga_tamano_tesis.tex").write_text(marca + "\\begin{tabular}{lr}\n\\toprule\nValidaci\\'on cruzada (etiquetas heur\\'isticas, SVM con la configuraci\\'on de B2) & F1 macro \\\\\n\\midrule\n"
                                                              + "\n".join(f"{a_} & {b_} \\\\" for a_, b_ in filas_ft) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    if a.revision_independiente:
        (a.salida / "tab_revision_independiente_tesis.tex").write_text(marca + tabla_revision_independiente(json.loads(a.revision_independiente.read_text(encoding="utf-8"))), encoding="utf-8")
    comp = json.loads(a.completo.read_text(encoding="utf-8")) if a.completo else None
    if comp is not None:
        (a.salida / "tab_completo.tex").write_text(marca + tabla_completo(comp, json.loads(a.evaluables_130.read_text(encoding="utf-8")) if a.evaluables_130 else None), encoding="utf-8")
        (a.salida / "tab_destinatario.tex").write_text(marca + tabla_destinatario(res["brazos"]), encoding="utf-8")
        (a.salida / "tab_sensibilidad.tex").write_text(marca + tabla_sensibilidad(res, comp), encoding="utf-8")
    (a.salida / "tab_sens_ic.tex").write_text(marca + tabla_sens_ic(res), encoding="utf-8")
    if a.errores:
        err = json.loads(a.errores.read_text(encoding="utf-8"))
        (a.salida / "tab_errores_causas.tex").write_text(marca + tabla_errores_causas(err), encoding="utf-8")
        (a.salida / "tab_errores_resumen.tex").write_text(marca + tabla_errores_resumen(err), encoding="utf-8")
        if "cruzada" in err:
            (a.salida / "tab_errores_cruzada.tex").write_text(marca + tabla_errores_cruzada(err), encoding="utf-8")
    if a.cierre:
        import csv
        matrices = json.loads((a.cierre / "matrices_de_confusion.json").read_text(encoding="utf-8"))
        with open(a.cierre / "precision_recall_por_clase.csv", encoding="utf-8", newline="") as fh:
            pr = list(csv.DictReader(fh))
        with open(a.cierre / "costos_y_tiempos.csv", encoding="utf-8", newline="") as fh:
            costos = list(csv.DictReader(fh))
        (a.salida / "tab_matriz_pr.tex").write_text(marca + tabla_matriz_pr(matrices, pr), encoding="utf-8")
        (a.salida / "tab_costos.tex").write_text(marca + tabla_costos(costos), encoding="utf-8")
        if a.encoders_json:
            cj = json.loads((a.cierre / "costos_y_tiempos.json").read_text(encoding="utf-8"))
            (a.salida / "tab_costo_mil.tex").write_text(marca + tabla_costo_mil(cj, json.loads(a.encoders_json.read_text(encoding="utf-8"))), encoding="utf-8")
    if a.tiempos:
        (a.salida / "tab_tiempos_tesis.tex").write_text(marca + tabla_tiempos(json.loads(a.tiempos.read_text(encoding="utf-8"))), encoding="utf-8")
    sens = json.loads(a.sens_contrastes.read_text(encoding="utf-8")) if a.sens_contrastes else None
    if sens is not None:
        (a.salida / "tab_sens_contrastes.tex").write_text(marca + tabla_sens_contrastes(sens), encoding="utf-8")
    if a.post_corte:
        pcr = json.loads(a.post_corte.read_text(encoding="utf-8"))
        (a.salida / "tab_post_corte.tex").write_text(marca + tabla_brazos(pcr["brazos"], False), encoding="utf-8")
    pc = aparte.get("post_corte") or {}
    pil = aparte.get("piloto") or {}
    (a.salida / "cifras_finales.tex").write_text(marca + f"\\newcommand{{\\finalN}}{{{miles(res['n_fragmentos'])}}}\n\\newcommand{{\\finalDocs}}{{{res['n_documentos']}}}\n"
                                                 f"\\newcommand{{\\postCorteN}}{{{pc.get('n_fragmentos', 0)}}}\n\\newcommand{{\\postCorteDocs}}{{{pc.get('n_documentos', 0)}}}\n\\newcommand{{\\pilotoN}}{{{pil.get('n_fragmentos', 0)}}}\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bs = list(res["brazos"])
    cs = [celdas(b, res["brazos"][b]) for b in bs]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    x = range(len(bs))
    ax.bar([i - 0.2 for i in x], [c["es"] or 0 for c in cs], 0.4, label="F1 es_obligacion")
    ax.bar([i + 0.2 for i in x], [c["tipo"] or 0 for c in cs], 0.4, label="F1 macro tipo")
    ax.set_xticks(list(x))
    ax.set_xticklabels([NOMBRES.get(b, b).replace(" ", "\n", 1) for b in bs], fontsize=6, rotation=0)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    ax.set_title(("PRUEBA SINTÉTICA — " if sintetico else "") + "F1 por estrategia (gold final)", fontsize=8)
    fig.tight_layout()
    fig.savefig(a.salida / "fig_f1_brazos.png", dpi=200)
    man = {"json_fuente": hashlib.sha256(a.json.read_bytes()).hexdigest()}
    if a.post_corte:
        man["post_corte_fuente"] = hashlib.sha256(a.post_corte.read_bytes()).hexdigest()
    if a.cierre:
        for nombre in ("matrices_de_confusion.json", "precision_recall_por_clase.csv", "costos_y_tiempos.csv"):
            man[f"cierre_pendientes:{nombre}"] = hashlib.sha256((a.cierre / nombre).read_bytes()).hexdigest()
    if a.errores:
        man["analisis_errores_fuente"] = hashlib.sha256(a.errores.read_bytes()).hexdigest()
    if a.sens_contrastes:
        man["sensibilidad_contrastes_fuente"] = hashlib.sha256(a.sens_contrastes.read_bytes()).hexdigest()
    if a.evaluables_130:
        man["evaluables_130_fuente"] = hashlib.sha256(a.evaluables_130.read_bytes()).hexdigest()
    if a.completo:
        man["completo_descriptivo_fuente"] = hashlib.sha256(a.completo.read_bytes()).hexdigest()
    man.update({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(a.salida.glob("*")) if p.suffix in (".tex", ".png")})
    for k, h in man.items():
        assert re.fullmatch(r"[0-9a-f]{64}", h), k
    (a.salida / "MANIFEST_finales.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    # verificacion cruzada: cada F1 formateado de las tablas sale del JSON y, si se dan documentos de la tesis, aparece en ellos
    faltan = []
    textos = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in a.tesis}
    for b, r in res["brazos"].items():
        c = celdas(b, r)
        for k in ("es", "tipo"):
            esperado = n(c[k])
            assert esperado in (a.salida / "tab_generales.tex").read_text(encoding="utf-8"), (b, k)
            for nombre, t in textos.items():
                if esperado not in t:
                    faltan.append((nombre, NOMBRES.get(b, b), k, esperado))
    print(json.dumps({"salida": str(a.salida), "sintetico": sintetico, "cifras_verificadas_contra_json": len(res["brazos"]) * 2, "documentos_de_la_tesis": list(textos),
                      "cifras_que_no_aparecen_en_la_tesis": len(faltan)}, ensure_ascii=False))
    for f in faltan[:20]:
        print("  falta en", f)
    if sintetico:
        print("AVISO: el JSON es SINTETICO; ninguna salida es un resultado del estudio.", file=sys.stderr)
    return 1 if faltan else 0


if __name__ == "__main__":
    sys.exit(main())
