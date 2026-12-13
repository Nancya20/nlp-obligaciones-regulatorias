"""Macros de las cifras de resultados y discusión del paper, generadas desde las fuentes originales; nunca se escribe una cifra a mano en `main.tex`.

Uso:  python -X utf8 generar_valores_resultados.py --json RUTA/resultados_finales.json --completo RUTA/completo_descriptivo.json [--post-corte RUTA/resultados_post_corte.json] [--salida tablas_finales]
Escribe `valores_resultados.tex`, que define `\\val{clave}` (por ejemplo `\\val{ext:R-gpt}`, `\\val{com:F-claude}`, `\\val{ext-u:Z-gpt}`, `\\val{c:h3:p}`) y agrega su SHA-256 y el de las fuentes a `MANIFEST_valores_resultados.json`.
Cifras que NO salen de un JSON (acuerdo del gold, validación experta, diagnóstico de los codificadores) están en HECHOS_DOCUMENTADOS, con la cadena literal que `verificar_hechos.py` busca en su documento fuente.
Con `--post-corte` agrega las cifras descriptivas del subconjunto posterior al corte (`pc:...`).
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from redondeo import hu  # noqa: E402  (redondeo half-up único)

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from etiquetas_impresion import abreviada, imprimir  # noqa: E402

BRAZOS = ["B1", "B2", "Z-gpt", "Z-claude", "F-gpt", "F-claude", "R-gpt", "R-claude", "E-robertalex", "E-beto"]
LLM = [b for b in BRAZOS if b[0] in "ZFR"]
BASE = [b for b in BRAZOS if b[0] in "BE"]
CONTRASTES = {"H1:R-gpt_vs_Z-gpt": "h1gpt", "H1:R-claude_vs_Z-claude": "h1claude", "H1:E-robertalex_vs_Z-gpt": "h1e", "H2:mejorE_vs_mejorR_tipo": "h2",
              "H3:mejorR_vs_mejorE_extraccion": "h3", "MEJOR_E_vs_B2": "e2b", "MEJOR_R_vs_B2": "r2b"}

# Cifras documentadas (no están en ningún JSON de resultados): valor y documento fuente en docs/bitacora (verificar_hechos.py busca la cadena literal).
HECHOS_DOCUMENTADOS = {
    "gold:k-es": "0,556", "gold:k-es-lo": "0,390", "gold:k-es-hi": "0,693", "gold:k-tipo": "0,788", "gold:k-tipo-lo": "0,683", "gold:k-tipo-hi": "0,898", "gold:n-tipo": "63",
    "gold:alfa-dest": "0,424", "gold:n-alfa": "55", "gold:cohen-min": "0,263", "gold:cohen-max": "0,829", "gold:obs-es": "0,784", "gold:obs-tipo": "0,873",
    "gold:n-unanimes": "80", "gold:pct-unanimes": "59,7", "gold:n-no-unanimes": "54", "gold:n-sin-tipo": "4",
    "exp:coinc-es": "31", "exp:n-es": "54", "exp:pct-es": "57,4", "exp:coinc-tipo": "10", "exp:n-tipo": "15", "exp:pct-tipo": "66,7", "exp:coinc-total": "111", "exp:pct-total": "82,8",
    "pc:lote": "31", "pc:dup": "0", "pc:excl-es": "5", "pc:sin-tipo": "6", "pc:sin-dest": "4",
    "rag:n-indice": r"180\,148", "rag:docs-indice": "249", "rag:rec": "390", "rag:huella": "47c985be20cea3dc",
    "enc:inf-local": "609", "enc:coinc-beto": "99,2", "enc:coinc-robertalex": "99,5", "enc:dif-tipo-b1": "2",
}


def c(x, d=3):
    return "n.c." if x is None else hu(x, d).replace(".", ",")


def fila(rs, clase):
    return next((r for r in rs or [] if r["clase"] == clase), None)


def por_brazo(brazos):
    out = {}
    for b, v in brazos.items():
        es, ti, de = fila(v["es_obligacion"], "si"), fila(v["tipo"], "macro-F1"), fila(v["destinatario"]["f1"], "macro-F1")
        ja = next((s for s in v["destinatario"]["similitud"] if s["conjunto"] == "destinatarios" and s["metrica"] == "jaccard"), None)
        out[b] = {"ext": es["f1"], "tipo": ti["f1"], "dest": de["f1"] if de else None, "jac": ja["media"] if ja else None, "sinp": v["sin_prediccion"]["n_sin_prediccion"], "costo": v.get("costo_usd")}
    return out


def rango(vals, d=3):
    xs = [x for x in vals if x is not None]
    return c(min(xs), d), c(max(xs), d)


def causas_sin_prediccion(carpeta):
    """(causas distintas de los SIN_PREDICCION, versiones exactas devueltas por la API por modelo) leídas de las predicciones guardadas de los brazos con modelos de lenguaje (salidas del modelo, sin texto ni etiquetas del gold)."""
    causas, versiones = set(), {}
    for b in LLM:
        for linea in (Path(carpeta) / f"{b}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(linea)
            versiones.setdefault(b.split("-")[1], set()).add(r["modelo_exacto"])
            if r["prediccion"] == "SIN_PREDICCION":
                causas.add(r["motivo_sin_prediccion"])
    return causas, versiones


def todo_no(carpeta, brazos):
    """True si cada brazo predijo «no» en todos los fragmentos de su archivo (predicciones guardadas; sin texto ni etiquetas del gold)."""
    for b in brazos:
        for linea in (Path(carpeta) / f"{b}.jsonl").read_text(encoding="utf-8").splitlines():
            p = json.loads(linea)["prediccion"]
            if (p.get("es_obligacion") if isinstance(p, dict) else p) != "no":
                return False
    return True


def eda_macros(e):
    """Macros del análisis exploratorio del gold (solo conteos; salida de `cierre_pendientes`)."""
    V = {"eda:n": str(e["n_fragmentos"]), "eda:docs": str(e["n_documentos"]), "eda:si": str(e["es_obligacion"].get("si", 0)), "eda:no": str(e["es_obligacion"].get("no", 0)),
         "eda:pct-si": c(100 * e["es_obligacion"].get("si", 0) / e["n_fragmentos"], 1), "eda:si-sin-tipo": str(e["si_sin_tipo"]), "eda:varios": str(e["fragmentos_con_varios_tipos"]),
         "eda:doc-min": str(e["fragmentos_por_documento"]["min"]), "eda:doc-med": c(e["fragmentos_por_documento"]["mediana"], 1).replace(",0", ""), "eda:doc-max": str(e["fragmentos_por_documento"]["max"])}
    V["eda:con-tipo"] = str(e["es_obligacion"].get("si", 0) - e["si_sin_tipo"])             # obligaciones con al menos un tipo con mayoría
    V["eda:pares"] = str(sum(e["fragmentos_por_tipo"].values()))                           # pares (fragmento, tipo): un fragmento con dos tipos aporta dos
    for k, v in e["fragmentos_por_tipo"].items():
        V[f"eda:tipo:{k}"] = str(v)
    for k, v in e["pares_por_destinatario"].items():
        V[f"eda:dest:{k}"] = str(v)
    for k, v in e["pares_tipo_x_destinatario"].items():
        V["eda:x:" + k.replace("|", ":")] = str(v)
    return V


def tabla_eda(e) -> str:
    """Composicion del conjunto de referencia: pares (tipo, destinatario) por tipo. Las etiquetas salen del mapa de impresion (con tilde); los encabezados de destinatario van abreviados y la tabla usa
    \tabcolsep de 3 pt para caber en una columna del articulo."""
    tipos = sorted(e["fragmentos_por_tipo"])
    dests = sorted(e["pares_por_destinatario"])
    filas = []
    for t_ in tipos:
        celdas = [str(e["pares_tipo_x_destinatario"].get(f"{t_}|{d}", 0)) for d in dests]
        filas.append(f"{imprimir(t_)} & {e['fragmentos_por_tipo'][t_]} & " + " & ".join(celdas) + " \\\\")
    cab = "Tipo & Pares & " + " & ".join(abreviada(d) for d in dests) + " \\\\"
    return ("\\begingroup\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{l" + "r" * (len(dests) + 1) + "}\n\\toprule\n" + cab + "\n\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\\endgroup\n")


def generar(res, comp, pc=None, predicciones=None, pred_pc=None, eda=None):
    V = {}
    if eda is not None:
        V.update(eda_macros(eda))
    if predicciones is not None:
        causas, versiones = causas_sin_prediccion(predicciones)
        V["sinp:una-causa"] = "si" if len(causas) == 1 else "no"
        V["sinp:causa"] = next(iter(causas)) if len(causas) == 1 else "; ".join(sorted(causas))
        for modelo, vs in versiones.items():
            V[f"api:{modelo}"] = "; ".join(sorted(vs))

    def conjunto(sufijo, brazos, completo):
        m = por_brazo(brazos)
        for b in BRAZOS:
            for k in ("ext", "tipo", "dest", "jac"):
                V[f"{k}{sufijo}:{b}"] = c(m[b][k])
            V[f"sinp{sufijo}:{b}"] = str(m[b]["sinp"])
            if completo is not None:
                x = completo["brazos"][b]
                V[f"com{sufijo}:{b}"] = c(100 * x["completo"], 1)
                V[f"comn{sufijo}:{b}"] = str(x["aciertos"])
        for nombre, grupo in (("llm", LLM), ("base", BASE)):
            for k in ("ext", "tipo", "dest"):
                V[f"{k}{sufijo}:{nombre}-min"], V[f"{k}{sufijo}:{nombre}-max"] = rango([m[b][k] for b in grupo])
            if completo is not None:
                V[f"com{sufijo}:{nombre}-min"], V[f"com{sufijo}:{nombre}-max"] = rango([100 * completo["brazos"][b]["completo"] for b in grupo], 1)
        return m
    mp = conjunto("", res["brazos"], comp["principal"])
    mu = conjunto("-u", res["conjuntos_aparte"]["sensibilidad_unanimes"]["brazos"], comp["sensibilidad_unanimes"])
    conjunto("-e", res["conjuntos_aparte"]["gold_experto"]["brazos"], comp["gold_experto"])
    V["n:frag"], V["n:docs"] = str(res["n_fragmentos"]), str(res["n_documentos"])
    V.update(macros_orden(res, comp))
    V["n:u"], V["n:e"] = str(res["conjuntos_aparte"]["sensibilidad_unanimes"]["n_fragmentos"]), str(res["conjuntos_aparte"]["gold_experto"]["n_fragmentos"])
    V["n:docs-u"] = str(res["conjuntos_aparte"]["sensibilidad_unanimes"]["n_documentos"])
    # el sistema con más aciertos «completo» en cada referencia
    for suf, conj in (("", comp["principal"]), ("-u", comp["sensibilidad_unanimes"]), ("-e", comp["gold_experto"])):
        mejor = max(BRAZOS, key=lambda b: conj["brazos"][b]["aciertos"])
        V[f"com{suf}:mejor"] = mejor
    # contrastes
    for x in res["contrastes"]:
        k = CONTRASTES.get(x["id"])
        if k:
            V.update({f"c:{k}:n": str(x["n"]), f"c:{k}:b": str(x["b_a_acierta_b_falla"]), f"c:{k}:c": str(x["c_a_falla_b_acierta"]), f"c:{k}:p": c(x["p"], 4), f"c:{k}:ph": c(x["p_holm"], 4), f"c:{k}:p3": c(x["p"], 3), f"c:{k}:ph3": c(x["p_holm"], 3),
                      f"c:{k}:rechaza": "sí" if x["rechaza"] else "no"})
    V["c:h1e:ph-max"] = c(max(x["p_holm"] for x in res["contrastes"] if x["id"].startswith("H1:E-")), 3)
    # costo
    gpt = sum(res["brazos"][b]["costo_usd"] or 0 for b in LLM if b.endswith("gpt"))
    cla = sum(res["brazos"][b]["costo_usd"] or 0 for b in LLM if b.endswith("claude"))
    for b in LLM:
        V[f"costo:{b}"] = c(res["brazos"][b]["costo_usd"] or 0, 2)
    V["costo:total"], V["costo:gpt"], V["costo:claude"] = c(gpt + cla, 2), c(gpt, 2), c(cla, 2)
    porfrag = [(res["brazos"][b]["costo_usd"] or 0) / res["n_fragmentos"] for b in LLM]
    V["costo:frag-min"], V["costo:frag-max"] = c(min(porfrag), 3), c(max(porfrag), 3)
    V["costo:mil-min"], V["costo:mil-max"] = c(1000 * min(porfrag), 1), c(1000 * max(porfrag), 1)
    V["sinp:total-z-gpt"] = V["sinp:Z-gpt"]
    for k, v in HECHOS_DOCUMENTADOS.items():
        V[k] = v
    assert int(V["gold:n-unanimes"]) + int(V["exp:coinc-es"]) == int(V["exp:coinc-total"]) and c(100 * int(V["exp:coinc-total"]) / res["n_fragmentos"], 1) == V["exp:pct-total"], "111 de 134 no es 80 + 31"
    V["n:tipo-f1"] = str(int(fila(res["brazos"]["B1"]["tipo"], "macro-F1")["soporte"]))
    if pc is not None:
        V["pc:n"], V["pc:docs"] = str(pc["n_fragmentos"]), str(pc["n_documentos"])
        m = por_brazo(pc["brazos"])
        for b in BRAZOS:
            for k in ("ext", "tipo", "dest", "jac"):
                V[f"pc-{k}:{b}"] = c(m[b][k])
            V[f"pc-sinp:{b}"] = str(m[b]["sinp"])
        for k in ("ext", "tipo", "dest"):
            V[f"pc-{k}:llm-min"], V[f"pc-{k}:llm-max"] = rango([m[b][k] for b in LLM])
        if pred_pc is not None:
            V["pc:base-todo-no"] = "si" if todo_no(pred_pc, BASE) else "no"
    return V


def macros_camino(d):
    """Cobertura de patrones deonticos de B1 y reproduccion del camino, desde `diagnostico_camino_postcorte.json` (ninguna cifra a mano): fragmentos con al menos un patron en el post-corte, la principal y el entrenamiento."""
    V = {}
    for clave, nombre in (("postcorte_31", "pc"), ("principal_134", "pr"), ("train_200", "tr")):
        b = d["b1"][clave]
        V[f"pc:cob-{nombre}-n"] = str(b["n"])
        V[f"pc:cob-{nombre}-con"] = str(b["n"] - b["fragmentos_por_numero_de_patrones"].get("0", 0))
    i2 = d["intercambio_2_postcorte_por_el_camino_de_la_principal"]
    i1 = d["intercambio_1_principal_por_el_camino_del_postcorte"]
    V["pc:locales-si"] = str(sum(v["si_ahora"] for v in i2.values()))
    V["pc:camino-reproduce"] = "si" if all(v["acuerdo_pct"] == 100.0 for v in list(i1.values()) + list(i2.values())) else "no"
    return V


SENS_CLAVES = {"sensibilidad_unanimes": "un", "principal_en_adjudicados": "p54", "gold_experto_en_adjudicados": "e54", "gold_experto_134": "e134"}
SENS_ETIQUETAS = {"se mantiene": "mantiene", "se debilita": "debilita", "se invierte": "invierte", "se refuerza": "refuerza", "sin sentido comparable": "sin-sentido"}


def macros_sens(d):
    """Sensibilidad de los contrastes (`sensibilidad_contrastes.json`): n por subconjunto, cuantos contrastes caen en cada etiqueta y, de los contrastes citados en el texto, su p de Holm y su etiqueta. Ninguna cifra a mano."""
    V = {"sc:n-principal": str(d["n_principal"]), "sc:n-un": str(d["n_unanimes"]), "sc:n-adj": str(d["n_adjudicados"]), "sc:n-doc-adj": str(d["n_documentos"]["adjudicados"])}
    for conj, clave in SENS_CLAVES.items():
        for etiqueta, slug in SENS_ETIQUETAS.items():
            V[f"sc:{clave}:{slug}"] = str(sum(1 for f in d[conj] if f["veredicto"] == etiqueta))
        for f in d[conj]:
            k = CONTRASTES.get(f["id"])
            if k:
                V[f"sc:{clave}:{k}:ph"] = c(f["sensibilidad"]["p_holm"], 3)
                V[f"sc:{clave}:{k}:rechaza"] = "sí" if f["sensibilidad"]["rechaza"] else "no"
                V[f"sc:{clave}:{k}:etiqueta"] = SENS_ETIQUETAS[f["veredicto"]]
        e = [f["sensibilidad"]["p_holm"] for f in d[conj] if f["id"].startswith("H1:E-")]
        V[f"sc:{clave}:h1e:ph-min"], V[f"sc:{clave}:h1e:ph-max"] = c(min(e), 3), c(max(e), 3)
    return V


def macros_minoria(d):
    """Veces que el adjudicador quedo en minoria por eje (`minoria_del_adjudicador.json`, de la integracion del gold): ninguna cifra a mano."""
    e = d["por_eje"]
    return {"min:es": str(e["es_obligacion"]["en_minoria"]), "min:es-n": str(e["es_obligacion"]["fragmentos"]),
            "min:tipo": str(e["tipo"]["en_minoria"]), "min:tipo-n": str(e["tipo"]["fragmentos_con_si"]),
            "min:dest": str(e["destinatario"]["en_minoria"]), "min:dest-n": str(e["destinatario"]["fragmentos_con_si"])}


def _p1(x):
    return "n.c." if x is None else c(x, 1)


GD_SLUG = {"sí": "si", "no": "no", "dudoso": "dud"}


def macros_errores(a):
    """Cifras agregadas de la lectura de errores (`analisis_errores.json`, sin texto) para la subseccion A del paper: errores por brazo, leidos y no leidos, con causa, compartidos, gold discutible (si / no / dudoso),
    causa G (la investigadora lee que el sistema acierta y el gold no) por brazo y en compartidos frente a exclusivos, y conteos por codigo de causa. Los porcentajes son sobre las filas LEIDAS. Ninguna cifra a mano."""
    V = {}
    for b, x in a["por_brazo"].items():
        V[f"err:n:{b}"], V[f"err:leidas:{b}"], V[f"err:noleidas:{b}"] = str(x["errores"]), str(x["leidas"]), str(x["no_leidas"])
        V[f"err:causa:{b}"], V[f"err:comp:{b}"], V[f"err:excl:{b}"] = str(x["con_causa"]), str(x["compartidos"]), str(x["exclusivos"])
        V[f"err:comp-pct:{b}"] = _p1(x["compartidos_pct"])
        for v, slug in GD_SLUG.items():
            V[f"err:g-{slug}:{b}"], V[f"err:g-{slug}-pct:{b}"] = str(x["gold_discutible"][v]), _p1(x["gold_discutible_pct_de_las_leidas"][v])
        V[f"err:gcausa:{b}"], V[f"err:gcausa-comp:{b}"], V[f"err:gcausa-excl:{b}"] = str(x["causa_g"]["total"]), str(x["causa_g"]["compartidos"]), str(x["causa_g"]["exclusivos"])
        for cod, k in x["causas"].items():
            V[f"err:cod:{cod}:{b}"] = str(k)
    V["err:leidas-total"] = str(sum(x["leidas"] for x in a["por_brazo"].values()))
    tot = {cod: sum(x["causas"][cod] for x in a["por_brazo"].values()) for cod in a["codigos"]}
    for cod, k in tot.items():
        V[f"err:cod-tot:{cod}"] = str(k)
    for pref in ("CT", "FP", "FN"):
        V[f"err:{pref.lower()}-total"] = str(sum(k for cod, k in tot.items() if cod.startswith(pref)))
    d = a["distintos"]
    V["err:revisiones"], V["err:distintos"] = str(d["revisiones"]), str(d["errores_distintos"])
    V["err:g-revisiones"], V["err:g-fragmentos"] = str(d["causa_g_revisiones"]), str(d["causa_g_fragmentos_distintos"])
    if "cruzada" in a:
        for b, x in a["cruzada"]["por_brazo"].items():
            t = x["errores_en_el_conjunto"]
            V[f"err:tot134:{b}"], V[f"err:fp134:{b}"], V[f"err:fn134:{b}"], V[f"err:ct134:{b}"] = str(t["total"]), str(t["FP"]), str(t["FN"]), str(t["CT"])
    if "ct2_llm" in a:
        c = a["ct2_llm"]
        V["err:ct2-filas"], V["err:ct2-fragmentos"] = str(c["filas"]), str(c["fragmentos_distintos"])
        V["err:ct2-evid2"], V["err:ct2-pares-pred2"], V["err:ct2-tipos-pred2"] = str(c["evidencia_2_o_mas"]), str(c["pares_pred_2_o_mas"]), str(c["tipos_pred_2_o_mas"])
        V["err:ct2-pares-gold2"], V["err:ct2-tipos-gold2"], V["err:ct2-gold-1par"] = str(c["pares_gold_2_o_mas"]), str(c["tipos_gold_2_o_mas"]), str(c["gold_con_un_solo_par"])
        for k, v in c["pares_gold_distribucion"].items():
            V[f"err:ct2-gold-pares:{k}"] = str(v)
    for v, slug in GD_SLUG.items():                                       # gold_discutible sobre las revisiones (suma de los sistemas)
        V[f"err:gd-{slug}-total"] = str(sum(x["gold_discutible"][v] for x in a["por_brazo"].values()))
    if "composicion" in a:
        c = a["composicion"]
        V["err:claves"] = str(c["claves"])
        for k, v in c["claves_por_numero_de_sistemas"].items():
            V[f"err:claves-en:{k}"] = str(v)
        V["err:llm-claves-comp"], V["err:llm-comp-igual"], V["err:llm-comp-dist"] = str(c["llm_claves_compartidas"]), str(c["llm_compartidas_misma_prediccion"]), str(c["llm_compartidas_distinta_prediccion"])
        if "e_comparaciones_con_un_llm" in c:
            V["err:e-claves-comunes"], V["err:e-comp-n"], V["err:e-comp-igual"] = str(c["e_claves_comunes_con_un_llm"]), str(c["e_comparaciones_con_un_llm"]), str(c["e_comparaciones_misma_prediccion"])
        V["err:repetidas"] = str(d["revisiones"] - c["claves"])                                  # revisiones que repiten la clave de otra revisión
        # la cuenta del texto: revisiones - claves distintas = repeticiones entre R-gpt y F-claude + claves de E-robertalex que coinciden con la de un modelo de lenguaje
        assert d["revisiones"] - c["claves"] == c["llm_claves_compartidas"] + c.get("e_claves_comunes_con_un_llm", 0), "las repeticiones no cuadran con la composición de las claves"
        assert c["claves"] == d["errores_distintos"], "claves de la composición distintas de los errores distintos del análisis"
    cm = a["compartidos"]
    V["err:comp-errores"], V["err:comp-leidos"], V["err:comp-misma-causa"] = str(cm["errores"]), str(cm["leidos"]), str(cm["con_la_misma_causa_en_los_dos_brazos"])
    for v, slug in GD_SLUG.items():
        V[f"err:comp-g-{slug}"], V[f"err:comp-g-{slug}-pct"] = str(cm["gold_discutible"][v]), _p1(cm["gold_discutible_pct"][v])
    p = a["perfil"]
    V["err:llm-unicos"], V["err:llm-causa"] = str(p["llm_errores_unicos_leidos"]), str(p["llm_con_causa"])
    V["err:llm-gcausa"], V["err:llm-sing"] = str(p["llm_causa_g"]), str(p["llm_n_sin_g"])
    for v, slug in GD_SLUG.items():
        V[f"err:llm-g-{slug}"], V[f"err:llm-g-{slug}-pct"] = str(p["llm_gold_discutible"][v]), _p1(p["llm_gold_discutible_pct"][v])
    for cod, k in p["llm_causas"].items():
        V[f"err:cod:{cod}:llm"], V[f"err:cod-pct:{cod}:llm"] = str(k), _p1(p["llm_causas_pct"][cod])
    for cod, k in p["llm_causas_sin_g"].items():
        V[f"err:cod-sing:{cod}:llm"], V[f"err:cod-sing-pct:{cod}:llm"] = str(k), _p1(p["llm_causas_sin_g_pct"][cod])
    if "e_errores_leidos" in p:
        V["err:e-solape-llm"] = str(p["e_errores_que_tambien_son_error_de_un_llm"])
        V["err:e-comparable"] = "si" if p["comparable"] else "no"
        V["err:e-gcausa"], V["err:e-sing"] = str(p["e_causa_g"]), str(p["e_n_sin_g"])
        usados = [k for k in p["e_causas"].values() if k]
        V["err:e-codigos"], V["err:e-max-codigo"] = str(len(usados)), str(max(usados) if usados else 0)
        for cod, k in p["e_causas_sin_g"].items():
            V[f"err:cod-sing:{cod}:E-robertalex"], V[f"err:cod-sing-pct:{cod}:E-robertalex"] = str(k), _p1(p["e_causas_sin_g_pct"][cod])
    return V


def escribir(V, salida, fuentes):
    L = ["% generado por generar_valores_resultados.py: no editar a mano\n", "\\newcommand{\\val}[1]{\\ifcsname v:#1\\endcsname\\csname v:#1\\endcsname\\else\\textcolor{red}{[?#1]}\\fi}\n",
         "\\newcommand{\\valen}[1]{\\ifcsname ve:#1\\endcsname\\csname ve:#1\\endcsname\\else\\textcolor{red}{[?#1]}\\fi}\n"]
    for k, v in sorted(V.items()):
        L.append("\\expandafter\\def\\csname v:" + k + "\\endcsname{" + v + "}\n")
        L.append("\\expandafter\\def\\csname ve:" + k + "\\endcsname{" + v.replace(",", ".") + "}\n")
    ruta = salida / "valores_resultados.tex"
    ruta.write_text("".join(L), encoding="utf-8")
    man = {"valores_resultados.tex": hashlib.sha256(ruta.read_bytes()).hexdigest()}
    man.update({f"fuente:{n}": hashlib.sha256(Path(p).read_bytes()).hexdigest() for n, p in fuentes.items()})
    (salida / "MANIFEST_valores_resultados.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return ruta


def _miles(x):
    return f"{int(round(x)):,}".replace(",", r"\,")


def _miles_n(x):
    return f"{int(x):,}".replace(",", r"\,")


def _signo(x, d=3):
    s = hu(abs(x), d).replace(".", ",")
    return ("$-$" if x < 0 else "") + s


def macros_orden(res, comp):
    """Orden de los sistemas en las tres referencias (principal, unánimes, experto): mejor sistema por F1 de extracción y por acierto completo, y correlación de Spearman con el orden del principal."""
    from scipy.stats import spearmanr
    refs = {"p": res["brazos"], "u": res["conjuntos_aparte"]["sensibilidad_unanimes"]["brazos"], "e": res["conjuntos_aparte"]["gold_experto"]["brazos"]}
    cc = {"p": comp["principal"], "u": comp["sensibilidad_unanimes"], "e": comp["gold_experto"]}
    sist = list(res["brazos"])
    ext = lambda k, b: fila(refs[k][b]["es_obligacion"], "si")["f1"]
    com = lambda k, b: cc[k]["brazos"][b]["completo"]
    V = {}
    for k in "pue":
        V[f"ord:top-ext-{k}"] = max(sist, key=lambda b: ext(k, b))
        V[f"ord:top-com-{k}"] = max(sist, key=lambda b: com(k, b))
    for k in "ue":
        V[f"ord:rho-ext-{k}"] = c(spearmanr([ext("p", b) for b in sist], [ext(k, b) for b in sist])[0], 2)
        V[f"ord:rho-com-{k}"] = c(spearmanr([com("p", b) for b in sist], [com(k, b) for b in sist])[0], 2)
    V["ord:mismo-top-ext"] = "si" if V["ord:top-ext-p"] == V["ord:top-ext-e"] else "no"
    e_top, e_del_p = ext("e", V["ord:top-ext-e"]), ext("e", V["ord:top-ext-p"])          # con el gold experto: el mejor de esa referencia y el mejor del principal
    assert V["ord:mismo-top-ext"] == "no" and round(e_top - e_del_p, 3) == 0.001, "el texto del paper dice que el mejor F1 con el gold experto cambia de sistema por una milésima"
    V["ord:ext-e-top"], V["ord:ext-e-del-p"] = c(e_top, 3), c(e_del_p, 3)
    return V


def macros_representatividad(r):
    """Embudo de la selección de la muestra de evaluación (solo metadatos) y exclusión por OCR; 196 = 134 + 62."""
    p, cls_pool, cls_ref, o = r["pasos"], r["clase_heuristica_pool_filtrado"]["porcentaje"], r["conjunto_de_referencia"]["porcentaje"], r["excluidos_por_ocr"]
    assert r["coincide_con_el_manifest"], "el embudo no coincide con el MANIFEST de la muestra"
    ref_n, piloto_n, muestra_n = r["conjunto_de_referencia"]["n"], r["piloto"]["n"], r["muestra_v4"]["n"]
    assert ref_n + piloto_n == muestra_n, "196 debe ser 134 + 62"
    mayor = o["fragmentos_por_documento_ordenados"][0]
    return {"rep:pool-frag": _miles_n(p["pool_inicial"]["fragmentos"]), "rep:pool-docs": str(p["pool_inicial"]["documentos"]),
            "rep:conf-frag": _miles_n(p["dispositivo_confiable"]["fragmentos"]), "rep:conf-docs": str(p["dispositivo_confiable"]["documentos"]),
            "rep:sin-ocr-frag": _miles_n(p["sin_ocr_pendiente"]["fragmentos"]), "rep:sin-ocr-docs": str(p["sin_ocr_pendiente"]["documentos"]),
            "rep:muestra": str(muestra_n), "rep:piloto": str(piloto_n), "rep:ref": str(ref_n), "rep:docs-muestra": str(r["documentos_de_la_muestra"]), "rep:tope-doc": str(r["tope_por_documento"]),
            "rep:ninguna-pool": c(cls_pool["ninguna"], 1), "rep:ninguna-ref": c(cls_ref["ninguna"], 1), "rep:obl-pool": c(cls_pool["obligacion"], 1), "rep:obl-ref": c(cls_ref["obligacion"], 1),
            "rep:ocr-frag": str(o["fragmentos"]), "rep:ocr-docs": str(o["documentos"]), "rep:ocr-doc1": str(mayor)}


def macros_convergencia(r):
    """B2 con max_iter suficiente (solo validation): iteraciones, F1 de validation sin copias y Δ."""
    o, s = r["escalera"][0], next(f for f in r["escalera"] if f["max_iter"] == r["max_iter_suficiente"])
    assert not (o["converge_es_obligacion"] or o["converge_tipo"]) and s["converge_es_obligacion"] and s["converge_tipo"], "se esperaba: no converge con el original y sí con el suficiente"
    d = r["lectura_validation_sin_copias"]
    return {"cnv:orig": _miles_n(o["max_iter"]), "cnv:suf": _miles_n(s["max_iter"]), "cnv:it-es": _miles_n(s["iteraciones_es_obligacion"]), "cnv:it-tipo": _miles_n(s["iteraciones_tipo"]),
            "cnv:f1-si": c(o["validation_sin_copias"]["f1_si"], 4), "cnv:f1-tipo": c(o["validation_sin_copias"]["f1_macro_tipo"], 4),
            "cnv:delta": c(max(abs(d["delta_f1_si"]), abs(d["delta_f1_macro_tipo"])), 4), "cnv:cambia": "cambia" if d["cambia"] else "no cambia"}


def macros_fuga_tamano(r):
    """Purga real frente a recorte aleatorio del mismo tamaño (CV con etiquetas heurísticas)."""
    m, lec = r["f1_macro_medio"], r["lectura"]
    return {"ftm:frag": c(m["fragmento"], 4), "ftm:doc": c(m["documento"], 4), "ftm:purga": c(m["purga_real"], 4), "ftm:rec-med": c(lec["f1_recorte_aleatorio_media"], 4), "ftm:rec-min": c(lec["f1_recorte_aleatorio_min"], 4),
            "ftm:rec-max": c(lec["f1_recorte_aleatorio_max"], 4), "ftm:d-total": c(lec["delta_total"], 3), "ftm:d-tam": c(lec["delta_tamano"], 3), "ftm:exceso": c(lec["delta_duplicados"], 3),
            "ftm:semillas": str(len(r["semillas_recorte"])), "ftm:purga-pct": c(100 * r["purga"]["proporcion_descartada"], 1),
            "ftm:excede": "excede" if lec["f1_purga_real"] < lec["f1_recorte_aleatorio_min"] else "no excede"}


def macros_revision_independiente(r, rec=None):
    """Revisión jurídica independiente de los 54 fragmentos no unánimes (secundaria y descriptiva): acuerdo observado por eje frente al gold principal y a la adjudicación experta (revision_independiente.json),
    y lo conocido sin análisis de la recepción (recepcion.json: solo conteos entre los dos archivos del revisor; el segundo no se analiza)."""
    e = r["ejes"]
    ep, ee = e["es_obligacion"]["acuerdo_observado_frente_al_gold_principal"], e["es_obligacion"]["acuerdo_observado_frente_a_la_adjudicacion_experta"]
    assert ep["coinciden"] > ee["coinciden"], "el texto del paper afirma que la lectura independiente coincide más con el gold principal que con la adjudicación experta"
    V_ = {"ri:n-es": str(ep["n"]), "ri:es-p": str(ep["coinciden"]), "ri:es-p-pct": c(100 * ep["coinciden"] / ep["n"], 1), "ri:es-e": str(ee["coinciden"]), "ri:es-e-pct": c(100 * ee["coinciden"] / ee["n"], 1)}
    for eje, k in (("tipo", "tipo"), ("destinatario", "dest")):
        p, x = e[eje]["acuerdo_observado_frente_al_gold_principal"], e[eje]["acuerdo_observado_frente_a_la_adjudicacion_experta"]
        V_.update({f"ri:n-{k}": str(p["n"]), f"ri:{k}-p": str(p["coinciden"]), f"ri:{k}-e": str(x["coinciden"])})
    kp = r["kappa_cohen_es_obligacion_solo_tesis"]
    V_.update({"ri:k-p": c(kp["frente_al_gold_principal"], 3), "ri:k-e": c(kp["frente_a_la_adjudicacion_experta"], 3)})
    if rec is not None:
        V_.update({"ri:rec-filas2": str(rec["filas_segundo"]), "ri:rec-varios2": str(rec["documentos_con_varios_pares_segundo"]), "ri:rec-cambian": str(rec["documentos_con_decision_distinta"]),
                   "ri:rec-es-cambian": str(rec["documentos_con_es_obligacion_distinta"]), "ri:rec-docs": str(rec["documentos"])})
    return V_


def macros_piloto_y_pares(piloto, pares):
    """Piloto: rango del kappa de Cohen por pareja (ronda 1, cuatro anotadores; el detalle por pareja va a la tesis). Pares del gold: de los casos de destinatario sin mayoria, en cuantos el par (tipo, vacio) lo marco al menos una anotacion
    (src.evaluacion.respaldo_pares_gold; solo conteos). El generador se detiene si alguno no estuviera respaldado: el texto del paper afirma que todos lo estan."""
    V_ = {}
    if piloto is not None:
        ks = [p["kappa"] for p in piloto["informativo_ronda1_sin_corregir_4_anotadores"]["cohen_por_pareja"]]
        V_.update({"pil:cohen-min": c(min(ks), 3), "pil:cohen-max": c(max(ks), 3), "pil:cohen-n": str(len(ks))})
    if pares is not None:
        n_, ok = pares["casos_de_destinatario_sin_mayoria_recontados"], pares["par_tipo_vacio_marcado_por_al_menos_una_anotacion"]
        assert n_ == ok and pares["par_tipo_vacio_que_no_marco_ninguna_anotacion"] == 0 and pares["el_gold_reintegrado_es_identico_al_congelado"], "hay pares (tipo, vacio) sin respaldo: el texto del paper debe cambiar (y la amenaza)"
        assert pares["pares_finales_con_respaldo_en_al_menos_una_anotacion_original"] == pares["pares_finales_del_gold"] and not pares["excepciones_sin_respaldo"], "hay pares finales sin respaldo en ninguna anotacion original: el texto del paper debe cambiar"
        V_.update({"par:sin-mayoria": str(n_), "par:respaldados": str(ok), "par:finales": str(pares["pares_finales_del_gold"])})
    return V_


def macros_codificadores_b1(d):
    """Coincidencia de los codificadores con B1 solo entre predicciones guardadas (tools/coincidencia_codificadores_b1.py); el texto exige que ambos codificadores den las mismas cifras."""
    a, b = d["E-beto"], d["E-robertalex"]
    assert (a["difieren_en_extraccion"], a["difieren_en_el_conjunto_de_tipos"], a["ambos_predicen_si"]) == (b["difieren_en_extraccion"], b["difieren_en_el_conjunto_de_tipos"], b["ambos_predicen_si"]) and a["n"] == b["n"], "los dos codificadores deben coincidir para que el texto los trate juntos"
    return {"enc:dif-ext": str(a["difieren_en_extraccion"]), "enc:dif-tipo": str(a["difieren_en_el_conjunto_de_tipos"]), "enc:n-ambos-si": str(a["ambos_predicen_si"]), "enc:n": str(a["n"])}


def macros_bloque_a(r, V):
    assert r["h2"]["ic95_lo"] < -0.05 < 0 < r["h2"]["ic95_hi"], "el texto del paper dice que con un margen de 0,05 la no inferioridad del codificador no se cumple (limite inferior del IC por debajo de -0,05)"
    """Observaciones del tutor: métrica integral (descriptiva), H2 con IC por documento, post-corte; los contrastes completos van a la Tabla de contrastes."""
    ig = r["integral"]
    llm = ("Z-gpt", "Z-claude", "F-gpt", "F-claude", "R-gpt", "R-claude")
    loc = ("B1", "B2", "E-robertalex", "E-beto")
    mejor = max(llm, key=lambda b: ig[b]["aciertos"])
    otros = [ig[b]["aciertos"] for b in llm if b != mejor]
    h2 = r["h2"]
    pc = r["post_corte"]
    out = {"int:mejor": mejor, "int:mejor-n": str(ig[mejor]["aciertos"]), "int:n": str(ig[mejor]["n"]), "int:mejor-p": c(ig[mejor]["proporcion"], 3), "int:llm-min": str(min(otros)), "int:llm-max": str(max(otros)),
           "int:loc-min": str(min(ig[b]["aciertos"] for b in loc)), "int:loc-max": str(max(ig[b]["aciertos"] for b in loc)),
           "h2:dif": _signo(h2["diferencia"]), "h2:lo": _signo(h2["ic95_lo"]), "h2:hi": _signo(h2["ic95_hi"]), "h2:b": str(h2["b_a_acierta_b_falla"]), "h2:c": str(h2["c_a_falla_b_acierta"]), "h2:n": str(h2["n"]),
           "h2:dmd": c(h2["diferencia_minima_detectable_alfa_005"]["diferencia"], 2),
           "h2:ni-margen": c(-h2["ic95_lo"], 3),          # margen minimo con el que se concluiria la no inferioridad del codificador: el limite inferior del IC (analisis posterior)
           "pcl:n": str(pc["n_fragmentos"]), "pcl:docs": str(pc["n_documentos"]), "pcl:si": str(pc["es_obligacion"].get("si", 0)), "pcl:no": str(pc["es_obligacion"].get("no", 0)), "pcl:si-sin-tipo": str(pc["si_sin_tipo"])}
    dmd = [x["diferencia_minima_detectable_alfa_005"]["diferencia"] for x in r["contrastes"]]
    out["dms:min"], out["dms:max"] = c(min(x for x in dmd if x is not None), 3), c(max(x for x in dmd if x is not None), 3)
    out["dms:nd"] = str(sum(1 for x in dmd if x is None))
    out["ic0:n"] = str(sum(1 for x in r["contrastes"] if x["ic_excluye_cero"]))
    out["ic0:hip"] = ", ".join(x["hipotesis"] for x in r["contrastes"] if x["ic_excluye_cero"])
    out["h2:favor"] = "RoBERTalex" if h2["diferencia"] > 0 else "R-gpt"
    out["h2:codificador"] = h2["a"]
    assert str(h2["b_a_acierta_b_falla"]) == V["c:h2:b"] and str(h2["c_a_falla_b_acierta"]) == V["c:h2:c"], "las discordancias de H2 no son las del contraste registrado"
    return out


def macros_robustez(r, V):
    """Robustez de H3 frente a la dependencia documental (secundario y descriptivo): diferencia de aciertos en puntos porcentuales e IC 95 % por documento. b y c deben ser los del contraste H3."""
    assert str(r["b"]) == V["c:h3:b"] and str(r["c"]) == V["c:h3:c"], "las discordancias de la robustez no son las del contraste H3"
    return {"rob:dif": c(100 * r["diferencia"], 1), "rob:lo": c(100 * r["ic95_lo"], 1), "rob:hi": c(100 * r["ic95_hi"], 1), "rob:excluye": "excluye" if r["ic_excluye_cero"] else "incluye",
            "rob:docs": str(r["n_documentos"])}


def macros_duplicados(d):
    """Grupos de duplicados (exactos y casi duplicados) del gold con otras particiones; solo conteos guardados por identificador."""
    return {"dup:n": str(d["fragmentos"]), "dup:grupo": str(d["con_grupo_de_duplicados"]), "dup:entrena": str(d["en_grupo_con_entrenamiento_validacion_o_auxiliar"]),
            "dup:test": str(d["en_grupo_con_otros_fragmentos_de_la_particion_de_prueba"]), "dup:excl": str(d["en_grupo_con_fragmentos_excluidos"]),
            "dup:interno": str(d["en_grupo_con_otro_fragmento_de_la_propia_lista"])}


def macros_reproducibilidad(r):
    assert r["diferencias_totales"] == 0, "la verificación de reproducibilidad no dio cero diferencias"
    return {"rep:valores": _miles(r["valores_comparados_totales"]), "rep:dif": str(r["diferencias_totales"])}


def macros_tiempos(t):
    """Interrupciones de la corrida (hueco entre llamadas o llamada única más larga) y tiempo por fragmento sin ellas."""
    return {"tim:hueco-rclaude": _miles(t["R-claude"]["hueco_mas_largo_entre_llamadas_s"]), "tim:hueco-rgpt": _miles(t["R-gpt"]["hueco_mas_largo_entre_llamadas_s"]),
            "tim:llamada-zgpt": _miles(t["Z-gpt"]["llamada_mas_larga_s"]), "tim:llamada-fgpt": _miles(t["F-gpt"]["llamada_mas_larga_s"]),
            "tim:sin-rclaude": c(t["R-claude"]["tiempo_pared_s_por_fragmento_sin_la_mayor_interrupcion"], 1), "tim:sin-rgpt": c(t["R-gpt"]["tiempo_pared_s_por_fragmento_sin_la_mayor_interrupcion"], 1)}


def macros_svm():
    """Valores por defecto del solucionador del SVM de B2 (`LinearSVC` sin `max_iter` ni `tol` en `B2_CONFIG`), leídos de scikit-learn y no escritos a mano."""
    import inspect
    import sklearn
    from sklearn.svm import LinearSVC
    s = inspect.signature(LinearSVC.__init__).parameters
    tol = s["tol"].default
    assert tol == 1e-4, "el valor por defecto de tol cambió"
    return {"svm:max-iter": str(s["max_iter"].default), "svm:tol": r"$10^{-4}$", "svm:version": sklearn.__version__}


def macros_concentracion(c, V):
    """Concentración por documento de las discordancias de H3 (descriptivo, posterior a la evaluación). b y c deben ser los del contraste del JSON de resultados."""
    assert str(c["b"]) == V["c:h3:b"] and str(c["c"]) == V["c:h3:c"], "las discordancias de la concentración no son las del contraste H3"
    return {"conc:n": str(c["n_discordancias"]), "conc:docs": str(c["documentos_con_discordancia"]), "conc:n-docs": str(c["n_documentos"]), "conc:max": str(c["maximo_en_un_documento"]),
            "conc:max-pct": hu(c["maximo_pct"], 1).replace(".", ","), "conc:top3-pct": hu(c["tres_documentos_con_mas_pct"], 1).replace(".", ",")}


def macros_sin_prediccion(matrices, V):
    """Respuestas sin predicción de los diez sistemas (suma por sistema) y su gold: `sinp:total` sale de las tasas del JSON de resultados y `sinp:gold-si` de las matrices de confusión; deben coincidir
    (todas con gold «sí»: la convención «sin predicción = no» las vuelve error en extracción, tipo y criterio completo)."""
    total = sum(int(V[f"sinp:{b}"]) for b in BRAZOS)
    con_si = sum(n for m in matrices.values() for k, n in m["es_obligacion"].items() if k == "si|SIN_PREDICCION")
    con_no = sum(n for m in matrices.values() for k, n in m["es_obligacion"].items() if k == "no|SIN_PREDICCION")
    assert con_si + con_no == total, "las matrices de confusión no cuadran con los fragmentos sin predicción"
    return {"sinp:total": str(total), "sinp:gold-si": str(con_si), "sinp:gold-no": str(con_no)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--completo", type=Path, required=True)
    ap.add_argument("--post-corte", type=Path, default=None)
    ap.add_argument("--predicciones-post-corte", type=Path, default=None)
    ap.add_argument("--piloto-acuerdo", type=Path, default=None, help="acuerdo_resumen_agregado.json del piloto (rango del kappa de Cohen por pareja)")
    ap.add_argument("--respaldo-pares", type=Path, default=None, help="respaldo_pares_gold.json (src.evaluacion.respaldo_pares_gold; solo conteos)")
    ap.add_argument("--coincidencia-enc", type=Path, default=None, help="coincidencia_codificadores_b1.json (tools/coincidencia_codificadores_b1.py: solo predicciones)")
    ap.add_argument("--revision-independiente", type=Path, default=None, help="revision_independiente.json (src.evaluacion.revision_independiente analizar: acuerdo por eje del revisor independiente en los 54 no unanimes)")
    ap.add_argument("--recepcion-ri", type=Path, default=None, help="recepcion.json (tools/resumen_recepcion_revision_independiente.py: conteos conocidos sin analisis de los dos archivos del revisor)")
    ap.add_argument("--eda", type=Path, default=None, help="eda_gold.json (solo conteos del gold, salida de cierre_pendientes)")
    ap.add_argument("--minoria", type=Path, default=None, help="minoria_del_adjudicador.json (veces que el adjudicador quedo en minoria, de cierre_pendientes)")
    ap.add_argument("--errores", type=Path, default=None, help="analisis_errores.json (cifras agregadas de la lectura de errores, sin texto)")
    ap.add_argument("--diagnostico-camino", type=Path, default=None, help="diagnostico_camino_postcorte.json (cifras del diagnostico del camino y del formato del post-corte)")
    ap.add_argument("--sens-contrastes", type=Path, default=None, help="sensibilidad_contrastes.json (sensibilidad de los contrastes H1-H3: unanimes y gold experto)")
    ap.add_argument("--matrices", type=Path, default=None, help="matrices_de_confusion.json (de cierre_pendientes): para comprobar que las respuestas sin predicción tienen gold «sí»")
    ap.add_argument("--concentracion", type=Path, default=None, help="concentracion_discordancias.json (descriptivo: en cuantos documentos caen las discordancias de H3)")
    ap.add_argument("--duplicados", type=Path, default=None, help="duplicados_prueba.json (tools/verificar_duplicados_prueba.py: grupos de duplicados del gold con otras particiones)")
    ap.add_argument("--reproducibilidad", type=Path, default=None, help="verificacion_reproducibilidad.json (src.evaluacion.verificar_reproducibilidad)")
    ap.add_argument("--tiempos", type=Path, default=None, help="diagnostico_tiempos.json (tools/diagnostico_tiempos.py)")
    ap.add_argument("--robustez", type=Path, default=None, help="robustez_documental_h3.json (bootstrap por documento de la diferencia de aciertos de H3; secundario y descriptivo)")
    ap.add_argument("--bloque-a", type=Path, default=None, help="analisis_tutor.json (metrica integral, diferencias con bootstrap por documento, potencia, H2, post-corte; observaciones del tutor)")
    ap.add_argument("--representatividad", type=Path, default=None, help="representatividad_muestra.json (embudo de la seleccion y exclusion por OCR; solo metadatos)")
    ap.add_argument("--convergencia", type=Path, default=None, help="convergencia_svm_b2.json (B2 con max_iter suficiente, solo validation)")
    ap.add_argument("--fuga-tamano", type=Path, default=None, help="fuga_frente_a_tamano.json (purga real frente a recorte aleatorio en la CV con etiquetas heuristicas)")
    ap.add_argument("--predicciones", type=Path, default=None, help="carpeta de predicciones de la puerta 3 (por defecto, `predicciones` junto al JSON)")
    ap.add_argument("--salida", type=Path, default=Path(__file__).resolve().parent / "tablas_finales")
    a = ap.parse_args(argv)
    res = json.loads(a.json.read_text(encoding="utf-8"))
    if str(res.get("modo", "")).startswith("SINTETICO"):
        raise SystemExit("resultados_finales.json es SINTETICO")
    comp = json.loads(a.completo.read_text(encoding="utf-8"))
    pc = json.loads(a.post_corte.read_text(encoding="utf-8")) if a.post_corte else None
    pred = a.predicciones or a.json.parent / "predicciones"
    pred_pc = a.predicciones_post_corte or a.json.parent / "predicciones_post_corte"
    eda = json.loads(a.eda.read_text(encoding="utf-8")) if a.eda else None
    V = generar(res, comp, pc, pred, pred_pc, eda)
    if a.diagnostico_camino:
        V.update(macros_camino(json.loads(a.diagnostico_camino.read_text(encoding="utf-8"))))
    if a.minoria:
        V.update(macros_minoria(json.loads(a.minoria.read_text(encoding="utf-8"))))
    if a.errores:
        V.update(macros_errores(json.loads(a.errores.read_text(encoding="utf-8"))))
    if a.sens_contrastes:
        V.update(macros_sens(json.loads(a.sens_contrastes.read_text(encoding="utf-8"))))
    if a.bloque_a:
        V.update(macros_bloque_a(json.loads(a.bloque_a.read_text(encoding="utf-8")), V))
    if a.representatividad:
        V.update(macros_representatividad(json.loads(a.representatividad.read_text(encoding="utf-8"))))
    if a.convergencia:
        V.update(macros_convergencia(json.loads(a.convergencia.read_text(encoding="utf-8"))))
    if a.fuga_tamano:
        V.update(macros_fuga_tamano(json.loads(a.fuga_tamano.read_text(encoding="utf-8"))))
    if a.coincidencia_enc:
        V.update(macros_codificadores_b1(json.loads(a.coincidencia_enc.read_text(encoding="utf-8"))))
    if a.piloto_acuerdo or a.respaldo_pares:
        V.update(macros_piloto_y_pares(json.loads(a.piloto_acuerdo.read_text(encoding="utf-8")) if a.piloto_acuerdo else None, json.loads(a.respaldo_pares.read_text(encoding="utf-8")) if a.respaldo_pares else None))
    if a.revision_independiente:
        V.update(macros_revision_independiente(json.loads(a.revision_independiente.read_text(encoding="utf-8")), json.loads(a.recepcion_ri.read_text(encoding="utf-8")) if a.recepcion_ri else None))
    if a.robustez:
        V.update(macros_robustez(json.loads(a.robustez.read_text(encoding="utf-8")), V))
    if a.duplicados:
        V.update(macros_duplicados(json.loads(a.duplicados.read_text(encoding="utf-8"))))
    if a.reproducibilidad:
        V.update(macros_reproducibilidad(json.loads(a.reproducibilidad.read_text(encoding="utf-8"))))
    if a.tiempos:
        V.update(macros_tiempos(json.loads(a.tiempos.read_text(encoding="utf-8"))))
    V.update(macros_svm())
    if a.concentracion:
        V.update(macros_concentracion(json.loads(a.concentracion.read_text(encoding="utf-8")), V))
    if a.matrices:
        V.update(macros_sin_prediccion(json.loads(a.matrices.read_text(encoding="utf-8")), V))
    if eda is not None:
        (a.salida / "tab_eda.tex").write_text(tabla_eda(eda), encoding="utf-8")
    fuentes = {"resultados_finales.json": a.json, "completo_descriptivo.json": a.completo}
    if a.post_corte:
        fuentes["resultados_post_corte.json"] = a.post_corte
    if a.eda:
        fuentes["eda_gold.json"] = a.eda
    if a.diagnostico_camino:
        fuentes["diagnostico_camino_postcorte.json"] = a.diagnostico_camino
    if a.minoria:
        fuentes["minoria_del_adjudicador.json"] = a.minoria
    if a.errores:
        fuentes["analisis_errores.json"] = a.errores
    if a.sens_contrastes:
        fuentes["sensibilidad_contrastes.json"] = a.sens_contrastes
    if a.matrices:
        fuentes["matrices_de_confusion.json"] = a.matrices
    if a.concentracion:
        fuentes["concentracion_discordancias.json"] = a.concentracion
    for nombre, ruta in (("coincidencia_codificadores_b1.json", a.coincidencia_enc), ("acuerdo_resumen_agregado.json", a.piloto_acuerdo), ("respaldo_pares_gold.json", a.respaldo_pares), ("revision_independiente.json", a.revision_independiente), ("recepcion.json", a.recepcion_ri), ("analisis_tutor.json", a.bloque_a), ("representatividad_muestra.json", a.representatividad), ("convergencia_svm_b2.json", a.convergencia), ("fuga_frente_a_tamano.json", a.fuga_tamano), ("robustez_documental_h3.json", a.robustez), ("duplicados_prueba.json", a.duplicados), ("verificacion_reproducibilidad.json", a.reproducibilidad), ("diagnostico_tiempos.json", a.tiempos)):
        if ruta:
            fuentes[nombre] = ruta
    ruta = escribir(V, a.salida, fuentes)
    print(json.dumps({"salida": str(ruta), "macros": len(V)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
