"""Métricas de la segmentación jerárquica, definidas ANTES de calcularlas y separadas (decisión de la autora, 2026-10-26).

`cut_accuracy` mide la ESTRUCTURA (dónde están los cortes y de quién cuelga cada nodo) contra una referencia manual.
`text_integrity` mide el TEXTO (si cada nodo conserva todas las palabras del PDF). Son independientes: un nodo puede estar bien cortado y haber
perdido palabras, y al revés. No se resumen en un solo número.

cut_accuracy (sobre una referencia = lista de nodos validados: nivel, ruta, ruta del padre, comienzo; ver `referencia.a_referencia`):
  - Un nodo propuesto coincide con uno de la referencia si tienen el mismo (nivel, ruta). La ruta es la lista de etiquetas jerárquicas, así que un
    nodo con el padre equivocado no coincide con su par correcto.
  - cut_precision  = coincidentes / nodos propuestos        (de lo que el parser corta, cuánto es correcto)
  - cut_recall     = coincidentes / nodos de la referencia  (de lo que existe, cuánto encuentra el parser)
  - cut_f1         = media armónica
  - parent_accuracy = entre los coincidentes, proporción cuyo padre es el de la referencia
  - start_accuracy  = entre los coincidentes, proporción cuyo comienzo (offset) está dentro de `tolerancia_chars` del de la referencia
  El alcance son los artículos raíz presentes en la referencia (como en `referencia.comparar`).
  Con el BORRADOR marcado (antes de armar la referencia final) solo hay una estimación: `cut_precision_borrador = [x] / ([x] + [!])` y
  `cut_recall_borrador = [x] / ([x] + [!] + «faltan»)` (cota inferior: cada `[!]` se cuenta como un nodo correcto que falta). `parent_accuracy` no se
  puede estimar del borrador: requiere la referencia final.

text_integrity = nodos cuyo texto conserva todas las palabras del PDF / nodos evaluados (ver `auditoria.text_integrity`). El PDF aporta sus palabras
a través de la extracción bruta (comprobada igual a `get_text("words")`), de la que solo se descuentan los membretes reales y la numeración de página.
Un nodo sin texto propio no se evalúa. También se informa `palabras_perdidas` (total) para dimensionar la pérdida.
"""
from __future__ import annotations

import re

from .modelo import ArbolNorma
from .referencia import comparar, leer_checklist


def cut_accuracy(arbol: ArbolNorma, referencia: list[dict], *, tolerancia_chars: int = 0) -> dict:
    r = comparar(arbol, referencia, tolerancia_chars=tolerancia_chars)
    return {"n_referencia": r["n_referencia"], "n_propuestos": r["n_candidato"], "coinciden": r["coinciden"],
            "cut_precision": r["precision"], "cut_recall": r["recall"], "cut_f1": r["f1"],
            "parent_accuracy": r["exactitud_padre"], "start_accuracy": r["exactitud_inicio"],
            "faltan": r["faltan"], "sobran": r["sobran"]}


def cut_accuracy_borrador(md: str) -> dict:
    """Estimación con la lista de verificación marcada. Devuelve None en las razones si aún no hay marcas guardadas."""
    c = leer_checklist(md)
    ok, mal, faltan, sin = len(c["correctos"]), len(c["incorrectos"]), len(c["faltan"]), len(c["sin_revisar"])
    revisados = ok + mal
    return {"n_correctos": ok, "n_incorrectos": mal, "n_faltan": faltan, "n_sin_revisar": sin, "n_revisados": revisados,
            "cut_precision_borrador": (ok / revisados) if revisados else None,
            "cut_recall_borrador": (ok / (ok + mal + faltan)) if (ok + mal + faltan) else None,
            "parent_accuracy": None}


_RE_ERROR_DE_PADRE = re.compile(r"^(?:pertenece|es (?:un |del |de )?(?:literal|numeral|subnumeral)|cuelga|el padre|el literal depende)", re.I)
_RE_NODO_FALSO = re.compile(r"^(?:cita\b|no es (?:un )?art[ií]culo|falso|no existe|sobra)", re.I)


def _id_corto(id_: str) -> str:
    return id_.split("/", 1)[-1]


def cut_accuracy_validada(md: str, alertas_de_texto: set[str] | frozenset[str] = frozenset(), errores_de_final: set[str] | frozenset[str] = frozenset()) -> dict:
    """`cut_accuracy` de un BORRADOR con la lista de verificación VALIDADA, separando lo estructural de lo textual.

    Cada `[!]` se clasifica en una de cuatro (por el comentario de la autora, salvo las alertas, que se indican por id):
      - alerta de texto (su id está en `alertas_de_texto`): el corte y el padre son correctos; el problema es de texto y se mide en `text_integrity`;
      - nodo falso (el comentario empieza por «cita…», «no es artículo…», «falso»…): el nodo no existe en el documento;
      - error de padre («pertenece…», «el literal depende…», «cuelga…»): el corte es correcto pero cuelga del nodo equivocado;
      - error de corte: cualquier otro (el nodo existe pero empieza o termina donde no debe).
    Con N propuestos, A alertas, F falsos, P errores de padre, C errores de corte y M nodos que faltan:
      referencia           = (N - F) + M                      (los falsos no existen; los mal ubicados y mal cortados sí, en su sitio correcto)
      cut_precision        = (N_ok + A) / N                   corte y padre correctos
      cut_recall           = (N_ok + A) / ((N - F) + M)
      boundary_precision   = (N - F - C) / N                  el corte es correcto aunque el padre no lo sea
      parent_accuracy      = (N_ok + A) / (N - F - C)         entre los nodos con corte correcto, los que tienen el padre correcto
    `errores_de_final`: ids que el borrador llevaba `[x]` pero cuyo final era erróneo (arrastraban un encabezado, un párrafo de cierre o el nodo siguiente): cuentan como error de corte.
    Los ids de `alertas_de_texto` y de `errores_de_final` se escriben sin el prefijo del documento («art-37»)."""
    c = leer_checklist(md)
    alertas = set(alertas_de_texto)
    n_ok = len(c["correctos"])
    a = f = p = k = 0
    de_final = [i for i in c["correctos"] if _id_corto(i) in set(errores_de_final)]
    n_ok -= len(de_final)
    k += len(de_final)
    for id_, comentario in c["incorrectos"]:
        comentario = comentario or ""
        if _id_corto(id_) in alertas:
            a += 1
        elif _RE_NODO_FALSO.match(comentario):
            f += 1
        elif _RE_ERROR_DE_PADRE.match(comentario):
            p += 1
        else:
            k += 1
    n = n_ok + a + f + p + k
    m = len(c["faltan"])
    buenos = n_ok + a
    ref = (n - f) + m
    return {"n_propuestos": n, "n_correctos": n_ok, "alertas_de_texto": a, "nodos_falsos": f, "errores_de_padre": p, "errores_de_corte": k,
            "n_faltan": m, "n_referencia": ref, "n_sin_revisar": len(c["sin_revisar"]),
            "boundary_precision": (n - f - k) / n if n else None,
            "cut_precision": buenos / n if n else None,
            "cut_recall": buenos / ref if ref else None,
            "parent_accuracy": buenos / (n - f - k) if (n - f - k) else None}
