"""Acuerdo entre anotadores: κ de Cohen por clase (Tarea A), α de Krippendorff para spans (Tarea B), matriz de
confusión entre anotadores y listado de desacuerdos. Con más de dos anotadores: κ de Fleiss, κ de Cohen por pareja y la
tabla de desacuerdos para adjudicar (entrada `{unidad: {anotador: valor_o_None}}`, la misma de α).

Nada de este módulo genera etiquetas ni las valida: solo mide qué tan de acuerdo estuvieron dos anotadores humanos
sobre un mismo lote. Regla de la autora (sección 3.5 del plan): piloto de 50-100 fragmentos anotados por ambos,
κ ≥ 0.70 en las clases principales antes de congelar el manual y el gold.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Sequence

import numpy as np
import pandas as pd

FUERA = "NINGUNO"        # etiqueta de "ningún span cubre este carácter", para el α de la Tarea B


# ------------------------------------------------------------------ Tarea A: kappa de Cohen
def kappa_cohen_por_clase(y1: Sequence[str], y2: Sequence[str], clases: Sequence[str]) -> pd.DataFrame:
    """Cohen's kappa uno-contra-el-resto por cada clase (¿los dos anotadores coinciden en si un fragmento ES esa
    clase o no?), más el kappa multiclase global como resumen (fila `TODAS (multiclase)`). Columnas: clase, kappa,
    po (acuerdo observado), pe (acuerdo esperado por azar, a partir de las frecuencias marginales de cada anotador), n.
    kappa = (po - pe) / (1 - pe); indefinido (NaN) si pe = 1 (ambos anotadores siempre de acuerdo por construcción,
    sin variabilidad posible)."""
    y1a, y2a = np.asarray(list(y1), dtype=object), np.asarray(list(y2), dtype=object)
    if len(y1a) != len(y2a):
        raise ValueError("y1 y y2 deben tener el mismo largo (mismos fragmentos, en el mismo orden)")
    n = len(y1a)
    filas = []
    for c in clases:
        b1, b2 = (y1a == c), (y2a == c)
        po = float((b1 == b2).mean()) if n else float("nan")
        p1, p2 = (b1.mean() if n else 0.0), (b2.mean() if n else 0.0)
        pe = p1 * p2 + (1 - p1) * (1 - p2)
        kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
        filas.append({"clase": c, "kappa": kappa, "po": po, "pe": pe, "n": n})
    po_g = float((y1a == y2a).mean()) if n else float("nan")
    pe_g = sum(((y1a == c).mean() if n else 0.0) * ((y2a == c).mean() if n else 0.0) for c in clases)
    kappa_g = (po_g - pe_g) / (1 - pe_g) if pe_g < 1 else float("nan")
    filas.append({"clase": "TODAS (multiclase)", "kappa": kappa_g, "po": po_g, "pe": pe_g, "n": n})
    return pd.DataFrame(filas)


def matriz_confusion_anotadores(y1: Sequence[str], y2: Sequence[str], clases: Sequence[str]) -> pd.DataFrame:
    """Matriz N×N de coincidencias entre dos anotadores (fila = anotador 1, columna = anotador 2; la diagonal es
    donde coincidieron). No es una matriz de confusión contra un ground truth: ninguno de los dos anotadores es
    'el correcto' aquí, por eso se llama matriz de CONFUSIÓN ENTRE ANOTADORES."""
    m = pd.DataFrame(0, index=list(clases), columns=list(clases), dtype=int)
    for a, b in zip(y1, y2):
        if a in m.index and b in m.columns:
            m.loc[a, b] += 1
    return m


def listar_desacuerdos(frag_ids: Sequence[str], y1: Sequence[str], y2: Sequence[str],
                       anotador1: str = "anotador_A", anotador2: str = "anotador_B") -> pd.DataFrame:
    """Los fragmentos donde los dos anotadores NO coincidieron, para revisión/adjudicación manual."""
    filas = [{"frag_id": f, anotador1: a, anotador2: b} for f, a, b in zip(frag_ids, y1, y2) if a != b]
    return pd.DataFrame(filas, columns=["frag_id", anotador1, anotador2])


# ------------------------------------------------------------------ alfa de Krippendorff (general, nominal)
def alpha_krippendorff_nominal(datos: dict[str, dict[str, str | None]]) -> dict:
    """α de Krippendorff (métrica nominal), algoritmo general por matriz de coincidencia (Hayes & Krippendorff 2007):
    admite cualquier número de anotadores y unidades con datos faltantes (una unidad que solo anotó una persona no
    aporta pares y se ignora). `datos`: {unidad: {anotador: valor_o_None}}.
    Devuelve {"alpha", "n_unidades_pareables", "n_valores", "clases"}."""
    coincidencia: Counter = Counter()
    n = 0
    n_unidades = 0
    for valores in datos.values():
        vals = [v for v in valores.values() if v is not None]
        m = len(vals)
        if m < 2:
            continue
        n_unidades += 1
        n += m
        cnt = Counter(vals)
        for c, n_cu in cnt.items():
            for k, n_ku in cnt.items():
                peso = n_cu * n_ku - (n_cu if c == k else 0)
                coincidencia[(c, k)] += peso / (m - 1)
    if n == 0:
        return {"alpha": float("nan"), "n_unidades_pareables": 0, "n_valores": 0, "clases": []}
    n_c: Counter = Counter()
    for (c, _k), v in coincidencia.items():
        n_c[c] += v
    clases = sorted(n_c)
    Do = sum(v for (c, k), v in coincidencia.items() if c != k) / n
    De = (sum(n_c[c] * n_c[k] for c in clases for k in clases if c != k) / (n * (n - 1))) if n > 1 else 0.0
    alpha = (1 - Do / De) if De > 0 else (1.0 if Do == 0 else float("nan"))
    return {"alpha": alpha, "n_unidades_pareables": n_unidades, "n_valores": n, "clases": clases}


# ------------------------------------------------------------------ Tarea B: alfa de Krippendorff para spans
def alpha_krippendorff_spans(anotaciones: dict[str, dict[str, list[tuple[str, int, int]]]],
                             longitudes: dict[str, int], fuera: str = FUERA) -> dict:
    """α de Krippendorff sobre spans de la Tarea B, a nivel de CARÁCTER: para cada fragmento arma, por anotador, un
    arreglo de longitud `longitudes[frag_id]` con el tipo de span (SUJETO/ACCION/OBJETO/CONDICION/PLAZO/EXCEPCION)
    que cubre cada posición, o `fuera` si ninguno la cubre; cada carácter del fragmento es una 'unidad' de
    Krippendorff. Así mide a la vez acuerdo de TIPO y de LÍMITES: un desacuerdo de un solo carácter en el borde de
    un span ya cuenta como desacuerdo en esa posición.

    Si los spans de un mismo anotador se solapan, se usa el que empieza primero en esa posición (no debería ocurrir
    con spans bien anotados; es una limitación documentada, no una corrección silenciosa de datos).

    `anotaciones`: {frag_id: {anotador: [(tipo, char_start, char_end), ...]}}.
    `longitudes`: {frag_id: longitud del texto limpio de ese fragmento (mismo que usan los offsets)}."""
    datos: dict[str, dict[str, str]] = {}
    for frag_id, por_anotador in anotaciones.items():
        longitud = longitudes[frag_id]
        secuencias: dict[str, list[str]] = {}
        for anotador, spans in por_anotador.items():
            etiquetas = [fuera] * longitud
            for tipo, ini, fin in sorted(spans, key=lambda s: s[1]):
                for i in range(max(0, ini), min(longitud, fin)):
                    if etiquetas[i] == fuera:
                        etiquetas[i] = tipo
            secuencias[anotador] = etiquetas
        for i in range(longitud):
            datos[f"{frag_id}:{i}"] = {anotador: seq[i] for anotador, seq in secuencias.items()}
    return alpha_krippendorff_nominal(datos)


# ------------------------------------------------------------------ más de dos anotadores
def _valores_por_unidad(datos: dict[str, dict[str, object]]) -> dict[str, list]:
    return {u: [v for v in vals.values() if v is not None] for u, vals in datos.items()}


def kappa_fleiss(datos: dict[str, dict[str, str | None]], clases: Sequence[str] | None = None, *, estricto: bool = True) -> dict:
    """κ de Fleiss (1971) para N anotadores. `datos`: {unidad: {anotador: valor_o_None}}; un valor None es «no anotó».
    Fleiss exige el MISMO número de valoraciones por unidad (n ≥ 2): con `estricto=True` (por defecto) una unidad con otro
    número lanza ValueError; con `estricto=False` se conservan solo las unidades con el número más frecuente (el mayor, si
    hay empate) y se informa cuántas se excluyeron en `n_excluidas`. Supone anotadores intercambiables: no modela un
    sesgo propio de cada anotador (para eso, κ de Cohen por pareja).

    P_i = (Σ_j n_ij² − n) / (n(n−1)); P̄ = media de P_i; p_j = proporción de todas las valoraciones en la categoría j;
    Pe = Σ p_j²; κ = (P̄ − Pe)/(1 − Pe). κ por categoría (uno contra el resto):
    κ_j = 1 − Σ_i n_ij (n − n_ij) / (N n (n−1) p_j (1 − p_j)).
    Devuelve {"kappa", "po", "pe", "n_unidades", "n_valoraciones_por_unidad", "n_excluidas", "por_categoria", "clases"};
    κ es NaN si Pe = 1 (no hay variabilidad) y `por_categoria[c]` es NaN si p_j es 0 o 1."""
    por_unidad = {u: v for u, v in _valores_por_unidad(datos).items() if v}
    cuentas = Counter(len(v) for v in por_unidad.values())
    if not cuentas:
        return {"kappa": float("nan"), "po": float("nan"), "pe": float("nan"), "n_unidades": 0, "n_valoraciones_por_unidad": 0,
                "n_excluidas": 0, "por_categoria": {}, "clases": list(clases or [])}
    if len(cuentas) > 1 and estricto:
        raise ValueError(f"κ de Fleiss exige el mismo número de valoraciones por unidad; hay unidades con {sorted(cuentas)} "
                         "(use estricto=False para excluir las que no tienen el número más frecuente)")
    n = max(cuentas, key=lambda k: (cuentas[k], k))
    if n < 2:
        raise ValueError("κ de Fleiss necesita al menos 2 valoraciones por unidad")
    usadas = {u: v for u, v in por_unidad.items() if len(v) == n}
    excluidas = len(por_unidad) - len(usadas)
    cats = list(clases) if clases is not None else sorted({x for v in usadas.values() for x in v}, key=str)
    total = len(usadas)
    cont = [Counter(v) for v in usadas.values()]
    desconocidas = {x for c in cont for x in c} - set(cats)
    if desconocidas:
        raise ValueError(f"valores fuera de `clases`: {sorted(desconocidas, key=str)}")
    po = sum((sum(c[j] ** 2 for j in cats) - n) / (n * (n - 1)) for c in cont) / total
    p = {j: sum(c[j] for c in cont) / (total * n) for j in cats}
    pe = sum(x * x for x in p.values())
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    por_cat = {}
    for j in cats:
        pq = p[j] * (1 - p[j])
        por_cat[j] = (1 - sum(c[j] * (n - c[j]) for c in cont) / (total * n * (n - 1) * pq)) if pq > 0 else float("nan")
    return {"kappa": kappa, "po": po, "pe": pe, "n_unidades": total, "n_valoraciones_por_unidad": n, "n_excluidas": excluidas,
            "por_categoria": por_cat, "clases": cats}


def kappa_cohen_por_pareja(datos: dict[str, dict[str, str | None]], clases: Sequence[str] | None = None) -> pd.DataFrame:
    """κ de Cohen multiclase de cada pareja de anotadores, sobre las unidades que AMBOS anotaron (`n_compartidas`).
    Sirve para el piloto (las tres parejas, mismas unidades) y para el gold con parejas rotativas (cada pareja, su lote).
    Columnas: anotador_1, anotador_2, n_compartidas, kappa, po, pe. Con 0 unidades compartidas, NaN."""
    anotadores = sorted({a for vals in datos.values() for a in vals})
    cats = list(clases) if clases is not None else sorted({v for vals in datos.values() for v in vals.values() if v is not None}, key=str)
    filas = []
    for a, b in combinations(anotadores, 2):
        comunes = [u for u, vals in datos.items() if vals.get(a) is not None and vals.get(b) is not None]
        if comunes:
            g = kappa_cohen_por_clase([datos[u][a] for u in comunes], [datos[u][b] for u in comunes], cats)
            g = g[g.clase == "TODAS (multiclase)"].iloc[0]
            filas.append({"anotador_1": a, "anotador_2": b, "n_compartidas": len(comunes), "kappa": g.kappa, "po": g.po, "pe": g.pe})
        else:
            filas.append({"anotador_1": a, "anotador_2": b, "n_compartidas": 0, "kappa": float("nan"), "po": float("nan"), "pe": float("nan")})
    return pd.DataFrame(filas, columns=["anotador_1", "anotador_2", "n_compartidas", "kappa", "po", "pe"])


def tabla_desacuerdos(datos: dict[str, dict[str, str | None]],
                      asignacion: dict[str, Sequence[str]] | None = None) -> pd.DataFrame:
    """Una fila por unidad en la que los anotadores NO coinciden (al menos dos valoraciones y más de un valor distinto), lista para
    adjudicar. Columnas: `unidad`, una por anotador (vacío si no anotó), `n_valoraciones`, `n_valores_distintos`, `patron`
    («pareja en desacuerdo», «todos distintos», «2 contra 1» o «k contra m», «sin mayoría»), `mayoria` (el valor con más de la
    mitad de las valoraciones, o None) y `tercero_sugerido`, más dos columnas VACÍAS que rellena quien adjudica:
    `justificacion` (una línea por adjudicación; `registrar_adjudicacion` rechaza una vacía) y `escalar_a_tutor` (False por defecto;
    True si el tercero no resuelve el caso, que entonces va al tutor).
    `asignacion` ({unidad: (anotador, anotador)}) es la pareja asignada en el gold; si se da y queda exactamente UN anotador
    fuera de la pareja, ese es el `tercero_sugerido` (quien no anotó la unidad adjudica); si no, None. No decide nada:
    la adjudicación es humana (`src/annotation/adjudicacion.py`). Los valores deben ser hashables (conjuntos: `frozenset`)."""
    anotadores = sorted({a for vals in datos.values() for a in vals})
    filas = []
    for u in sorted(datos):
        vals = {a: v for a, v in datos[u].items() if v is not None}
        if len(vals) < 2 or len(set(vals.values())) < 2:
            continue
        cuentas = Counter(vals.values())
        n = len(vals)
        top, ntop = cuentas.most_common(1)[0]
        if n == 2:
            patron = "pareja en desacuerdo"
        elif len(cuentas) == n:
            patron = "todos distintos"
        elif ntop > n / 2:
            patron = f"{ntop} contra {n - ntop}"
        else:
            patron = "sin mayoría"
        tercero = None
        if asignacion is not None and u in asignacion:
            fuera = [a for a in anotadores if a not in set(asignacion[u])]
            tercero = fuera[0] if len(fuera) == 1 else None
        filas.append({"unidad": u, **{a: vals.get(a) for a in anotadores}, "n_valoraciones": n, "n_valores_distintos": len(cuentas),
                      "patron": patron, "mayoria": top if ntop > n / 2 else None, "tercero_sugerido": tercero,
                      "justificacion": None, "escalar_a_tutor": False})
    return pd.DataFrame(filas, columns=["unidad", *anotadores, "n_valoraciones", "n_valores_distintos", "patron", "mayoria",
                                        "tercero_sugerido", "justificacion", "escalar_a_tutor"])


# ------------------------------------------------------------------ conjuntos de etiquetas: distancia MASI y α de Krippendorff
def distancia_masi(a, b) -> float:
    """Distancia MASI (Passonneau, 2006) entre dos conjuntos de etiquetas: 1 − J·M, con J = |A∩B| / |A∪B| (Jaccard) y
    M = 1 si A = B, 2/3 si uno contiene al otro, 1/3 si se solapan sin contenerse, 0 si son disjuntos. Vale 0 si son iguales y
    1 si son disjuntos. Dos conjuntos vacíos son iguales (0); uno vacío y otro no, disjuntos (1). Sirve para los destinatarios
    de una obligación (un anotador puede marcar uno o varios): acuerdo parcial cuenta como acuerdo parcial."""
    a, b = frozenset(a), frozenset(b)
    if a == b:
        return 0.0
    union = a | b
    inter = a & b
    if not inter:
        return 1.0
    m = 2 / 3 if (a < b or b < a) else 1 / 3
    return 1.0 - (len(inter) / len(union)) * m


def alpha_krippendorff(datos: dict[str, dict[str, object]], distancia) -> dict:
    """α de Krippendorff con una función de distancia cualquiera `distancia(c, k)` entre dos valores (algoritmo de la matriz de
    coincidencia, como `alpha_krippendorff_nominal`, que es el caso con distancia 0/1): α = 1 − Do/De. Admite cualquier número de
    anotadores y datos faltantes (None); una unidad con menos de dos valoraciones no aporta pares. Los valores deben ser hashables.
    Devuelve {"alpha", "n_unidades_pareables", "n_valores", "clases"}."""
    coincidencia: Counter = Counter()
    n = 0
    n_unidades = 0
    for valores in datos.values():
        vals = [v for v in valores.values() if v is not None]
        m = len(vals)
        if m < 2:
            continue
        n_unidades += 1
        n += m
        cnt = Counter(vals)
        for c, n_cu in cnt.items():
            for k, n_ku in cnt.items():
                coincidencia[(c, k)] += (n_cu * n_ku - (n_cu if c == k else 0)) / (m - 1)
    if n == 0:
        return {"alpha": float("nan"), "n_unidades_pareables": 0, "n_valores": 0, "clases": []}
    n_c: Counter = Counter()
    for (c, _k), v in coincidencia.items():
        n_c[c] += v
    clases = sorted(n_c, key=lambda x: sorted(x) if isinstance(x, frozenset) else str(x))
    do = sum(v * distancia(c, k) for (c, k), v in coincidencia.items()) / n
    de = (sum(n_c[c] * n_c[k] * distancia(c, k) for c in clases for k in clases) / (n * (n - 1))) if n > 1 else 0.0
    alpha = (1 - do / de) if de > 0 else (1.0 if do == 0 else float("nan"))
    return {"alpha": alpha, "n_unidades_pareables": n_unidades, "n_valores": n, "clases": clases}


def alpha_krippendorff_masi(datos: dict[str, dict[str, object]]) -> dict:
    """α de Krippendorff con distancia MASI sobre CONJUNTOS de etiquetas (p. ej. los destinatarios de cada obligación).
    `datos`: {unidad: {anotador: conjunto_o_None}}; los conjuntos pueden ser `set`, `frozenset`, lista o tupla (se convierten a
    `frozenset`). None = el anotador no anotó la unidad."""
    convertido = {u: {a: (None if v is None else frozenset(v)) for a, v in vals.items()} for u, vals in datos.items()}
    return alpha_krippendorff(convertido, distancia_masi)


# ------------------------------------------------------------------ acuerdo en dos pasos (piloto)
DESTINATARIO_VACIO = "(vacío)"          # decisión del tutor: el destinatario vacío es una categoría más en el cálculo de acuerdo


def normalizar_destinatarios(valor):
    """Conjunto de destinatarios de un anotador para el cálculo de acuerdo. «Vacío» (None, conjunto vacío o la etiqueta vacía) cuenta
    como una categoría más: se representa con `DESTINATARIO_VACIO`. Un anotador que marcó destinatarios Y dejó vacío el de otro par
    (p. ej. {operador, vacío}) conserva ambos elementos. None sigue significando «el anotador no anotó la unidad» solo cuando se
    pasa None a `alpha_krippendorff_masi`; aquí, como el fragmento SÍ lo anotó, se normaliza a {vacío}."""
    elementos = {DESTINATARIO_VACIO if (x is None or x == "") else x for x in (valor or ())}
    return frozenset(elementos or {DESTINATARIO_VACIO})


def conteo_por_anotador(datos: dict[str, dict[str, str | None]]) -> pd.DataFrame:
    """Descriptivo, sin acuerdo: cuántas veces marcó cada anotador cada valor (p. ej. el subtipo `constitutiva`, que según la decisión
    del tutor NO entra al κ principal y se reporta de forma descriptiva). Filas = valores; columnas = anotadores; None no se cuenta."""
    anotadores = sorted({a for vals in datos.values() for a in vals})
    t = {a: Counter(v[a] for v in datos.values() if v.get(a) is not None) for a in anotadores}
    valores = sorted({x for c in t.values() for x in c}, key=str)
    return pd.DataFrame({a: [t[a][x] for x in valores] for a in anotadores}, index=valores)


def acuerdo_dos_pasos(es_obligacion: dict[str, dict[str, str | None]], tipo: dict[str, dict[str, str | None]],
                      destinatarios: dict[str, dict[str, object]], *, valor_si: str = "si", umbral: float = 0.70) -> dict:
    """Acuerdo del piloto en los dos pasos de la guía v2.
      Paso 1 (extracción): κ de Fleiss y κ de Cohen por pareja sobre `es_obligacion` (todos los fragmentos).
      Paso 2 (clasificación), SOLO en los fragmentos que TODOS los anotadores marcaron como obligación (`valor_si`):
        κ de Fleiss sobre `tipo` y α de Krippendorff con distancia MASI sobre los conjuntos de `destinatarios`.
    Los fragmentos en que hay desacuerdo en el paso 1 no entran al paso 2 (no tendrían las mismas valoraciones); se informan en
    `fragmentos_fuera_del_paso_2`. `requiere_segunda_ronda` es True si algún κ de Fleiss (paso 1 o tipo) queda por debajo de
    `umbral` (0,70, el umbral propuesto del piloto): INTERPRETACIÓN de «κ global bajo 0,70», pendiente de confirmar. El α de MASI
    se informa con su valor pero no decide por sí solo (el umbral 0,70 propuesto es de κ). Cohen por pareja se reporta, no decide."""
    paso1_fleiss = kappa_fleiss(es_obligacion, estricto=False)
    paso1_pares = kappa_cohen_por_pareja(es_obligacion)
    todos_si = sorted(u for u, vals in es_obligacion.items()
                      if [v for v in vals.values() if v is not None] and all(v == valor_si for v in vals.values() if v is not None)
                      and sum(v is not None for v in vals.values()) >= 2)
    fuera = sorted(set(es_obligacion) - set(todos_si))
    tipo_f = kappa_fleiss({u: tipo[u] for u in todos_si if u in tipo}, estricto=False) if todos_si else kappa_fleiss({})
    dest_a = alpha_krippendorff_masi({u: {a: normalizar_destinatarios(v) for a, v in destinatarios[u].items()}
                                      for u in todos_si if u in destinatarios})
    fleiss = {"es_obligacion": paso1_fleiss["kappa"], "tipo": tipo_f["kappa"]}
    bajos = sorted(k for k, v in fleiss.items() if not (v >= umbral))            # NaN cuenta como «no cumple»
    # Destinatario: SOLO se informa (decisión del tutor: el umbral decide sobre es_obligacion y tipo). κ de Fleiss sobre el conjunto
    # EXACTO de destinatarios del fragmento (cada combinación es una categoría), α con MASI y κ de Cohen por pareja; sin veredicto.
    exacto = {u: {a: _canonico(normalizar_destinatarios(v)) for a, v in destinatarios[u].items()} for u in todos_si if u in destinatarios}
    dest_f = kappa_fleiss(exacto, estricto=False) if exacto else kappa_fleiss({})
    cohen = {"es_obligacion": _marcar_bajo(paso1_pares, umbral),
             "tipo": _marcar_bajo(kappa_cohen_por_pareja({u: tipo[u] for u in todos_si if u in tipo}), umbral),
             "destinatario": _marcar_bajo(kappa_cohen_por_pareja(exacto), umbral)}
    return {"paso_1": {"fleiss": paso1_fleiss, "cohen_por_pareja": paso1_pares},
            "paso_2": {"n_fragmentos": len(todos_si), "fleiss_tipo": tipo_f, "alpha_masi_destinatarios": dest_a},
            "fragmentos_fuera_del_paso_2": fuera, "umbral": umbral, "kappa_de_fleiss": fleiss, "por_debajo_del_umbral": bajos,
            "requiere_segunda_ronda": bool(bajos),
            "ejes_que_deciden": ["es_obligacion", "tipo"],
            "destinatario_informativo": {"fleiss_conjunto_exacto": dest_f, "alpha_masi": dest_a, "veredicto": None, "nota": NOTA_DESTINATARIO},
            "cohen_por_pareja": cohen}


NOTA_DESTINATARIO = "A decidir con el tutor si el destinatario decide en el gold."


def _canonico(conjunto) -> str:
    """Conjunto de destinatarios como categoría exacta, p. ej. «(vacío)+operador»."""
    return "+".join(sorted(conjunto))


def _marcar_bajo(pares: pd.DataFrame, umbral: float) -> pd.DataFrame:
    """Añade `bajo_umbral` a una tabla de κ de Cohen por pareja: True si κ < umbral o no está definido (NaN)."""
    return pares.assign(bajo_umbral=~(pares["kappa"] >= umbral))


def informe_acuerdo_dos_pasos(resultado: dict) -> str:
    """Texto breve del acuerdo del piloto: decide el umbral en `es_obligacion` y `tipo`; el destinatario se informa sin veredicto."""
    u = resultado["umbral"]
    f = resultado["kappa_de_fleiss"]
    dest = resultado["destinatario_informativo"]
    L = [f"Umbral κ ≥ {u:.2f}. Deciden: {', '.join(resultado['ejes_que_deciden'])}.",
         *[f"- κ de Fleiss {eje}: {v:.3f} ({'cumple' if v >= u else 'NO cumple'})" for eje, v in f.items()],
         f"Segunda ronda: {'sí' if resultado['requiere_segunda_ronda'] else 'no'}.",
         "Destinatario (se informa, sin veredicto):",
         f"- κ de Fleiss sobre el conjunto exacto: {dest['fleiss_conjunto_exacto']['kappa']:.3f}",
         f"- α de Krippendorff con MASI: {dest['alpha_masi']['alpha']:.3f}"]
    for eje, tabla in resultado["cohen_por_pareja"].items():
        for _, r in tabla.iterrows():
            marca = " ← BAJO 0,70" if r["bajo_umbral"] else ""
            L.append(f"- κ de Cohen {eje}, {r['anotador_1']} y {r['anotador_2']}: {r['kappa']:.3f}{marca}")
    L.append(f"Nota: {dest['nota']}")
    return "\n".join(L)
