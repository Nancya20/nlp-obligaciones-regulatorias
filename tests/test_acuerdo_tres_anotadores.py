"""Acuerdo con más de dos anotadores: κ de Fleiss, κ de Cohen por pareja, tabla de desacuerdos, parejas rotativas y la
generalización de `registro_anotaciones` a N anotadores. TODOS los datos son SINTÉTICOS (más el ejemplo publicado de Fleiss, 1971):
ninguno es una anotación humana real y ninguno debe citarse como tal."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from src.agreement.acuerdo import (DESTINATARIO_VACIO, acuerdo_dos_pasos, conteo_por_anotador, normalizar_destinatarios, alpha_krippendorff, alpha_krippendorff_masi, alpha_krippendorff_nominal,
                                   distancia_masi, kappa_cohen_por_clase, kappa_cohen_por_pareja, kappa_fleiss, tabla_desacuerdos)
from src.annotation.registro_anotaciones import AnotacionInvalida, a_datos_por_anotador

# Ejemplo de Fleiss (1971), Psychological Bulletin 76(5): 10 sujetos, 14 evaluadores, 5 categorías. Cada fila = cuántos evaluadores
# eligieron cada categoría. Resultado publicado: P̄ = 0,378, Pe = 0,213, κ = 0,210. Los κ por categoría de abajo se verifican con un
# oráculo (κ del problema binario «categoría contra el resto»), no con cifras de memoria.
FLEISS_1971 = [
    [0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
    [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7],
]
CATS = ["c1", "c2", "c3", "c4", "c5"]


def _desde_conteos(tabla):
    datos = {}
    for i, fila in enumerate(tabla):
        valores = [CATS[j] for j, n in enumerate(fila) for _ in range(n)]
        datos[f"s{i}"] = {f"e{k}": v for k, v in enumerate(valores)}
    return datos


# ------------------------------------------------------------------ κ de Fleiss
def test_el_ejemplo_de_fleiss_1971_da_los_valores_publicados():
    r = kappa_fleiss(_desde_conteos(FLEISS_1971), CATS)
    assert r["n_unidades"] == 10 and r["n_valoraciones_por_unidad"] == 14 and r["n_excluidas"] == 0
    assert r["po"] == pytest.approx(0.378, abs=0.001) and r["pe"] == pytest.approx(0.213, abs=0.001)
    assert r["kappa"] == pytest.approx(0.210, abs=0.001)
    # κ por categoría = κ de Fleiss del problema binario «categoría contra el resto» (oráculo independiente de la fórmula cerrada)
    datos = _desde_conteos(FLEISS_1971)
    for c in CATS:
        binario = {u: {a: ("si" if v == c else "no") for a, v in vals.items()} for u, vals in datos.items()}
        assert r["por_categoria"][c] == pytest.approx(kappa_fleiss(binario)["kappa"])
    assert [r["por_categoria"][c] for c in CATS] == pytest.approx([0.201, 0.080, 0.172, 0.030, 0.508], abs=0.001)


def test_acuerdo_perfecto_da_kappa_1_y_sin_variabilidad_es_nan():
    datos = {f"u{i}": {"A": v, "B": v, "C": v} for i, v in enumerate(["x", "y", "x", "z"])}
    assert kappa_fleiss(datos)["kappa"] == pytest.approx(1.0)
    constante = {f"u{i}": {"A": "x", "B": "x", "C": "x"} for i in range(4)}
    assert math.isnan(kappa_fleiss(constante)["kappa"])


def test_un_ejemplo_de_tres_anotadores_calculado_a_mano():
    # 4 unidades, 3 anotadores, 2 categorías. Conteos (a, b): (3,0), (2,1), (0,3), (1,2)
    datos = {"u1": {"A": "a", "B": "a", "C": "a"}, "u2": {"A": "a", "B": "a", "C": "b"},
             "u3": {"A": "b", "B": "b", "C": "b"}, "u4": {"A": "a", "B": "b", "C": "b"}}
    # P_i = (sum n² - 3)/6: u1 = 1, u2 = 1/3, u3 = 1, u4 = 1/3 -> P̄ = 2/3. p_a = 6/12, p_b = 6/12 -> Pe = 1/2. κ = (2/3 - 1/2)/(1/2) = 1/3
    r = kappa_fleiss(datos)
    assert r["po"] == pytest.approx(2 / 3) and r["pe"] == pytest.approx(0.5) and r["kappa"] == pytest.approx(1 / 3)


def test_con_dos_anotadores_fleiss_no_coincide_con_cohen_pero_si_con_pi_de_scott():
    # Con n = 2, κ de Fleiss es π de Scott: usa las marginales COMBINADAS, no las de cada anotador; difiere de κ de Cohen si los sesgos difieren.
    datos = {f"u{i}": {"A": a, "B": b} for i, (a, b) in enumerate([("x", "x"), ("x", "y"), ("y", "y"), ("x", "x"), ("y", "x"), ("x", "x")])}
    f = kappa_fleiss(datos)["kappa"]
    po = 4 / 6
    pe = ((8 / 12) ** 2) + ((4 / 12) ** 2)
    assert f == pytest.approx((po - pe) / (1 - pe))


def test_fleiss_exige_el_mismo_numero_de_valoraciones_o_excluye_si_se_pide():
    datos = {"u1": {"A": "x", "B": "x", "C": "x"}, "u2": {"A": "x", "B": "y", "C": "y"}, "u3": {"A": "x", "B": "y", "C": None},
             "u4": {"A": "y", "B": "y", "C": "y"}}
    with pytest.raises(ValueError, match="mismo número"):
        kappa_fleiss(datos)
    r = kappa_fleiss(datos, estricto=False)
    assert r["n_unidades"] == 3 and r["n_excluidas"] == 1 and r["n_valoraciones_por_unidad"] == 3


def test_fleiss_rechaza_valores_fuera_de_clases_y_unidades_de_una_sola_valoracion():
    with pytest.raises(ValueError, match="fuera"):
        kappa_fleiss({"u": {"A": "x", "B": "q"}}, ["x", "y"])
    with pytest.raises(ValueError, match="al menos 2"):
        kappa_fleiss({"u": {"A": "x", "B": None}})
    assert math.isnan(kappa_fleiss({})["kappa"])


def test_el_kappa_por_categoria_es_nan_si_la_categoria_no_aparece():
    datos = {"u1": {"A": "x", "B": "x"}, "u2": {"A": "x", "B": "y"}}
    r = kappa_fleiss(datos, ["x", "y", "z"])
    assert math.isnan(r["por_categoria"]["z"]) and not math.isnan(r["por_categoria"]["x"])


# ------------------------------------------------------------------ κ de Cohen por pareja
def test_kappa_de_cohen_por_pareja_coincide_con_el_de_dos_anotadores():
    datos = {f"u{i}": {"A": a, "B": b, "C": c} for i, (a, b, c) in enumerate([
        ("x", "x", "y"), ("x", "y", "y"), ("y", "y", "y"), ("x", "x", "x"), ("y", "x", "y"), ("x", "x", "y"), ("y", "y", "x"), ("x", "y", "x")])}
    t = kappa_cohen_por_pareja(datos)
    assert [(r.anotador_1, r.anotador_2, r.n_compartidas) for r in t.itertuples()] == [("A", "B", 8), ("A", "C", 8), ("B", "C", 8)]
    ab = t[(t.anotador_1 == "A") & (t.anotador_2 == "B")].iloc[0]
    y1, y2 = [d["A"] for d in datos.values()], [d["B"] for d in datos.values()]
    g = kappa_cohen_por_clase(y1, y2, ["x", "y"])
    assert ab.kappa == pytest.approx(g[g.clase == "TODAS (multiclase)"].iloc[0].kappa)


def test_el_kappa_por_pareja_solo_usa_las_unidades_que_ambos_anotaron():
    datos = {"u1": {"A": "x", "B": "x", "C": None}, "u2": {"A": "x", "B": "y", "C": None}, "u3": {"A": None, "B": "x", "C": "x"},
             "u4": {"A": None, "B": "y", "C": "y"}, "u5": {"A": "x", "B": None, "C": "x"}}
    t = kappa_cohen_por_pareja(datos)
    n = {(r.anotador_1, r.anotador_2): r.n_compartidas for r in t.itertuples()}
    assert n == {("A", "B"): 2, ("A", "C"): 1, ("B", "C"): 2}
    sin_comunes = kappa_cohen_por_pareja({"u": {"A": "x", "B": None}})
    assert sin_comunes.iloc[0].n_compartidas == 0 and math.isnan(sin_comunes.iloc[0].kappa)


# ------------------------------------------------------------------ parejas rotativas (gold)
def _gold_rotativo():
    """9 unidades, tres parejas (AB, AC, BC), 3 unidades cada una; cada unidad la anotan solo dos personas."""
    valores = [("x", "x"), ("x", "y"), ("y", "y")]
    asignacion, datos = {}, {}
    for i, pareja in enumerate([("A", "B")] * 3 + [("A", "C")] * 3 + [("B", "C")] * 3):
        u = f"u{i}"
        asignacion[u] = pareja
        v = valores[i % 3]
        datos[u] = {"A": None, "B": None, "C": None, pareja[0]: v[0], pareja[1]: v[1]}
    return datos, asignacion


def test_parejas_rotativas_alfa_no_depende_de_quien_anoto_cada_unidad():
    datos, _ = _gold_rotativo()
    pares = {u: sorted(x for x in vals.values() if x is not None) for u, vals in datos.items()}
    renombrado = {u: {"P1": v[0], "P2": v[1]} for u, v in pares.items()}                 # sin saber quién anotó qué
    assert alpha_krippendorff_nominal(datos)["alpha"] == pytest.approx(alpha_krippendorff_nominal(renombrado)["alpha"])
    assert alpha_krippendorff_nominal(datos)["n_unidades_pareables"] == 9


def test_parejas_rotativas_fleiss_con_dos_valoraciones_por_unidad_y_kappa_por_pareja_con_su_lote():
    datos, _ = _gold_rotativo()
    r = kappa_fleiss(datos)
    assert r["n_unidades"] == 9 and r["n_valoraciones_por_unidad"] == 2 and r["n_excluidas"] == 0
    t = kappa_cohen_por_pareja(datos)
    assert set(t.n_compartidas) == {3}                      # cada pareja, su tercio


def test_la_tabla_de_desacuerdos_sugiere_como_tercero_a_quien_no_anoto():
    datos, asignacion = _gold_rotativo()
    t = tabla_desacuerdos(datos, asignacion)
    assert list(t.unidad) == ["u1", "u4", "u7"]            # el segundo valor de cada pareja es el desacuerdo (x, y)
    assert dict(zip(t.unidad, t.tercero_sugerido)) == {"u1": "C", "u4": "B", "u7": "A"}
    assert set(t.patron) == {"pareja en desacuerdo"} and t.mayoria.isna().all()


def test_la_tabla_de_desacuerdos_del_piloto_con_tres_anotadores():
    datos = {"u1": {"A": "x", "B": "x", "C": "x"}, "u2": {"A": "x", "B": "x", "C": "y"}, "u3": {"A": "x", "B": "y", "C": "z"},
             "u4": {"A": "y", "B": "y", "C": "y"}}
    t = tabla_desacuerdos(datos)
    assert list(t.unidad) == ["u2", "u3"]
    fila2, fila3 = t.iloc[0], t.iloc[1]
    assert fila2.patron == "2 contra 1" and fila2.mayoria == "x" and fila2.C == "y"
    assert fila3.patron == "todos distintos" and pd.isna(fila3.mayoria) and fila3.n_valores_distintos == 3
    assert t.tercero_sugerido.isna().all()                   # en el piloto no hay tercero: los tres anotaron todo
    assert tabla_desacuerdos({"u": {"A": "x", "B": "x"}}).empty


def test_sin_desacuerdos_la_tabla_esta_vacia_pero_conserva_las_columnas():
    t = tabla_desacuerdos({"u": {"A": "x", "B": "x", "C": "x"}})
    assert t.empty and list(t.columns)[:4] == ["unidad", "A", "B", "C"]


# ------------------------------------------------------------------ registro_anotaciones a N anotadores
def _r(frag, valor, campo="tipo_deontico"):
    return {"frag_id": frag, "annotator_id": "x", campo: valor}


def test_a_datos_por_anotador_del_piloto_con_tres_anotadores():
    por = {"A": [_r("f1", "x"), _r("f2", "y")], "B": [_r("f1", "x"), _r("f2", "x")], "C": [_r("f2", "y"), _r("f1", "x")]}
    d = a_datos_por_anotador(por, esperados=["A", "B", "C"])
    assert d == {"f1": {"A": "x", "B": "x", "C": "x"}, "f2": {"A": "y", "B": "x", "C": "y"}}
    assert kappa_fleiss(d)["n_unidades"] == 2


def test_el_gold_con_asignacion_deja_none_donde_no_anoto_y_valida_la_pareja():
    por = {"A": [_r("f1", "x")], "B": [_r("f1", "y"), _r("f2", "y")], "C": [_r("f2", "y")]}
    asignacion = {"f1": ("A", "B"), "f2": ("B", "C")}
    d = a_datos_por_anotador(por, asignacion=asignacion)
    assert d == {"f1": {"A": "x", "B": "y", "C": None}, "f2": {"A": None, "B": "y", "C": "y"}}
    with pytest.raises(AnotacionInvalida, match="asignación es"):
        a_datos_por_anotador(por, asignacion={"f1": ("A", "C"), "f2": ("B", "C")})        # f1 lo anotaron A y B, no A y C
    with pytest.raises(AnotacionInvalida, match="no están en la asignación"):
        a_datos_por_anotador(por, asignacion={"f1": ("A", "B")})


def test_a_datos_por_anotador_rechaza_inconsistencias():
    base = {"A": [_r("f1", "x")], "B": [_r("f1", "x")]}
    with pytest.raises(AnotacionInvalida, match="esperados"):
        a_datos_por_anotador({**base, "admin": [_r("f1", "x")]}, esperados=["A", "B"])        # un `admin` inesperado
    with pytest.raises(AnotacionInvalida, match="repetido"):
        a_datos_por_anotador({"A": [_r("f1", "x"), _r("f1", "y")], "B": [_r("f1", "x")]})
    with pytest.raises(AnotacionInvalida, match="no cubre"):
        a_datos_por_anotador({"A": [_r("f1", "x"), _r("f2", "x")], "B": [_r("f1", "x")]})   # sin asignación, todos cubren lo mismo
    with pytest.raises(AnotacionInvalida, match="no tiene"):
        a_datos_por_anotador({"A": [{"frag_id": "f1", "annotator_id": "A"}], "B": [_r("f1", "x")]})


def test_a_datos_por_anotador_acepta_otro_campo_y_alimenta_el_alfa():
    por = {"A": [_r("f1", "si", "es_obligacion"), _r("f2", "no", "es_obligacion")],
           "B": [_r("f1", "si", "es_obligacion"), _r("f2", "si", "es_obligacion")]}
    d = a_datos_por_anotador(por, campo="es_obligacion")
    assert alpha_krippendorff_nominal(d)["n_unidades_pareables"] == 2


# ------------------------------------------------------------------ distancia MASI y α de Krippendorff con MASI
def test_distancia_masi_en_los_cuatro_casos_de_passonneau():
    assert distancia_masi({"a"}, {"a"}) == 0.0                                     # iguales
    assert distancia_masi({"a"}, {"b"}) == 1.0                                     # disjuntos
    assert distancia_masi({"a"}, {"a", "b"}) == pytest.approx(1 - (1 / 2) * (2 / 3))        # uno contiene al otro: J = 1/2, M = 2/3
    assert distancia_masi({"a", "b"}, {"b", "c"}) == pytest.approx(1 - (1 / 3) * (1 / 3))   # se solapan sin contenerse: J = 1/3, M = 1/3
    assert distancia_masi({"a", "b", "c"}, {"a", "b"}) == pytest.approx(1 - (2 / 3) * (2 / 3))


def test_masi_es_simetrica_vale_0_y_1_en_los_extremos_y_trata_los_conjuntos_vacios():
    pares = [({"a"}, {"a", "b"}), ({"a", "b"}, {"b", "c"}), ({"x"}, {"y"}), (set(), {"a"})]
    for a, b in pares:
        assert distancia_masi(a, b) == distancia_masi(b, a) and 0.0 <= distancia_masi(a, b) <= 1.0
    assert distancia_masi(set(), set()) == 0.0 and distancia_masi(set(), {"a"}) == 1.0
    assert distancia_masi(["a", "b"], ("b", "a")) == 0.0                           # acepta listas y tuplas


def test_alfa_con_distancia_nominal_coincide_con_el_alfa_nominal_existente():
    datos = {"u1": {"A": "x", "B": "x", "C": "y"}, "u2": {"A": "y", "B": "y", "C": "y"}, "u3": {"A": "x", "B": "y", "C": None},
             "u4": {"A": "x", "B": None, "C": None}}
    nominal = alpha_krippendorff(datos, lambda c, k: 0.0 if c == k else 1.0)
    assert nominal["alpha"] == pytest.approx(alpha_krippendorff_nominal(datos)["alpha"])
    assert nominal["n_unidades_pareables"] == 3


def test_alfa_masi_acuerdo_perfecto_es_1_y_un_ejemplo_calculado_a_mano_es_0():
    perfecto = {"u1": {"A": {"op"}, "B": {"op"}}, "u2": {"A": {"op", "reg"}, "B": {"op", "reg"}}, "u3": {"A": {"usr"}, "B": {"usr"}}}
    assert alpha_krippendorff_masi(perfecto)["alpha"] == pytest.approx(1.0)
    # u1 = ({a}, {a}); u2 = ({a}, {a,b}). Coincidencias: o(A,A) = 2, o(A,Y) = o(Y,A) = 1; n = 4; n_A = 3, n_Y = 1; d(A,Y) = 2/3
    # Do = 2·(2/3)/4 = 1/3; De = 2·(3·1·2/3)/(4·3) = 1/3  ->  α = 1 − (1/3)/(1/3) = 0
    r = alpha_krippendorff_masi({"u1": {"A": {"a"}, "B": {"a"}}, "u2": {"A": {"a"}, "B": {"a", "b"}}})
    assert r["alpha"] == pytest.approx(0.0, abs=1e-12) and r["n_unidades_pareables"] == 2 and r["n_valores"] == 4


def test_alfa_masi_da_credito_al_acuerdo_parcial_que_el_nominal_no_da():
    datos = {f"u{i}": {"A": {"op"}, "B": {"op", "reg"}} for i in range(3)}
    datos.update({f"v{i}": {"A": {"reg"}, "B": {"reg"}} for i in range(3)})
    datos.update({f"w{i}": {"A": {"op"}, "B": {"op"}} for i in range(3)})
    nominal = alpha_krippendorff_nominal({u: {a: (None if v is None else tuple(sorted(v))) for a, v in d.items()} for u, d in datos.items()})
    masi = alpha_krippendorff_masi(datos)
    assert masi["alpha"] > nominal["alpha"]


def test_alfa_masi_ignora_faltantes_y_unidades_de_una_sola_valoracion():
    datos = {"u1": {"A": {"op"}, "B": {"op"}, "C": None}, "u2": {"A": {"reg"}, "B": None, "C": None}, "u3": {"A": {"op"}, "B": {"reg"}, "C": {"reg"}}}
    r = alpha_krippendorff_masi(datos)
    assert r["n_unidades_pareables"] == 2 and r["n_valores"] == 5
    assert math.isnan(alpha_krippendorff_masi({"u": {"A": {"a"}, "B": None}})["alpha"])


def test_la_tabla_de_desacuerdos_agrega_justificacion_y_escalar_a_tutor_vacias():
    datos = {"u1": {"A": "x", "B": "y", "C": None}, "u2": {"A": "x", "B": "x", "C": None}}
    t = tabla_desacuerdos(datos, {"u1": ("A", "B")})
    assert list(t.columns)[-2:] == ["justificacion", "escalar_a_tutor"]
    assert t.iloc[0].justificacion is None and not t.iloc[0].escalar_a_tutor and t.iloc[0].tercero_sugerido == "C"
    assert list(tabla_desacuerdos({"u": {"A": "x", "B": "x"}}).columns)[-2:] == ["justificacion", "escalar_a_tutor"]


def test_la_tabla_de_desacuerdos_acepta_conjuntos_como_frozenset():
    datos = {"u1": {"A": frozenset({"op"}), "B": frozenset({"op", "reg"}), "C": frozenset({"op"})}}
    t = tabla_desacuerdos(datos)
    assert t.iloc[0].patron == "2 contra 1" and t.iloc[0].mayoria == frozenset({"op"})


# ------------------------------------------------------------------ acuerdo en dos pasos
def _piloto(acuerdo: bool):
    """9 fragmentos, 3 anotadores. f1-f4 los tres dicen «si»; f5 dos «si» y un «no»; f6-f9 los tres «no»."""
    es = {"f1": dict(A="si", B="si", C="si"), "f2": dict(A="si", B="si", C="si"), "f3": dict(A="si", B="si", C="si"),
          "f4": dict(A="si", B="si", C="si"), "f5": dict(A="si", B="si", C="no"), "f6": dict(A="no", B="no", C="no"),
          "f7": dict(A="no", B="no", C="no"), "f8": dict(A="no", B="no", C="no"), "f9": dict(A="no", B="no", C="no")}
    if acuerdo:
        tipo = {"f1": dict(A="mandato", B="mandato", C="mandato"), "f2": dict(A="prohibicion", B="prohibicion", C="prohibicion"),
                "f3": dict(A="habilitacion", B="habilitacion", C="habilitacion"), "f4": dict(A="mandato", B="mandato", C="mandato"),
                "f5": dict(A="mandato", B="mandato", C=None)}
    else:
        tipo = {"f1": dict(A="mandato", B="prohibicion", C="habilitacion"), "f2": dict(A="prohibicion", B="habilitacion", C="mandato"),
                "f3": dict(A="habilitacion", B="mandato", C="prohibicion"), "f4": dict(A="mandato", B="prohibicion", C="habilitacion"),
                "f5": dict(A="mandato", B="mandato", C=None)}
    dest = {u: {a: {"operador"} for a in "ABC"} for u in ["f1", "f2", "f3", "f4"]}
    dest["f2"] = {"A": {"operador"}, "B": {"operador", "regulador"}, "C": {"operador"}}
    return es, tipo, dest


def test_acuerdo_dos_pasos_con_buen_acuerdo_no_pide_segunda_ronda():
    es, tipo, dest = _piloto(True)
    r = acuerdo_dos_pasos(es, tipo, dest)
    assert r["paso_2"]["n_fragmentos"] == 4 and r["fragmentos_fuera_del_paso_2"] == ["f5", "f6", "f7", "f8", "f9"]
    assert r["kappa_de_fleiss"]["tipo"] == pytest.approx(1.0) and r["kappa_de_fleiss"]["es_obligacion"] < 1.0
    assert 0.0 <= r["paso_2"]["alpha_masi_destinatarios"]["alpha"] <= 1.0
    assert len(r["paso_1"]["cohen_por_pareja"]) == 3
    assert r["por_debajo_del_umbral"] == [] and r["requiere_segunda_ronda"] is False


def test_acuerdo_dos_pasos_con_desacuerdo_en_el_tipo_pide_segunda_ronda():
    es, tipo, dest = _piloto(False)
    r = acuerdo_dos_pasos(es, tipo, dest)
    assert r["kappa_de_fleiss"]["tipo"] < 0.70 and "tipo" in r["por_debajo_del_umbral"] and r["requiere_segunda_ronda"] is True


def test_acuerdo_dos_pasos_solo_usa_en_el_paso_2_los_fragmentos_que_todos_marcaron_como_obligacion():
    es, tipo, dest = _piloto(True)
    tipo["f6"] = dict(A="mandato", B="prohibicion", C="habilitacion")                 # f6 no es obligación: no debe contar
    tipo["f5"] = dict(A="mandato", B="prohibicion", C="habilitacion")                 # f5 tiene un «no»: tampoco
    r = acuerdo_dos_pasos(es, tipo, dest)
    assert r["kappa_de_fleiss"]["tipo"] == pytest.approx(1.0) and r["paso_2"]["n_fragmentos"] == 4


def test_acuerdo_dos_pasos_sin_fragmentos_para_el_paso_2_cuenta_como_no_cumple():
    es = {"f1": dict(A="no", B="no", C="no"), "f2": dict(A="si", B="no", C="no")}
    r = acuerdo_dos_pasos(es, {}, {})
    assert r["paso_2"]["n_fragmentos"] == 0 and r["requiere_segunda_ronda"] is True


def test_el_destinatario_vacio_cuenta_como_una_categoria_mas():
    assert normalizar_destinatarios(None) == frozenset({DESTINATARIO_VACIO})
    assert normalizar_destinatarios(set()) == frozenset({DESTINATARIO_VACIO}) == normalizar_destinatarios([""])
    assert normalizar_destinatarios({"operador", None}) == frozenset({"operador", DESTINATARIO_VACIO})
    # un anotador que deja vacío y otro que pone «operador» DESACUERDAN (distancia MASI 1), no se ignora el vacío
    assert distancia_masi(normalizar_destinatarios(set()), normalizar_destinatarios({"operador"})) == 1.0
    assert distancia_masi(normalizar_destinatarios(None), normalizar_destinatarios(set())) == 0.0


def test_acuerdo_dos_pasos_cuenta_el_vacio_como_categoria_en_los_destinatarios():
    es, tipo, dest = _piloto(True)
    todos_vacios = {u: {a: set() for a in "ABC"} for u in ["f1", "f2", "f3", "f4"]}          # los tres dejan vacío: acuerdo perfecto
    assert acuerdo_dos_pasos(es, tipo, todos_vacios)["paso_2"]["alpha_masi_destinatarios"]["n_unidades_pareables"] == 4
    mezcla = {u: {"A": set(), "B": {"operador"}, "C": set()} for u in ["f1", "f2", "f3", "f4"]}
    a = acuerdo_dos_pasos(es, tipo, mezcla)["paso_2"]["alpha_masi_destinatarios"]
    assert a["n_unidades_pareables"] == 4 and a["alpha"] < 1.0


def test_conteo_por_anotador_para_el_subtipo_descriptivo():
    datos = {"f1": {"A": "constitutiva", "B": "constitutiva", "C": None}, "f2": {"A": "constitutiva", "B": None, "C": None},
             "f3": {"A": None, "B": None, "C": None}}
    t = conteo_por_anotador(datos)
    assert t.loc["constitutiva", "A"] == 2 and t.loc["constitutiva", "B"] == 1 and t.loc["constitutiva", "C"] == 0
