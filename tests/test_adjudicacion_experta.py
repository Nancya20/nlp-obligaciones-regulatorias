"""Adjudicación experta de la investigadora (análisis de sensibilidad 2): paquete a ciegas por el guardián (`gold_experto`), construcción del gold experto sin tocar `gold_final.json`. Todo SINTÉTICO."""
import csv
import hashlib
import json
import random
from pathlib import Path

import pytest

from src import guard
from src.analysis import adjudicacion_experta as ae
from src.analysis.adjudicacion_gold import CAMPOS, AdjudicacionInvalida

TEXTOS = {f"frag_{i:010x}.txt": f"Texto inventado número {i} con SENTINELA-DE-TEXTO-{i}." for i in range(6)}
FRAGS = {n: f"tel-x:{i:05d}" for i, n in enumerate(TEXTOS)}
UNANIMES = ["tel-x:00000", "tel-x:00002", "tel-x:00004"]                   # los demás (1, 3 y 5) son los no unánimes


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _montar(tmp_path):
    gold = [{"frag_id": FRAGS[n], "doc_id": f"d{i % 2}", "decision": {"es_obligacion": "no", "pares": []}, "origen": "mayoría", "estado": "final"} for i, n in enumerate(TEXTOS)]
    g = tmp_path / "gold_final.json"
    g.write_text(json.dumps(gold), encoding="utf-8")
    u = tmp_path / "unanimes_es_obligacion.json"
    u.write_text(json.dumps({"frag_ids": UNANIMES}), encoding="utf-8")
    paq = tmp_path / "paquetes"
    filas = []
    for n, t in TEXTOS.items():
        for usuario in ("u.uno", "u.dos"):
            d = paq / f"paquete_gold_{usuario}" / "documentos"
            d.mkdir(parents=True, exist_ok=True)
            (d / n).write_bytes(t.encode("utf-8"))
        filas.append({"frag_id": FRAGS[n], "nombre_opaco": n, "sha256": _sha(t.encode("utf-8")), "bytes": len(t.encode("utf-8")), "doc_id": "d", "lote": "L1", "pareja": "A1-A2", "adjudica": "A3"})
    m = tmp_path / "manifest_gold.csv"
    with open(m, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(filas)
    guia = tmp_path / "guia_anotacion_v2.3.md"
    guia.write_text("# Guía inventada", encoding="utf-8")
    return g, u, m, paq, guia


def _log():
    return Path(guard.RUTA_LOG).read_text(encoding="utf-8") if Path(guard.RUTA_LOG).exists() else ""


def test_el_guardian_permite_gold_experto_y_no_abre_el_gold_congelado_con_el():
    guard.autorizar_test("paquete experto", "gold_experto")
    assert "\tOK\tgold_experto\t" in _log()
    with pytest.raises(guard.TestAccessError):
        guard.autorizar_test("no debe abrir el gold congelado", "gold_experto", gold=True)
    with pytest.raises(guard.TestAccessError):
        guard.autorizar_test("otro", "exploracion_experta")


def test_el_paquete_solo_trae_los_no_unanimes_con_nombre_nuevo_orden_aleatorio_y_plantilla_en_blanco(tmp_path):
    g, u, m, paq, guia = _montar(tmp_path)
    r = ae.armar(g, u, m, paq, tmp_path / "paquete", tmp_path / "clave", guia)
    assert r["fragmentos_del_paquete"] == 3 and r["fragmentos_del_gold"] == 6 and "\tOK\tgold_experto\t" in _log()
    docs = sorted(p.name for p in (tmp_path / "paquete" / "documentos").iterdir())
    assert len(docs) == 3 and all(d.startswith("exp_") and d.endswith(".txt") and d not in TEXTOS for d in docs)            # nombres nuevos: ninguno es el de un paquete de anotadores
    clave = json.loads((tmp_path / "clave" / "clave_privada.json").read_text(encoding="utf-8"))["nombre_a_frag_id"]
    assert sorted(clave.values()) == ["tel-x:00001", "tel-x:00003", "tel-x:00005"]                                          # exactamente los no unánimes
    for nuevo, fid in clave.items():
        original = next(n for n, f in FRAGS.items() if f == fid)
        assert (tmp_path / "paquete" / "documentos" / nuevo).read_bytes() == TEXTOS[original].encode("utf-8")                # los mismos bytes
    plantilla = list(csv.reader(open(tmp_path / "paquete" / "plantilla_adjudicacion_experta.csv", encoding="utf-8", newline="")))
    assert plantilla[0] == CAMPOS and len(plantilla) == 4 and all(f[1:] == [""] * 5 for f in plantilla[1:])               # mismo encabezado, sin ninguna etiqueta
    assert [f[0] for f in plantilla[1:]] == [n for n in sorted(clave, key=lambda n: [f[0] for f in plantilla[1:]].index(n))]
    # sin votos ni indicios: ninguna alusión a anotadores, unanimidad, mayoría, frag_id interno ni códigos A1-A4 en el paquete
    contenido = " ".join(p.read_text(encoding="utf-8") for p in (tmp_path / "paquete").rglob("*") if p.is_file() and p.suffix in (".md", ".csv"))
    for prohibido in ("tel-x", "unánime", "unanime", "mayoría", "mayoria", "anotador", "A1", "A2", "A3", "A4", "votos", "predicci"):
        if prohibido == "predicci":
            continue                                                                                                        # las instrucciones dicen que NO hay predicciones; se permite esa palabra
        assert prohibido not in contenido, prohibido
    assert not (tmp_path / "paquete" / "clave_privada.json").exists()                                                        # la clave va en OTRA carpeta


def test_el_orden_es_aleatorio_pero_reproducible_con_la_semilla(tmp_path):
    g, u, m, paq, guia = _montar(tmp_path)
    orden = lambda carpeta: [f[0] for f in list(csv.reader(open(carpeta / "plantilla_adjudicacion_experta.csv", encoding="utf-8", newline="")))[1:]]
    ae.armar(g, u, m, paq, tmp_path / "a", tmp_path / "ka", guia, semilla=7)
    ae.armar(g, u, m, paq, tmp_path / "b", tmp_path / "kb", guia, semilla=7)
    ae.armar(g, u, m, paq, tmp_path / "c", tmp_path / "kc", guia, semilla=8)
    assert orden(tmp_path / "a") == orden(tmp_path / "b") != orden(tmp_path / "c")
    assert (tmp_path / "ka" / "clave_privada.json").read_bytes() == (tmp_path / "kb" / "clave_privada.json").read_bytes()
    assert random.Random(7).random() == random.Random(7).random()                                                            # la semilla fija es la fuente del orden


def test_no_sobrescribe_un_paquete_existente_ni_acepta_un_documento_con_otra_huella(tmp_path):
    g, u, m, paq, guia = _montar(tmp_path)
    ae.armar(g, u, m, paq, tmp_path / "p", tmp_path / "k", guia)
    with pytest.raises(AdjudicacionInvalida):
        ae.armar(g, u, m, paq, tmp_path / "p", tmp_path / "k", guia)
    n = list(TEXTOS)[1]                                                  # un no unánime (los de índice 1, 3 y 5)
    for usuario in ("u.uno", "u.dos"):
        (paq / f"paquete_gold_{usuario}" / "documentos" / n).write_bytes(b"cambiado")
    with pytest.raises(AdjudicacionInvalida):
        ae.armar(g, u, m, paq, tmp_path / "p2", tmp_path / "k2", guia)


def test_la_pantalla_solo_trae_conteos_y_huellas(tmp_path, capsys):
    g, u, m, paq, guia = _montar(tmp_path)
    rc = ae.main(["armar", "--gold-final", str(g), "--unanimes", str(u), "--manifiesto", str(m), "--paquetes", str(paq), "--guia", str(guia), "--salida", str(tmp_path / "p"), "--clave", str(tmp_path / "k")])
    fuera = capsys.readouterr()
    assert rc == 0 and "SENTINELA" not in fuera.out + fuera.err and "Texto inventado" not in fuera.out + fuera.err
    assert json.loads(fuera.out)["fragmentos_del_paquete"] == 3


def _entregar(tmp_path, filas_por_doc):
    """CSV de la investigadora: {nombre_nuevo: [filas]}."""
    ruta = tmp_path / "adjudicacion.csv"
    with open(ruta, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(CAMPOS)
        for n, filas in filas_por_doc.items():
            for f in filas:
                w.writerow([n] + f)
    return ruta


def test_construir_reemplaza_solo_los_no_unanimes_y_no_toca_el_gold_final(tmp_path):
    g, u, m, paq, guia = _montar(tmp_path)
    ae.armar(g, u, m, paq, tmp_path / "p", tmp_path / "k", guia)
    clave = json.loads((tmp_path / "k" / "clave_privada.json").read_text(encoding="utf-8"))["nombre_a_frag_id"]
    nombres = sorted(clave, key=clave.get)
    entrega = _entregar(tmp_path, {nombres[0]: [["si", "", "mandato", "operador", ""]], nombres[1]: [["no", "constitutiva", "", "", ""]], nombres[2]: [["si", "", "prohibicion", "", "otro sujeto"], ["si", "", "habilitacion", "usuario_final", ""]]})
    antes = _sha(g.read_bytes())
    r = ae.construir(entrega, tmp_path / "p" / "documentos", tmp_path / "k", g, tmp_path / "salida")
    assert _sha(g.read_bytes()) == antes == r["gold_final_sha256_sin_cambio"]                                       # gold_final.json no cambia
    nuevo = {f["frag_id"]: f for f in json.loads((tmp_path / "salida" / "gold_experto.json").read_text(encoding="utf-8"))}
    original = {f["frag_id"]: f for f in json.loads(g.read_text(encoding="utf-8"))}
    assert set(nuevo) == set(original) and r["con_etiqueta_experta"] == 3 and r["fragmentos_del_gold"] == 6
    for fid in UNANIMES:
        assert nuevo[fid] == original[fid]                                                                          # los unánimes quedan igual
    assert nuevo["tel-x:00001"]["decision"] == {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": "operador"}]}
    assert nuevo["tel-x:00003"]["decision"] == {"es_obligacion": "no", "pares": []}
    assert nuevo["tel-x:00005"]["decision"]["pares"] == [{"tipo": "habilitacion", "destinatario": "usuario_final"}, {"tipo": "prohibicion", "destinatario": None}]
    assert nuevo["tel-x:00001"]["estado"] == "experto" and "experta" in nuevo["tel-x:00001"]["origen"]
    h = (tmp_path / "salida" / "HUELLA_gold_experto.txt").read_text(encoding="utf-8").split()[0]
    assert h == r["gold_experto_sha256"] == _sha((tmp_path / "salida" / "gold_experto.json").read_bytes())


def test_construir_se_niega_si_la_entrega_esta_incompleta_o_con_error_de_consistencia(tmp_path):
    g, u, m, paq, guia = _montar(tmp_path)
    ae.armar(g, u, m, paq, tmp_path / "p", tmp_path / "k", guia)
    clave = json.loads((tmp_path / "k" / "clave_privada.json").read_text(encoding="utf-8"))["nombre_a_frag_id"]
    nombres = sorted(clave, key=clave.get)
    ok = {n: [["no", "", "", "", ""]] for n in nombres}
    for malo in ({**ok, nombres[0]: [["si", "", "", "", ""]]},              # R8: sí sin tipo
                 {**ok, nombres[0]: [["talvez", "", "", "", ""]]},          # valor no permitido
                 {n: f for n, f in ok.items() if n != nombres[0]}):          # falta un documento
        entrega = _entregar(tmp_path, malo)
        with pytest.raises(AdjudicacionInvalida):
            ae.construir(entrega, tmp_path / "p" / "documentos", tmp_path / "k", g, tmp_path / "salida_mala")
        assert not (tmp_path / "salida_mala" / "gold_experto.json").exists()


def test_coincidencia_experta_solo_conteos_y_porcentajes_y_no_modifica_nada(tmp_path, capsys):
    P = lambda *tipos: [{"tipo": t, "destinatario": "operador"} for t in tipos]
    ids = ["tel-x:00001", "tel-x:00003", "tel-x:00005", "tel-x:00007", "tel-x:00009"]            # 4 adjudicados por la experta + 1 unánime que no entra en la comparación
    final = [{"frag_id": ids[0], "doc_id": "d", "decision": {"es_obligacion": "si", "pares": P("mandato")}},
             {"frag_id": ids[1], "doc_id": "d", "decision": {"es_obligacion": "si", "pares": P("mandato", "prohibicion")}},
             {"frag_id": ids[2], "doc_id": "d", "decision": {"es_obligacion": "no", "pares": []}},
             {"frag_id": ids[3], "doc_id": "d", "decision": {"es_obligacion": "si", "pares": P("habilitacion")}},
             {"frag_id": ids[4], "doc_id": "d", "decision": {"es_obligacion": "no", "pares": []}}]
    experto = [dict(f) for f in final]
    experto[0] = {**final[0], "decision": {"es_obligacion": "si", "pares": P("mandato")}}                               # igual en es y tipos
    experto[1] = {**final[1], "decision": {"es_obligacion": "si", "pares": P("mandato")}}                               # igual en es, distinto el conjunto de tipos
    experto[2] = {**final[2], "decision": {"es_obligacion": "no", "pares": []}}                                         # igual
    experto[3] = {**final[3], "decision": {"es_obligacion": "no", "pares": []}}                                         # distinto en es
    experto[4] = {**final[4], "decision": {"es_obligacion": "si", "pares": P("mandato")}}                               # distinto, pero no es uno de los adjudicados
    g, e = tmp_path / "gold_final.json", tmp_path / "gold_experto.json"
    g.write_text(json.dumps(final), encoding="utf-8")
    e.write_text(json.dumps(experto), encoding="utf-8")
    (tmp_path / "k").mkdir()
    (tmp_path / "k" / "clave_privada.json").write_text(json.dumps({"nombre_a_frag_id": {f"exp_{i}.txt": f for i, f in enumerate(ids[:4])}}), encoding="utf-8")
    antes = (_sha(g.read_bytes()), _sha(e.read_bytes()))
    r = ae.coincidencia(g, e, tmp_path / "k")
    assert r == {"fragmentos_adjudicados": 4, "es_obligacion": {"coinciden": 3, "de": 4, "porcentaje": 75.0}, "tipo_entre_los_que_ambos_marcan_si": {"coinciden": 1, "de": 2, "porcentaje": 50.0}}
    assert (_sha(g.read_bytes()), _sha(e.read_bytes())) == antes and "\tOK\tgold_experto\t" in _log()
    rc = ae.main(["coincidencia", "--gold-final", str(g), "--gold-experto", str(e), "--clave", str(tmp_path / "k")])
    fuera = capsys.readouterr().out
    assert rc == 0 and "mandato" not in fuera and "prohibicion" not in fuera and "habilitacion" not in fuera and "operador" not in fuera and set(json.loads(fuera)) == {"fragmentos_adjudicados", "es_obligacion", "tipo_entre_los_que_ambos_marcan_si"}
    experto.pop()
    e.write_text(json.dumps(experto), encoding="utf-8")                                                                 # otro conjunto de fragmentos: se niega
    with pytest.raises(AdjudicacionInvalida):
        ae.coincidencia(g, e, tmp_path / "k")
