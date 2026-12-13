"""Revisión independiente de los 54 fragmentos: recepción, formato y análisis; todo SINTÉTICO; ni gold ni clave reales; sin texto."""
import hashlib
import json
from pathlib import Path

import pytest

from src import guard
from src.evaluacion import evaluacion_final as ef
from src.evaluacion import revision_independiente as ri

CAB = "nombre_documento,es_obligacion,subtipo_no_obligacion,tipo,destinatario,observaciones\n"
NOMBRES = {"exp_a.txt", "exp_b.txt", "exp_c.txt", "exp_d.txt"}
BUENO = CAB + "exp_a.txt,si,,mandato,operador,\nexp_a.txt,si,,prohibicion,operador,\nexp_b.txt,no,constitutiva,,,\nexp_c.txt,si,,habilitacion,regulador,\nexp_d.txt,no,,,,\n"


def test_el_formato_valido_pasa_y_cuenta_filas_y_documentos():
    v = ri.validar_formato(BUENO.encode("utf-8"), NOMBRES)
    assert v["ok"] and v["filas"] == 5 and v["documentos"] == 4 and v["errores"] == []


@pytest.mark.parametrize("malo,fragmento", [
    (CAB.replace("observaciones", "otra") + "exp_a.txt,si,,mandato,operador,\n", "cabecera"),
    (BUENO.replace("exp_d.txt,no,,,,\n", ""), "faltan 1 documentos"),
    (BUENO + "exp_z.txt,no,,,,\n", "no pertenece al paquete"),
    (BUENO.replace("exp_c.txt,si,,habilitacion", "exp_c.txt,si,,potestad"), "tipo no permitido"),
    (BUENO.replace("exp_d.txt,no,,,,", "exp_d.txt,no,,mandato,operador,"), "«no» con tipo"),
    (BUENO.replace("exp_c.txt,si,,habilitacion,regulador", "exp_c.txt,si,,,regulador"), "destinatario sin tipo"),
    (BUENO.replace("exp_c.txt,si,,habilitacion,regulador", "exp_c.txt,quizas,,habilitacion,regulador"), "fuera de si/no"),
])
def test_los_errores_de_formato_se_reportan_sin_valores_de_etiquetas(malo, fragmento):
    v = ri.validar_formato(malo.encode("utf-8"), NOMBRES)
    assert not v["ok"] and any(fragmento in e for e in v["errores"])


def test_no_utf8_se_reporta():
    assert ri.validar_formato(BUENO.encode("cp1252").replace(b"si", b"s\xed"), NOMBRES)["errores"] == ["el archivo no es UTF-8"]


def test_la_recepcion_guarda_los_bytes_sin_modificar_con_su_sha256(tmp_path):
    (tmp_path / "paq" / "documentos").mkdir(parents=True)
    for n in NOMBRES:
        (tmp_path / "paq" / "documentos" / n).write_bytes(b"x")
    f = tmp_path / "devuelto.csv"
    f.write_bytes(BUENO.encode("utf-8"))
    rec = ri.recibir(f, tmp_path / "paq")
    copia = Path(rec["copia_del_original"])
    assert copia.read_bytes() == f.read_bytes() and rec["sha256_original"] == hashlib.sha256(f.read_bytes()).hexdigest() and rec["formato_ok"] and rec["documentos"] == 4 and (copia.parent / "RECIBO.json").is_file()
    assert rec["cambios_de_formato"] == 0 and Path(rec["copia_normalizada"]).read_bytes() == f.read_bytes()                  # un archivo ya en formato no cambia


SI = lambda *t: {"es_obligacion": "si", "pares": [{"tipo": x, "destinatario": "operador"} for x in t]}
NO = {"es_obligacion": "no", "pares": []}


def test_el_analisis_cuenta_acuerdos_por_eje_y_las_cuatro_categorias():
    rev = {"a": SI("mandato"), "b": NO, "c": SI("mandato"), "d": NO, "e": SI("prohibicion")}
    pri = {"a": SI("mandato"), "b": SI("mandato"), "c": NO, "d": NO, "e": SI("mandato")}
    exp = {"a": SI("mandato"), "b": NO, "c": NO, "d": SI("mandato"), "e": SI("prohibicion")}
    r = ri.analizar_decisiones(rev, pri, exp)
    es = r["ejes"]["es_obligacion"]
    assert es["acuerdo_observado_frente_al_gold_principal"]["coinciden"] == 3 and es["acuerdo_observado_frente_a_la_adjudicacion_experta"]["coinciden"] == 3
    assert (es["coincide_con_ambos"], es["coincide_solo_con_el_gold_principal"], es["coincide_solo_con_la_adjudicacion_experta"], es["coincide_con_ninguno"]) == (2, 1, 1, 1)
    tipo = r["ejes"]["tipo"]
    assert tipo["n"] == 2 and tipo["acuerdo_observado_frente_al_gold_principal"]["coinciden"] == 1 and tipo["acuerdo_observado_frente_a_la_adjudicacion_experta"]["coinciden"] == 2     # a y e marcan «sí» las tres
    assert "advertencia" in r["kappa_cohen_es_obligacion_solo_tesis"] and r["acuerdo_adjudicacion_experta_frente_al_gold_principal_es_obligacion"]["n"] == 5


def test_el_kappa_es_solo_para_la_tesis_y_se_calcula_bien():
    assert ri._kappa(["si", "si", "no", "no"], ["si", "si", "no", "no"]) == 1.0
    assert ri._kappa(["si", "no", "si", "no"], ["si", "si", "no", "no"]) == 0.0
    assert ri._kappa([], []) is None


def test_el_comando_analizar_pasa_por_el_guardian_y_no_imprime_nombres(tmp_path, capsys):
    nombres = {"exp_a.txt": "f1", "exp_b.txt": "f2", "exp_c.txt": "f3", "exp_d.txt": "f4"}
    clave = tmp_path / "clave.json"
    clave.write_text(json.dumps({"semilla": 1, "n": 4, "nombre_a_frag_id": nombres}), encoding="utf-8")
    g = [{"frag_id": "f1", "doc_id": "d", "decision": SI("mandato", "prohibicion")}, {"frag_id": "f2", "doc_id": "d", "decision": NO}, {"frag_id": "f3", "doc_id": "d", "decision": SI("habilitacion")}, {"frag_id": "f4", "doc_id": "d", "decision": NO}]
    (tmp_path / "g.json").write_text(json.dumps(g), encoding="utf-8")
    (tmp_path / "e.json").write_text(json.dumps(g), encoding="utf-8")
    rec = tmp_path / "rec.csv"
    rec.write_bytes(BUENO.encode("utf-8"))
    assert ri.main(["analizar", "--recibido", str(rec), "--clave", str(clave), "--gold-final", str(tmp_path / "g.json"), "--gold-experto", str(tmp_path / "e.json"), "--salida", str(tmp_path / "s")]) == 0
    pantalla = capsys.readouterr().out
    assert "exp_" not in pantalla and "f1" not in pantalla
    assert "\tOK\tanalisis_post_eval\t" in Path(guard.RUTA_LOG).read_text(encoding="utf-8")
    salida = json.loads((tmp_path / "s" / "revision_independiente.json").read_text(encoding="utf-8"))
    assert salida["ejes"]["es_obligacion"]["acuerdo_observado_frente_al_gold_principal"]["coinciden"] == 4 and "exp_" not in json.dumps(salida)


def test_si_el_formato_es_invalido_no_se_analiza_ni_se_corrige(tmp_path):
    clave = tmp_path / "clave.json"
    clave.write_text(json.dumps({"nombre_a_frag_id": {"exp_a.txt": "f1"}}), encoding="utf-8")
    rec = tmp_path / "rec.csv"
    rec.write_bytes((CAB + "exp_a.txt,quizas,,,,\n").encode("utf-8"))
    (tmp_path / "g.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ef.EvaluacionNoAutorizada):
        ri.analizar(rec, clave, tmp_path / "g.json", tmp_path / "g.json", tmp_path / "s")


ANSI = ("nombre_documento;es_obligacion;subtipo_no_obligacion;tipo;destinatario;observaciones\r\nEXP_A.txt ; Sí ;;Prohibición; Operador ;Texto Libre ñ\r\n"
        "exp_b.txt;NO; Constitutiva;;;\r\nexp_c.txt;Si;;HABILITACIÓN;Regulador;\r\nexp_d.txt;no;;;;\r\n").encode("cp1252")
N2 = {"exp_a.txt", "exp_b.txt", "exp_c.txt", "exp_d.txt"}


def test_la_normalizacion_de_formato_cubre_codificacion_separador_espacios_mayusculas_y_tildes():
    texto, cambios = ri.normalizar_formato(ANSI, N2)
    filas = [l.split(",") for l in texto.splitlines()]
    assert filas[1] == ["exp_a.txt", "si", "", "prohibicion", "operador", "Texto Libre ñ"]          # observaciones intactas
    assert filas[2][1:5] == ["no", "constitutiva", "", ""] and filas[3][1:5] == ["si", "", "habilitacion", "regulador"]
    assert "codificación: ANSI (cp1252) -> UTF-8" in cambios and "separador: punto y coma -> coma" in cambios
    assert any("'Prohibición' -> 'prohibicion'" in c for c in cambios) and any("' Sí ' -> 'si'" in c for c in cambios)
    assert ri.validar_formato(texto.encode("utf-8"), N2)["ok"]
    assert ri.normalizar_formato(texto.encode("utf-8"), N2)[0] == texto and ri.normalizar_formato(texto.encode("utf-8"), N2)[1] == []        # idempotente


def test_el_bom_se_registra_y_un_valor_ambiguo_es_un_error_no_se_mapea():
    texto, cambios = ri.normalizar_formato(b"\xef\xbb\xbf" + BUENO.encode("utf-8"), NOMBRES)
    assert "codificación: UTF-8 con BOM -> UTF-8 sin BOM" in cambios and ri.validar_formato(texto.encode("utf-8"), NOMBRES)["ok"]
    malo = BUENO.replace("exp_c.txt,si,,habilitacion", "exp_c.txt,si,,Habilitación o mandato")
    t2, c2 = ri.normalizar_formato(malo.encode("utf-8"), NOMBRES)
    assert "Habilitación o mandato" in t2 and not any("Habilitación o mandato" in c for c in c2)          # no se interpreta: queda tal cual
    assert any("tipo no permitido" in e for e in ri.validar_formato(t2.encode("utf-8"), NOMBRES)["errores"])


def test_la_recepcion_de_un_archivo_ansi_deja_el_original_intacto_con_diff_y_normalizado(tmp_path):
    (tmp_path / "paq" / "documentos").mkdir(parents=True)
    for n in N2:
        (tmp_path / "paq" / "documentos" / n).write_bytes(b"x")
    f = tmp_path / "devuelto.csv"
    f.write_bytes(ANSI)
    rec = ri.recibir(f, tmp_path / "paq")
    orig, norm = Path(rec["copia_del_original"]), Path(rec["copia_normalizada"])
    assert orig.read_bytes() == ANSI and rec["sha256_original"] == hashlib.sha256(ANSI).hexdigest() and rec["sha256_normalizado"] == hashlib.sha256(norm.read_bytes()).hexdigest()
    assert rec["formato_ok"] and rec["cambios_de_formato"] >= 8
    diff = next(orig.parent.glob("DIFF_normalizacion_*.txt")).read_text(encoding="utf-8")
    assert "codificación: ANSI (cp1252) -> UTF-8" in diff and "'Prohibición' -> 'prohibicion'" in diff
