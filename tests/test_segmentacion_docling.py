"""Adaptador de Docling: se prueba con objetos de prueba, sin instalar Docling."""
from types import SimpleNamespace as NS

from src.segmentacion_jerarquica.adaptador_docling import items_a_texto
from src.segmentacion_jerarquica.parser import construir_arbol


def _it(label, text, page=1, marker=None):
    return NS(label=NS(value=label), text=text, marker=marker, prov=[NS(page_no=page)])


def test_omite_encabezados_pies_y_tablas_pero_los_cuenta():
    items = [_it("page_header", "Registro Oficial No. 5"), _it("section_header", "TÍTULO I"),
             _it("text", "Art. 1.- Objeto.- Texto."), _it("table", "a | b"), _it("page_footer", "Página 3 de 20")]
    texto, mapa, c = items_a_texto(items)
    assert texto == "TÍTULO I\nArt. 1.- Objeto.- Texto."
    assert c == {"items": 5, "omitidos_encabezado_pie": 2, "tablas": 1, "otros_omitidos": 0, "omitidos_por_etiqueta": {}}
    _, _, c2 = items_a_texto([_it("picture", "x"), _it("caption", "Figura 1"), _it("picture", "y")])
    assert c2["otros_omitidos"] == 3 and c2["omitidos_por_etiqueta"] == {"picture": 2, "caption": 1}
    assert [m["pagina"] for m in mapa] == [1, 1]


def test_list_item_recupera_su_marcador_para_que_el_parser_lo_vea_como_literal():
    items = [_it("text", "Art. 2.- Deberes.- El prestador deberá:"),
             _it("list_item", "reportar mensualmente;", marker="a)"), _it("list_item", "b) reportar anualmente.", marker="b)")]
    texto, _, _ = items_a_texto(items)
    assert texto.splitlines()[1:] == ["a) reportar mensualmente;", "b) reportar anualmente."]
    a = construir_arbol(texto, "d")
    assert [n.ruta for n in a.recorrer() if n.nivel == "literal"] == ["Art. 2 > a)", "Art. 2 > b)"]


def test_saltos_de_linea_internos_se_colapsan_y_los_vacios_se_omiten():
    texto, mapa, _ = items_a_texto([_it("text", "uno\n  dos   tres"), _it("text", "   "), _it("text", "cuatro", page=2)])
    assert texto == "uno dos tres\ncuatro" and mapa == [{"pagina": 1}, {"pagina": 2}]


def test_item_sin_prov_no_rompe():
    texto, mapa, _ = items_a_texto([NS(label="text", text="hola", marker=None, prov=[])])
    assert texto == "hola" and mapa == [{"pagina": None}]


def test_entrada_docling_verifica_split_hash_y_existencia(tmp_path):
    import hashlib
    import json

    import pandas as pd
    import pytest

    from src.segmentacion_jerarquica.arnes import DocumentoNoPermitido, exportar_entrada_docling

    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4 sintetico")
    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()

    def inv(split="train", sha_=sha, ruta=pdf):
        return pd.DataFrame([{"doc_id": "a", "split": split, "confidencial": False, "ruta_absoluta": str(ruta),
                              "sha256": sha_, "n_paginas": 3}])

    salida = tmp_path / "entrada.json"
    ent = exportar_entrada_docling(["a"], inv(), salida)
    assert json.loads(salida.read_text(encoding="utf-8")) == ent and ent["a"]["n_paginas"] == 3
    with pytest.raises(DocumentoNoPermitido):
        exportar_entrada_docling(["a"], inv(split="test"), tmp_path / "x.json")
    with pytest.raises(ValueError, match="SHA-256"):
        exportar_entrada_docling(["a"], inv(sha_="0" * 64), tmp_path / "x.json")
    with pytest.raises(FileNotFoundError):
        exportar_entrada_docling(["a"], inv(ruta=tmp_path / "no_existe.pdf"), tmp_path / "x.json")
    assert not (tmp_path / "x.json").exists()


def _inv_con_pdf(tmp_path, nombre="Ley con ñ y espacios.pdf"):
    import hashlib

    import pandas as pd

    origen = tmp_path / "origen_no_ascii"
    origen.mkdir()
    pdf = origen / nombre
    pdf.write_bytes(b"%PDF-1.4 sintetico " + nombre.encode())
    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    inv = pd.DataFrame([{"doc_id": "a", "split": "train", "confidencial": False, "ruta_absoluta": str(pdf),
                         "sha256": sha, "n_paginas": 2}])
    return inv, pdf


def test_copia_de_trabajo_usa_nombre_ascii_y_deja_el_original_intacto(tmp_path):
    from src.segmentacion_jerarquica.arnes import exportar_entrada_docling, limpiar_copias

    inv, pdf = _inv_con_pdf(tmp_path)
    trabajo = tmp_path / "trabajo"
    ent = exportar_entrada_docling(["a"], inv, tmp_path / "e.json", trabajo)
    copia = trabajo / "a.pdf"
    assert ent["a"]["pdf"] == str(copia) and str(copia).isascii() and copia.read_bytes() == pdf.read_bytes()
    assert ent["a"]["pdf_origen"] == str(pdf) and ent["a"]["copia_de_trabajo"] is True
    assert limpiar_copias(ent, trabajo) == 1
    assert not copia.exists() and not trabajo.exists() and pdf.exists()


def test_limpiar_copias_nunca_borra_un_original_ni_archivos_ajenos(tmp_path):
    from src.segmentacion_jerarquica.arnes import limpiar_copias

    trabajo = tmp_path / "trabajo"
    trabajo.mkdir()
    ajeno, original = trabajo / "otro.pdf", tmp_path / "a.pdf"
    ajeno.write_bytes(b"x")
    original.write_bytes(b"y")
    entrada = {"a": {"pdf": str(original)},                                    # sin copia_de_trabajo
               "b": {"pdf": str(original), "copia_de_trabajo": True},          # apunta fuera de trabajo/
               "c": {"pdf": str(ajeno), "copia_de_trabajo": True}}             # nombre distinto de c.pdf
    assert limpiar_copias(entrada, trabajo) == 0
    assert ajeno.exists() and original.exists() and trabajo.exists()


def test_correr_docling_borra_las_copias_al_terminar_y_tambien_si_falla(tmp_path):
    import pytest

    from src.segmentacion_jerarquica.arnes import correr_docling

    inv, pdf = _inv_con_pdf(tmp_path)
    trabajo, llamadas = tmp_path / "trabajo", []

    def ok(cmd, env):
        llamadas.append((cmd, env))
        assert (trabajo / "a.pdf").is_file()                                   # la copia existe MIENTRAS corre Docling
        return 0

    r = correr_docling(["a"], inv, python_docling=tmp_path / "py.exe", dir_trabajo=trabajo, salida=tmp_path / "salida",
                       hf_home=tmp_path / "hf", ejecutor=ok)
    assert r["codigo"] == 0 and r["copias_borradas"] == 1 and not trabajo.exists() and pdf.exists()
    cmd, env = llamadas[0]
    assert "--detener-al-primer-error" in cmd and "--calentar" in cmd and env == {"HF_HOME": str(tmp_path / "hf")}

    def roto(cmd, env):
        raise RuntimeError("Docling murió")

    with pytest.raises(RuntimeError):
        correr_docling(["a"], inv, python_docling=tmp_path / "py.exe", dir_trabajo=trabajo, salida=tmp_path / "salida",
                       hf_home=tmp_path / "hf", ejecutor=roto)
    assert not trabajo.exists() and pdf.exists()


def test_correr_docling_informa_el_error_registrado(tmp_path):
    from src.segmentacion_jerarquica.arnes import correr_docling

    inv, _ = _inv_con_pdf(tmp_path)
    salida = tmp_path / "salida"

    def falla(cmd, env):
        (salida / "meta").mkdir(parents=True)
        (salida / "meta" / "a_ERROR.txt").write_text("Traceback ... ConversionError", encoding="utf-8")
        return 1

    r = correr_docling(["a"], inv, python_docling=tmp_path / "py.exe", dir_trabajo=tmp_path / "t", salida=salida,
                       hf_home=tmp_path / "hf", ejecutor=falla)
    assert r["codigo"] == 1 and r["errores"] == [str(salida / "meta" / "a_ERROR.txt")] and r["copias_borradas"] == 1
