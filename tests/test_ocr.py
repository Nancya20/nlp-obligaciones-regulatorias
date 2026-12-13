from src.corpus.ocr import estado_ocr, fusionar, parsear_tsv

CAB = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"


def _fila(b, p, l, w, conf, txt, nivel=5):
    return f"{nivel}\t1\t{b}\t{p}\t{l}\t{w}\t0\t0\t10\t10\t{conf}\t{txt}"


def test_tsv_reconstruye_texto_confianza_y_palabras_criticas():
    tsv = "\n".join([CAB, _fila(1, 1, 0, 0, -1, "", nivel=4),
                      _fila(1, 1, 1, 1, 96.5, "Los"), _fila(1, 1, 1, 2, 95.0, "prestadores"),
                      _fila(1, 1, 2, 1, 45.0, "no"), _fila(1, 1, 2, 2, 88.0, "podrán"),
                      _fila(2, 1, 1, 1, 92.0, "Otro")])
    r = parsear_tsv(tsv, umbral_critica=90)
    assert r["texto"] == "Los prestadores\nno podrán\n\nOtro"
    assert r["n_palabras"] == 5 and r["conf_media"] == 83.3
    assert [c["palabra"] for c in r["criticas"]] == ["no", "podrán"]         # negación y modal con confianza < 90
    assert "prestadores no podrán" in r["criticas"][0]["contexto"]


def test_palabras_criticas_seguras_no_se_listan():
    tsv = "\n".join([CAB, _fila(1, 1, 1, 1, 97.0, "no"), _fila(1, 1, 1, 2, 96.0, "podrá")])
    assert parsear_tsv(tsv, 90)["criticas"] == []


def test_estado_del_ocr_por_umbral():
    assert estado_ocr(None, 85) == "pendiente"
    assert estado_ocr({"conf_media_doc": 91.0}, 85) == "aplicado"
    assert estado_ocr({"conf_media_doc": 79.9}, 85) == "baja_confianza"
    assert estado_ocr({"conf_media_doc": 0.0, "n_paginas_ocr": 0}, 85) == "no_requerido"


def test_fusion_conserva_el_origen_por_pagina():
    res = {"paginas": [{"texto": "texto nativo", "origen": "nativo"}, {"texto": "texto ocr", "origen": "ocr"}]}
    assert fusionar(["texto nativo", ""], res) == (["texto nativo", "texto ocr"], ["nativo", "ocr"])


def test_ocr_documento_con_texto_nativo_no_llama_a_tesseract_y_marca_nativo(tmp_path):
    """Regresión: ocr_documento no importaba necesita_ocr y fallaba con NameError al primer PDF que no estaba en caché."""
    import fitz
    import pytest
    from src.config import cargar
    from src.corpus.ocr import ocr_documento, rutas_ocr
    cfg = cargar()
    exe, tessdata = rutas_ocr(cfg)
    if not (__import__("pathlib").Path(exe).exists() and (tessdata / f"{cfg['ocr']['idioma']}.traineddata").exists()):
        pytest.skip("Tesseract o spa.traineddata no están instalados en esta máquina")
    pdf = tmp_path / "nativo.pdf"
    with fitz.open() as d:
        d.new_page().insert_text((72, 72), "Los prestadores deberán reportar sus indicadores cada mes " * 6)
        d.save(str(pdf))
    with fitz.open(pdf) as d:
        nativas = [d[0].get_text()]
    res = ocr_documento(pdf, "sha_de_prueba", nativas, [0.0], cfg, tmp_path / "cache")
    assert [p["origen"] for p in res["paginas"]] == ["nativo"] and res["n_paginas_ocr"] == 0
