"""Líneas base de la Tarea A (reglas + TF-IDF): todo con ejemplos sintéticos, ningún dato real del gold."""
from __future__ import annotations

import pytest

from src.train import baseline as B


def test_clasificar_reglas_devuelve_una_clase_valida_de_tarea_a():
    assert B.clasificar_reglas("El prestador debera presentar un informe anual.") == "OBLIGACION"
    assert B.clasificar_reglas("Se prohibe la instalacion de redes sin autorizacion.") == "PROHIBICION"
    assert B.clasificar_reglas("El usuario podra solicitar la portabilidad de su numero.") == "PERMISO"
    assert B.clasificar_reglas("Un texto sin ningun marcador deontico reconocible.") == "NINGUNA"


def test_entrenar_tfidf_logreg_aprende_un_caso_separable_a_mano():
    # Vocabulario deliberadamente disjunto por clase: un clasificador razonable debe separarlas sin ambiguedad.
    textos = [
        "debera presentar el informe", "debera cumplir el plazo", "estan obligados a reportar",
        "se prohibe el acceso", "queda prohibido el uso", "no podra operar sin permiso",
        "podra solicitar el cambio", "el usuario puede requerir el servicio",
    ] * 4
    etiquetas = (["OBLIGACION"] * 3 + ["PROHIBICION"] * 3 + ["PERMISO"] * 2) * 4
    pipe = B.entrenar_tfidf(textos, etiquetas, modelo="logreg", semilla=0)
    pred = B.predecir_tfidf(pipe, ["debera presentar el informe", "se prohibe el acceso", "podra solicitar el cambio"])
    assert pred == ["OBLIGACION", "PROHIBICION", "PERMISO"]


def test_entrenar_tfidf_svm_tambien_funciona():
    textos = ["debera reportar", "debera informar", "se prohibe operar", "queda prohibido"] * 5
    etiquetas = (["OBLIGACION", "OBLIGACION", "PROHIBICION", "PROHIBICION"]) * 5
    pipe = B.entrenar_tfidf(textos, etiquetas, modelo="svm", semilla=1)
    assert B.predecir_tfidf(pipe, ["debera reportar"]) == ["OBLIGACION"]
    assert B.predecir_tfidf(pipe, ["se prohibe operar"]) == ["PROHIBICION"]


def test_entrenar_tfidf_rechaza_una_sola_clase():
    with pytest.raises(ValueError):
        B.entrenar_tfidf(["a", "b", "c"], ["OBLIGACION", "OBLIGACION", "OBLIGACION"])


def test_entrenar_tfidf_rechaza_modelo_desconocido():
    with pytest.raises(ValueError):
        B.entrenar_tfidf(["a", "b"], ["OBLIGACION", "PERMISO"], modelo="random_forest")


def test_entrenar_tfidf_rechaza_largos_distintos():
    with pytest.raises(ValueError):
        B.entrenar_tfidf(["a", "b", "c"], ["OBLIGACION", "PERMISO"])
