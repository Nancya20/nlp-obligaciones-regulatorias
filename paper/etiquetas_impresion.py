"""Mapa de ETIQUETAS DE IMPRESION de los generadores del paper (2026-11-22): los valores internos de los datos (sin tilde: `habilitacion`, `prohibicion`, `vacio`, `usuario_final`...) se IMPRIMEN con tilde y sin guion bajo.
Solo cambia lo que se imprime; los valores de los datos (JSON, gold, predicciones) no se tocan. Los generadores importan este módulo y la verificación del empaquetador (`paper_usfq/empaquetar_overleaf.py`)
rechaza un zip cuyas tablas impriman un valor interno sin tilde.
"""
BS = "\\"

ETIQUETAS = {
    "mandato": "mandato",
    "prohibicion": f"prohibici{BS}'on",
    "habilitacion": f"habilitaci{BS}'on",
    "operador": "operador",
    "regulador": "regulador",
    "usuario_final": "usuario final",
    "vacio": f"vac{BS}'io",
    "si": f"s{BS}'i",
    "no": "no",
    "dudoso": "dudoso",
    "constitutiva": "constitutiva",
    "sin_prediccion": f"sin predicci{BS}'on",
}

# encabezados abreviados para tablas estrechas (una columna del articulo mide unos 252 pt)
ABREVIADAS = {"operador": "Oper.", "regulador": "Reg.", "usuario_final": "Usuario", "vacio": f"Vac{BS}'io"}

# valores internos sin tilde que ninguna tabla debe imprimir (la verificación del empaquetador los busca como palabra suelta, fuera de \texttt, comentarios y etiquetas)
INTERNOS_SIN_TILDE = ("prohibicion", "habilitacion", "vacio", "usuario_final", "sin_prediccion")


def imprimir(valor: str) -> str:
    """Etiqueta de impresión de un valor interno; si no está en el mapa, el valor con los guiones bajos como espacios."""
    return ETIQUETAS.get(valor, str(valor).replace("_", " "))


def abreviada(valor: str) -> str:
    """Encabezado abreviado de un destinatario (o la etiqueta completa si no tiene abreviatura)."""
    return ABREVIADAS.get(valor, imprimir(valor))
