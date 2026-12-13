"""Paquetes de adjudicación del gold y lector de la plantilla CSV rellenada.

Diseño (decisión de la investigadora, 2026-11-16, antes de ver etiquetas): la adjudicación es **a ciegas** (el adjudicador no ve las etiquetas de la pareja), **desde cero** (etiqueta cada fragmento como si lo
anotara por primera vez), **en CSV** (no en INCEpTION) y **su etiqueta es un voto de la mayoría de tres por eje** (decisión del 2026-11-17; ver `integracion_gold.py`; el texto original decía «su etiqueta es la final»). **Ningún adjudicador recibe fragmentos que él mismo anotó**: el adjudicador de cada lote es un anotador que no está en la pareja
(`manifest_gold.csv`), y aquí se comprueba además por fragmento antes de armar nada.

`armar`: para cada adjudicador, un paquete con los documentos `frag_….txt` a adjudicar (los mismos nombres opacos de los paquetes de la pareja; el texto se copia, byte a byte, del paquete de uno de los dos
anotadores del fragmento), la plantilla CSV para rellenar, la guía y la hoja rápida, el instructivo del CSV, el LEEME y `SHA256SUMS.txt`; ZIP `paquete_adjudicacion_<usuario>.zip` con su `.sha256`. Sin códigos A1–A4 ni
nombres de otros anotadores; ni etiquetas ni el eje del desacuerdo. No envía nada. El plazo lo da quien arma (`--plazo`).
`leer_adjudicacion`: valida el CSV rellenado (valores permitidos, coherencia entre `es_obligacion` y los pares, todos los documentos presentes) y devuelve la etiqueta final por documento.
Las listas de adjudicación salen de `acuerdo_gold.py` sobre exports reales (con aprobación y por `src.guard`): este módulo no lee anotaciones.
"""
from __future__ import annotations

import csv
import difflib
import hashlib
import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

from .. import guard
from .paquetes_gold import CODIGOS, _copiar_zip_determinista

CAMPOS = ["nombre_documento", "es_obligacion", "subtipo_no_obligacion", "tipo", "destinatario", "observaciones"]
VALORES = {"es_obligacion": {"si", "no"}, "subtipo_no_obligacion": {"", "constitutiva"}, "tipo": {"", "mandato", "prohibicion", "habilitacion"},
           "destinatario": {"", "operador", "regulador", "usuario_final"}}


class AdjudicacionInvalida(RuntimeError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


INSTRUCTIVO_CSV = """# Instructivo de la adjudicación (CSV)

Vas a etiquetar, **desde cero**, los documentos de la carpeta `documentos/`, como si los anotaras por primera vez. **No has visto ninguna otra etiqueta de estos documentos y no debes buscarla**: tu etiqueta es la final.
Aplica la guía de este paquete (esquema aprobado: `es_obligacion` sí/no; si es «sí», al menos un par con tipo; si es «no», ningún par con tipo y, si corresponde, subtipo `constitutiva`).

## Cómo rellenar `plantilla_adjudicacion.csv` (guárdalo como `adjudicacion.csv`, UTF-8, separado por comas)
- Una fila por **par** (tipo, destinatario). Un documento con dos conductas lleva dos filas con el mismo `nombre_documento` y el mismo `es_obligacion`.
- `es_obligacion`: `si` o `no` (siempre).
- `subtipo_no_obligacion`: solo con `no`; vacío o `constitutiva`.
- `tipo`: `mandato`, `prohibicion` o `habilitacion`. **Todo `si` lleva al menos una fila con tipo; un `no` no lleva ninguna.**
- `destinatario`: `operador`, `regulador` o `usuario_final`, o **vacío** (si el texto no lo identifica o el sujeto es otro, como un ministerio; anótalo en `observaciones`). **«regulador» es solo la ARCOTEL.**
- Una fila con destinatario pero **sin tipo no es válida**. Un par con tipo y destinatario vacío es válido.
- `observaciones`: libre (por ejemplo «cita», «cláusula de reforma», «ítem de lista», el sujeto cuando es otro, o tu duda).
- No cambies los nombres de los documentos ni el encabezado, y no agregues ni quites documentos.

## Reglas
- No comentes ningún caso con nadie (ni con los anotadores del lote).
- No uses herramientas de IA ni consultes las normas citadas.
- Antes de enviar, comprueba que cada documento de la carpeta aparece al menos una vez en el CSV.
"""


def _leeme(usuario: str, n_docs: int, plazo: str, version_guia: str) -> str:
    return f"""# Paquete de adjudicación — {usuario}

**Guía en este paquete: {version_guia}.** Si recibes otra versión antes de empezar, usa la más nueva.

## Qué vas a hacer
- Etiquetar **{n_docs} documentos** (nombres `frag_xxxxxxxxxx.txt`, carpeta `documentos/`), **desde cero y a ciegas**: no tienes las etiquetas de nadie más. **Tu etiqueta es la final.**
- Ninguno de estos documentos es uno que tú hayas anotado.
- Se rellena un CSV, no INCEpTION: sigue `instructivo/instructivo_adjudicacion_csv.md`.

## Plazo
- {plazo}

## Pasos
1. Lee la guía de `guia/` y el instructivo.
2. Abre `plantilla_adjudicacion.csv` (una fila por documento para empezar; duplica la fila si un documento tiene más de un par) y rellénalo.
3. Guárdalo como `adjudicacion.csv` (UTF-8) y envíalo, junto con `tiempos.csv` si registraste tu tiempo, a tu carpeta de SeaDrive.

## Contenido del paquete
`LEEME_adjudicacion.md` · `guia/` · `instructivo/` · `documentos/` · `plantilla_adjudicacion.csv` · `SHA256SUMS.txt`
"""


def armar(salida: Path, lista: list[dict], filas: list[dict], usuarios: dict[str, str], paquetes: Path, guia: Path, hoja: Path, version_guia: str, plazo: str) -> dict:
    """`lista`: filas de `adjudicacion_gold.csv` ({frag_id, nombre_opaco, lote, pareja, adjudica, ejes}); `filas`: `manifest_gold.csv`. Devuelve huellas por código y documentos por adjudicador."""
    if sorted(usuarios) != sorted(CODIGOS):
        raise AdjudicacionInvalida("se esperan los cuatro códigos")
    pareja = {f["frag_id"]: f["pareja"].split("-") for f in filas}
    nombre = {f["frag_id"]: f["nombre_opaco"] for f in filas}
    huellas, n_docs = {}, {}
    for c in CODIGOS:
        mios = sorted((x for x in lista if x["adjudica"] == c), key=lambda x: x["nombre_opaco"])
        n_docs[c] = len(mios)
        if not mios:
            continue
        textos = {}
        for x in mios:
            par = pareja[x["frag_id"]]
            if c in par:
                raise AdjudicacionInvalida("un adjudicador recibiría un fragmento que él mismo anotó: no se arma ningún paquete")
            if nombre[x["frag_id"]] != x["nombre_opaco"]:
                raise AdjudicacionInvalida("la lista de adjudicación no coincide con el manifiesto del gold")
            ruta = Path(paquetes) / f"paquete_gold_{usuarios[par[0]]}" / "documentos" / x["nombre_opaco"]
            textos[x["nombre_opaco"]] = ruta.read_bytes()
        u = usuarios[c]
        raiz = Path(salida) / "paquetes" / f"paquete_adjudicacion_{u}"
        if raiz.exists():
            shutil.rmtree(raiz)
        for sub in ("guia", "instructivo", "documentos"):
            (raiz / sub).mkdir(parents=True)
        shutil.copy2(guia, raiz / "guia" / f"guia_anotacion_{version_guia}.md")
        shutil.copy2(hoja, raiz / "guia" / f"hoja_rapida_{version_guia}.md")
        (raiz / "instructivo" / "instructivo_adjudicacion_csv.md").write_text(INSTRUCTIVO_CSV, encoding="utf-8")
        for n, b in textos.items():
            (raiz / "documentos" / n).write_bytes(b)
        with open(raiz / "plantilla_adjudicacion.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(CAMPOS)
            for n in sorted(textos):
                w.writerow([n, "", "", "", "", ""])
        (raiz / "LEEME_adjudicacion.md").write_text(_leeme(u, len(mios), plazo, version_guia), encoding="utf-8")
        sumas = [f"{sha256_bytes(p.read_bytes())}  {p.relative_to(raiz).as_posix()}" for p in sorted(x for x in raiz.rglob("*") if x.is_file() and x.name != "SHA256SUMS.txt")]
        (raiz / "SHA256SUMS.txt").write_text("\n".join(sumas) + "\n", encoding="utf-8")
        h = _copiar_zip_determinista(raiz, Path(salida) / "paquetes" / f"paquete_adjudicacion_{u}.zip")
        (Path(salida) / "paquetes" / f"paquete_adjudicacion_{u}.zip.sha256").write_text(f"{h}  paquete_adjudicacion_{u}.zip\n", encoding="utf-8")
        huellas[c] = h
    (Path(salida) / "privado").mkdir(parents=True, exist_ok=True)
    (Path(salida) / "privado" / "HUELLAS_paquetes_adjudicacion.txt").write_text("\n".join(f"{c}  {h}  paquete_adjudicacion_{usuarios[c]}.zip" for c, h in sorted(huellas.items())) + "\n", encoding="utf-8")
    return {"huellas_paquetes": huellas, "documentos_por_adjudicador": n_docs}


LF = chr(10)
COLUMNAS_NORMALIZADAS = ("es_obligacion", "subtipo_no_obligacion", "tipo", "destinatario")


def _sin_tildes_minusculas(v: str) -> str:
    """Regla de formato previa a la integración (2026-11-19): quitar espacios, minúsculas, sin tildes. NADA más: no se mapean sinónimos ni se infiere ningún valor."""
    return "".join(c for c in unicodedata.normalize("NFD", v.strip()) if unicodedata.category(c) != "Mn").lower()


def _invisibles(nombre: str, cod: str) -> str:
    """Caracteres invisibles (espacios, tabulaciones, NBSP, BOM, cero ancho) de un nombre de encabezado, con sus bytes en hexadecimal."""
    cods = "cp1252" if cod.startswith("cp1252") else "utf-8"
    out = []
    for c in nombre:
        if c.isspace() or c in "\ufeff\u200b\u200c\u200d\u2060":
            try:
                b = c.encode(cods)
            except UnicodeEncodeError:
                b = c.encode("utf-8")
            out.append(b.hex())
    return " ".join(out)


def diagnostico_encabezado(cabecera: list[str], cod: str, sep: str) -> str:
    """Por posición: nombre esperado, nombre encontrado y bytes de los caracteres invisibles. Los encabezados son texto de la plantilla, no etiquetas; PERO si el archivo no trae encabezado, la primera línea
    sería una fila de datos: un nombre encontrado solo se muestra si se parece a uno esperado (razón >= 0,7 tras quitar espacios); si no, solo su longitud."""
    partes = [f"encabezado esperado de {len(CAMPOS)} columnas; el archivo trae {len(cabecera)} (separador «{sep}», codificación {cod})"]
    es_encabezado = sum(1 for e, g in zip(CAMPOS, cabecera) if e == g) >= 4          # claramente un encabezado: al menos 4 de las 6 posiciones idénticas; si no, la primera línea podría ser una fila de datos
    for i, esp in enumerate(CAMPOS):
        if i >= len(cabecera):
            partes.append(f"posición {i + 1}: esperado «{esp}», no hay columna")
            continue
        enc = cabecera[i]
        if enc == esp:
            continue
        mostrar = es_encabezado and difflib.SequenceMatcher(None, "".join(enc.split()).lower(), esp).ratio() >= 0.7
        if not mostrar:                                                                  # nunca texto de una celda que podría ser un dato; ni sus invisibles
            partes.append(f"posición {i + 1}: esperado «{esp}», encontrado un nombre no reconocido de {len(enc)} caracteres")
            continue
        inv = _invisibles(enc, cod)
        partes.append(f"posición {i + 1}: esperado «{esp}», encontrado «{enc[:60]}»" + (f"; caracteres invisibles (hex): {inv}" if inv else ""))
    if len(cabecera) > len(CAMPOS):
        partes.append(f"{len(cabecera) - len(CAMPOS)} columna(s) de más")
    return "; ".join(partes)


def _prefijo_valido(cols: list[str], esperados: set[str] | None) -> bool:
    """Columnas 1 a 5 válidas: nombre de documento del paquete (o con forma de documento si no se da el paquete) y los cuatro valores de etiqueta permitidos tras la normalización."""
    nombre = cols[0].strip()
    if not (nombre in esperados if esperados is not None else re.fullmatch(r"frag_[0-9a-f]+\.txt", nombre)):
        return False
    return all(_sin_tildes_minusculas(v) in VALORES[c] for c, v in zip(COLUMNAS_NORMALIZADAS, cols[1:5]))


def normalizar_bytes(datos: bytes, esperados: set[str] | None = None) -> tuple[list[dict], dict]:
    """(filas normalizadas, estructura). Solo formato: codificación (UTF-8, UTF-8 con BOM o cp1252 -> UTF-8), separador («;» -> «,») y los cuatro valores de etiqueta (espacios, minúsculas, sin tildes).
    `nombre_documento` solo pierde los espacios de los bordes y `observaciones` no se toca. Lo que no coincida exactamente con los valores permitidos después de esto sigue siendo «no permitido».
    La estructura que se devuelve (codificación, separador, columnas, filas, celdas normalizadas) no contiene ningún valor de celda."""
    bom = datos[:3] == bytes([0xEF, 0xBB, 0xBF])
    if bom:
        datos = datos[3:]                                      # la BOM UTF-8 se quita SIEMPRE al inicio, sea UTF-8 o cp1252 el resto del archivo (leída como cp1252 sería «ï»¿» pegado al primer nombre)
    try:
        texto, cod = datos.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        try:
            texto, cod = datos.decode("cp1252"), "cp1252"
        except UnicodeDecodeError:
            raise AdjudicacionInvalida("el archivo no está en UTF-8 ni en cp1252: no se puede normalizar") from None
    if bom:
        cod += "+bom"
    primera = texto.splitlines()[0].strip() if texto.strip() else ""
    sep = ";" if primera == ";".join(CAMPOS) else ","
    lineas, buf, finales, multilinea = [], None, 0, 0
    for ln in texto.splitlines():                              # registros lógicos: una celda entre comillas puede traer saltos de línea (CSV estándar); se unen las líneas físicas hasta cerrar las comillas
        buf = ln if buf is None else buf + LF + ln
        if buf.count(chr(34)) % 2 == 0:
            multilinea += LF in buf
            lineas.append(buf)
            buf = None
    if buf is not None:
        lineas.append(buf)
    if sep == ",":                                              # regla del 2026-11-19: un ÚNICO «;» al final de la línea (después de la última columna) se elimina; ningún «;» dentro de una columna
        for k, ln in enumerate(lineas):
            if ln.endswith(";") and not ln.endswith(";;"):
                lineas[k], finales = ln[:-1], finales + 1
    lector = csv.reader(lineas, delimiter=sep)
    cabecera = next(lector, [])
    if cabecera != CAMPOS:
        raise AdjudicacionInvalida(f"el encabezado del CSV debe ser exactamente: {','.join(CAMPOS)}. " + diagnostico_encabezado(cabecera, cod, sep))
    filas, cambiadas, mal, desenvueltas = [], 0, 0, 0
    menos = mas_rechazadas = unidas = 0
    rechazados: set[str] = set()
    detalle_rechazadas: list[dict] = []
    for r in lector:
        if not any(c.strip() for c in r):
            continue
        envuelta = False
        if len(r) == 1:                                        # fila envuelta en una sola celda: se vuelve a separar como CSV (después se aplica la regla de columnas)
            nueva = next(csv.reader([r[0]], delimiter=sep), [])
            if len(nueva) > 1:
                r, desenvueltas, envuelta = nueva, desenvueltas + 1, True
        if len(r) > len(CAMPOS) and _prefijo_valido(r[:5], esperados):       # más de 6 columnas con las 5 primeras válidas: las columnas 6 en adelante se unen con «,» como observaciones (no se evalúa)
            r, unidas = r[:5] + [",".join(r[5:])], unidas + 1
        if len(r) != len(CAMPOS):                              # menos de 6, o más de 6 con alguna de las columnas 1 a 5 no válida: error de formato; no se infiere ni se completa nada y la fila no entra
            mal += 1
            menos += len(r) < len(CAMPOS)
            primera = r[0].strip() if r else ""
            detalle_rechazadas.append({"columnas": len(r), "desenvuelta": envuelta, "primera_celda_con_forma_de_documento": bool(re.fullmatch(r"frag_[0-9a-f]+\.txt", primera)),
                                       "primera_celda_vacia": not primera, "primera_celda_en_el_paquete": esperados is not None and primera in esperados})
            mas_rechazadas += len(r) > len(CAMPOS)
            if esperados is not None and r and r[0].strip() in esperados:
                rechazados.add(r[0].strip())
            continue
        d = dict(zip(CAMPOS, r))
        d["nombre_documento"] = d["nombre_documento"].strip()
        for c in COLUMNAS_NORMALIZADAS:
            n = _sin_tildes_minusculas(d[c])
            cambiadas += n != d[c].strip()
            d[c] = n
        d["observaciones"] = d["observaciones"].strip()
        filas.append(d)
    sin_forma = sum(1 for f in filas if not re.fullmatch(r"frag_[0-9a-f]+\.txt", f["nombre_documento"]))
    return filas, {"codificacion": cod, "separador": sep, "filas": len(filas) + mal, "filas_con_columnas_distintas": mal, "filas_desenvueltas": desenvueltas, "puntos_y_coma_finales_quitados": finales,
                    "registros_con_saltos_de_linea_entre_comillas": multilinea, "filas_con_menos_de_6_columnas": menos, "filas_rechazadas_con_mas_de_6_columnas": mas_rechazadas, "filas_con_mas_de_6_columnas_unidas_en_observaciones": unidas,
                    "documentos_con_fila_rechazada": sorted(rechazados), "filas_rechazadas_detalle": detalle_rechazadas,
                    "nombres_sin_forma_de_documento": sin_forma, "valores_normalizados": cambiadas}


def escribir_derivado(filas: list[dict], carpeta: Path, nombre: str) -> tuple[Path, str]:
    """Copia derivada (UTF-8, comas, valores normalizados) fuera del original; devuelve su ruta y su SHA-256."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / nombre
    with open(ruta, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CAMPOS, lineterminator="\n")
        w.writeheader()
        w.writerows(filas)
    return ruta, sha256_bytes(ruta.read_bytes())


def procesar_adjudicacion(ruta: Path, esperados: set[str], proposito: str, derivados: Path | None = None) -> tuple[dict[str, dict], list[str], dict, list[dict]]:
    """(resultado, errores, estructura, filas normalizadas). Pasa por el guardián. Con `derivados`, escribe la copia derivada y devuelve su SHA-256 en la estructura; el original no se toca."""
    guard.autorizar_test(f"gold: lectura del CSV de adjudicación ({Path(ruta).name})", proposito)         # el CSV de adjudicación es parte del gold: pasa por el guardián (queda en test_access.log); `proposito` es obligatorio
    datos = Path(ruta).read_bytes()
    filas, estructura = normalizar_bytes(datos, esperados)
    estructura["sha256_original"] = sha256_bytes(datos)
    if derivados is not None:
        _, estructura["sha256_derivado"] = escribir_derivado(filas, derivados, f"{Path(ruta).stem}_utf8.csv")
    res, errores = _validar(filas, esperados)
    if estructura["filas_con_columnas_distintas"]:
        errores.append(f"{estructura['filas_con_columnas_distintas']} fila(s) con un número de columnas distinto de {len(CAMPOS)}")
    return res, errores, estructura, filas


REGLAS_TODOS_LOS_EJES = ("R1", "R2", "R3", "R9")        # el adjudicador no vota en ningún eje (plan §10: consistencia por anotación; R3 = valor no permitido)
REGLAS_SOLO_TIPO = ("R6", "R8")                          # vota solo en es_obligacion (no en tipo ni destinatario)


def clasificar_documento(rs: list[dict]) -> dict:
    """Voto del adjudicador en UN documento, con la consistencia por anotación del plan §10 (la misma de las anotaciones de la pareja): clase (a) (R4, R5, R7) se resuelve sola (subtipo con «si» ignorado,
    fila vacía descartada, pares repetidos colapsados); R1, R2, R3 (valor no permitido) y R9 excluyen de todos los ejes; R6 y R8, solo de tipo y destinatario (su es_obligacion cuenta).
    Devuelve {"es": 'si'|'no'|None, "pares": [(tipo, destinatario|None)] | None, "excluida": 'todos'|'tipo_destinatario'|None, "reglas": [..]}. Nunca ningún valor de celda en las reglas."""
    reglas: set[str] = set()
    if any(r[c] not in ok and not (c == "es_obligacion" and r[c] == "") for r in rs for c, ok in VALORES.items()):
        reglas.add("R3")
    es_vals = {r["es_obligacion"] for r in rs if r["es_obligacion"]}
    if not es_vals:
        reglas.add("R1")
    elif len(es_vals) > 1:
        reglas.add("R2")
    es = next(iter(es_vals)) if len(es_vals) == 1 and "R3" not in reglas else None
    pares = sorted({(r["tipo"], r["destinatario"] or None) for r in rs if r["tipo"]}, key=lambda p: (p[0], p[1] or ""))
    if any(r["destinatario"] and not r["tipo"] for r in rs):
        reglas.add("R6")
    if es == "si" and not pares:
        reglas.add("R8")
    if es == "no" and pares:
        reglas.add("R9")
    if reglas & set(REGLAS_TODOS_LOS_EJES):
        return {"es": None, "pares": None, "excluida": "todos", "reglas": sorted(reglas)}
    if es == "si" and reglas & set(REGLAS_SOLO_TIPO):
        return {"es": "si", "pares": None, "excluida": "tipo_destinatario", "reglas": sorted(reglas)}
    return {"es": es, "pares": pares if es == "si" else [], "excluida": None, "reglas": sorted(reglas)}


def votos_de_adjudicacion(ruta: Path, esperados: set[str], proposito: str) -> tuple[dict[str, dict], list[str]]:
    """({nombre: clasificar_documento(...)}, errores estructurales). Pasa por el guardián. Un documento con error de consistencia NO queda fuera: vota según su clase de regla (plan §10).
    Solo faltan (sin ninguna fila) y son ajenos los documentos que no están en el CSV o no son del paquete; los errores no llevan valores de celda."""
    guard.autorizar_test(f"gold: lectura del CSV de adjudicación ({Path(ruta).name})", proposito)
    filas, estructura = normalizar_bytes(Path(ruta).read_bytes(), esperados)
    por_doc: dict[str, list[dict]] = {}
    for r in filas:
        por_doc.setdefault(r["nombre_documento"], []).append(r)
    errores: list[str] = []
    ajenos = sorted(set(por_doc) - esperados)
    if ajenos:
        errores.append(f"{len(ajenos)} documento(s) que no son de este paquete")
    rechazados = set(estructura["documentos_con_fila_rechazada"]) - set(por_doc)         # su única fila se rechazó por formato: no es una falta, es un valor no permitido (R3)
    errores += [f"{n}: falta en el CSV" for n in sorted(esperados - set(por_doc) - rechazados)]
    if estructura["filas_con_columnas_distintas"]:
        errores.append(f"{estructura['filas_con_columnas_distintas']} fila(s) con un número de columnas distinto de {len(CAMPOS)}")
    votos = {n: clasificar_documento(por_doc[n]) for n in sorted(set(por_doc) & esperados)}
    for n in sorted(rechazados & esperados):
        votos[n] = {"es": None, "pares": None, "excluida": "todos", "reglas": ["R3"]}
    return votos, errores


def leer_adjudicacion(ruta: Path, esperados: set[str], proposito: str) -> tuple[dict[str, dict], list[str]]:
    """({nombre: {"es": 'si'|'no', "subtipo": str|None, "pares": [(tipo, destinatario|None)]}}, errores). Los documentos con error no entran al resultado; los errores se dan por nombre de documento y regla.
    Normaliza antes el formato (`normalizar_bytes`)."""
    res, errores, _, _ = procesar_adjudicacion(ruta, esperados, proposito)
    return res, errores


def _validar(filas: list[dict], esperados: set[str]) -> tuple[dict[str, dict], list[str]]:
    errores: list[str] = []
    por_doc: dict[str, list[dict]] = {}
    for r in filas:
        por_doc.setdefault(r["nombre_documento"], []).append(r)
    extra = sorted(set(por_doc) - esperados)
    falta = sorted(esperados - set(por_doc))
    if extra:
        errores.append(f"documentos que no son de este paquete: {extra}")
    errores += [f"{n}: falta en el CSV" for n in falta]
    out: dict[str, dict] = {}
    for n in sorted(set(por_doc) & esperados):
        rs = por_doc[n]
        malo = [f"{n}: valor no permitido en {c} («{r[c]}»)" for r in rs for c, ok in VALORES.items() if r[c] not in ok and not (c == "es_obligacion" and r[c] == "")]
        es_vals = {r["es_obligacion"] for r in rs if r["es_obligacion"]}
        if malo:
            errores += malo
            continue
        if len(es_vals) != 1:
            errores.append(f"{n}: es_obligacion {'vacío' if not es_vals else 'con valores distintos'} (debe ser un solo valor, sí o no)")
            continue
        es = next(iter(es_vals))
        tipos = [(r["tipo"], r["destinatario"] or None) for r in rs if r["tipo"]]
        if any(r["destinatario"] and not r["tipo"] for r in rs):
            errores.append(f"{n}: hay una fila con destinatario pero sin tipo (R6)")
            continue
        subs = {r["subtipo_no_obligacion"] for r in rs if r["subtipo_no_obligacion"]}
        if es == "si" and not tipos:
            errores.append(f"{n}: es_obligacion = si sin ningún par con tipo (R8)")
            continue
        if es == "no" and tipos:
            errores.append(f"{n}: es_obligacion = no con pares que tienen tipo (R9)")
            continue
        if es == "si" and subs:
            errores.append(f"{n}: subtipo con es_obligacion = si (el subtipo solo va con no)")
            continue
        out[n] = {"es": es, "subtipo": next(iter(subs)) if subs else None, "pares": sorted(set(tipos), key=lambda p: (p[0], p[1] or ""))}
    return out, errores


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("armar")
    for k in ("usuarios", "lista", "gold-privado", "paquetes", "guia", "hoja", "salida"):
        a.add_argument(f"--{k}", type=Path, required=True)
    a.add_argument("--version-guia", required=True)
    a.add_argument("--plazo", required=True, help="texto del plazo para el LEEME (lo fija la investigadora)")
    r = sub.add_parser("leer")
    r.add_argument("--csv", type=Path, required=True)
    r.add_argument("--paquete-documentos", type=Path, required=True)
    x = ap.parse_args(argv)
    try:
        if x.cmd == "armar":
            lista = list(csv.DictReader(open(x.lista, encoding="utf-8-sig", newline="")))
            filas = list(csv.DictReader(open(x.gold_privado / "manifest_gold.csv", encoding="utf-8-sig", newline="")))
            usuarios = json.loads(x.usuarios.read_text(encoding="utf-8"))
            print(json.dumps(armar(x.salida, lista, filas, usuarios, x.paquetes, x.guia, x.hoja, x.version_guia, x.plazo), ensure_ascii=False, indent=1))
            return 0
        res, err = leer_adjudicacion(x.csv, {p.name for p in x.paquete_documentos.glob("*.txt")}, "gold_control_formato")
        err = [re.sub(r"«[^»]*»", "«…»", e) for e in err]                                                           # nunca valores de celda
        print(json.dumps({"documentos_validos": len(res), "errores": err}, ensure_ascii=False, indent=1))             # solo validez y errores de formato; nunca distribuciones de etiquetas
        return 1 if err else 0
    except AdjudicacionInvalida as e:
        print("ADJUDICACIÓN NO PROCESADA:", e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
