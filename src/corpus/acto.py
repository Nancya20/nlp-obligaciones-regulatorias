"""Clasificación de un acto por su parte dispositiva: FORMA y ALCANCE.

forma  = ley | reglamento | resolucion | acuerdo_ministerial | norma_tecnica | otro_instrumento
alcance = general (regla abstracta para destinatarios no individualizados)
        | individual (decide sobre una entidad o persona concretas: recursos, habilitaciones, sanciones, trámites de un proceso)
        | administrativo (decisión interna de la agencia: presupuesto, plan operativo, contratación, actas, comisiones)
        | indeterminado (no se pudo leer la parte dispositiva)

El alcance se decide por la CLÁUSULA OPERATIVA, no por la autoridad que firma ni por el título. Orden de evidencia:
  1. lo que sigue a la última marca RESUELVE/EXPIDE/ACUERDA: "Expedir el acto normativo…", "La actualización de la
     regulación…" (forma nominal) o "Artículo N.- <VERBO> …" (N puede ir en cifras o en letras: "Artículo Uno");
  2. si el primer artículo se titula Objeto/Ámbito/Finalidad/Alcance/Definiciones, la estructura es la de una regla general;
  3. el primer verbo reconocido de los seis primeros artículos.
El verbo por sí solo no basta para APROBAR/AUTORIZAR/…: manda su OBJETO (aprobar "el Acta" es interno; aprobar "el Plan
Nacional de Frecuencias" es general). `regla_alcance` deja escrito qué regla decidió, para auditarlo en el reporte.
"""
from __future__ import annotations

import itertools
import re

_MARCA = re.compile(r"(?:^|\n|\s)(?:RESUELVEN?|EXPIDEN?|ACUERDAN?|DECRETAN?)\s*[:\.]?")
_NUM = (r"(?:\d+|[ÚU]nico|Primero|Segundo|Tercero|Cuarto|Quinto|Uno|Dos|Tres|Cuatro|Cinco|Seis|Siete|Ocho|Nueve|Diez)")
_ETQ = r"(?i:Art(?:[íi]culo|\.))\s*(?i:" + _NUM + r")(?:\s*[\.\-–—:])*\s*"     # "Artículo 1.-", "ARTÍCULO DOS. - "
_TITULO = r"(?:[A-ZÁÉÍÓÚÑ][^.\n]{2,60}?\.\s*[-–—]\s*)?"
_PALABRA = r"([A-Za-zÁÉÍÓÚÑáéíóúñ]{2,})"
_ART = re.compile(_ETQ + _TITULO + _PALABRA + r"[\s,;:]+([^\n]{0,160})")           # "AUTORIZAR, el inicio…" lleva coma
_INICIO = re.compile(r"^[\s“\"'(\.…]*(?:" + _ETQ + _TITULO + r")?" + _PALABRA + r"[\s,;:]+([^\n]{0,200})")
_NOMINAL = re.compile(r"^[\s“\"'(\.…]*(?:La|Las|El)\s+(actualizaci[óo]n|reformas?|expedici[óo]n|codificaci[óo]n|"
                      r"derogaci[óo]n|modificaci[óo]n)\s+([^\n]{0,200})", re.I)
_ESTRUCTURA = re.compile(_ETQ + r"(?:Objeto|[ÁA]mbito|Finalidad|Alcance|Definiciones)(?![A-Za-zÁÉÍÓÚñáéíóú])", re.I)

# Objetos (lo que se aprueba/autoriza/reforma). Sin \b: se usan (?<!\w) y (?!\w) para no depender de escapes delicados.
_OBJ_ADMIN = re.compile(r"(?<!\w)(?:Acta|Informe|Presupuest\w*|Plan Operativo|POA|Plan Anual de Contrataci\w+|PAC|contrataci\w+|"
                        r"incremento|reforma presupuestaria|cambio de r[ée]gimen|Comisi[óo]n de Servicios|partida|"
                        r"Plan Estrat[ée]gico|Gesti[óo]n Institucional|cr[ée]dito|vacantes?|puestos?)(?!\w)", re.I)
_OBJ_GENERAL = re.compile(r"(?<!\w)(?:NORMA\w*|REGLAMENT\w*|REGULACI\w+|INSTRUCTIVO|METODOLOG\w+|PLAN NACIONAL|LINEAMIENT\w+|"
                          r"C[ÓO]DIGO|MANUAL|CUADRO NACIONAL|POL[ÍI]TICA|ACTO NORMATIVO|TARIFA|TASA)(?!\w)", re.I)
# El objeto principal termina en la primera coma, paréntesis o cláusula de fundamento ("con base en…", "según…"): lo que
# sigue (memorandos, informes que sustentan la decisión) no dice QUÉ se aprueba.
_FIN_NUCLEO = re.compile(r"[,(;]|\s(?:con base|conforme|seg[úu]n|de acuerdo|mediante|en virtud|de conformidad)(?!\w)", re.I)
_AGENCIA = re.compile(r"Agencia de Regulaci[óo]n y Control de las Telecomunicaciones", re.I)
# Delegar competencias dentro de la agencia (p. ej. "Expedir las siguientes: DELEGACIONES DE COMPETENCIAS…", "Reformar las delegaciones
# dadas al responsable de la Coordinación General Administrativa Financiera") es organización interna, no una regla para regulados.
_DELEGACION = re.compile(r"(?<!\w)Delegaci[óo]n(?:es)?(?!\w)", re.I)
# Norma interna: reglas cuyos destinatarios son los servidores o los órganos de la propia agencia.
_INTERNO = re.compile(r"interno|servidores (?:p[úu]blicos )?de la (?:Agencia|ARCOTEL)|C[óo]digo de [ÉE]tica", re.I)
_OBJ_PARTE_NORMA = re.compile(r"(?<!\w)(?:Anexo|Ap[ée]ndice|Disposici[óo]n|Art[íi]culo|Cap[íi]tulo)(?!\w)", re.I)
_DESTINATARIOS = re.compile(r"prestadores|operadores|operadoras|licenciatarios|titulares de t[ií]tulos|concesionarios", re.I)
_CONOCIDO = re.compile(r"^por\s+(?:conocid|recibid|aprobad|enterad)", re.I)

INDIVIDUALES = {"AVOCAR", "ACOGER", "DECLARAR", "NEGAR", "INADMITIR", "ACEPTAR", "OTORGAR", "RENOVAR", "TERMINAR", "REVOCAR",
                "RATIFICAR", "ARCHIVAR", "SANCIONAR", "IMPONER", "RECHAZAR", "DEJAR", "CONVALIDAR", "CONCEDER", "ADMITIR",
                "CONFIRMAR", "DESIGNAR", "ENCARGAR", "DELEGAR", "INSCRIBIR", "REGISTRAR", "ADJUDICAR", "PRORROGAR", "ACREDITAR",
                "HABILITAR", "CANCELAR", "REMITIR", "NOTIFICAR"}
ADMINISTRATIVOS = {"CONOCER", "CAMBIAR", "ASIGNAR", "TRANSFERIR"}
GENERALES = {"REFORMAR", "SUSTITUIR", "INCORPORAR", "ACTUALIZAR", "MODIFICAR", "INCLUIR", "AGREGAR", "AÑADIR", "SUPRIMIR",
             "ELIMINAR", "EMITIR", "REGULAR", "ESTABLECER"}
_NOMINAL_A_VERBO = {"actualizaci": "ACTUALIZAR", "reforma": "REFORMAR", "expedici": "EXPEDIR", "codificaci": "CODIFICAR",
                    "derogaci": "DEROGAR", "modificaci": "MODIFICAR"}

# Tabla verbo -> alcance, para documentarla en el reporte (la autora la audita).
REGLAS_VERBO = [
    ("EXPEDIR, CODIFICAR, DEROGAR", "general", "siempre (crean, recopilan o derogan reglas abstractas)"),
    ("REFORMAR, ACTUALIZAR, MODIFICAR, SUSTITUIR, INCORPORAR, INCLUIR, AGREGAR, SUPRIMIR, ELIMINAR, REGULAR, ESTABLECER",
     "general / administrativo", "general si el objeto es una norma, regulación, reglamento o una parte de ellos (anexo, artículo…); "
                                 "administrativo si es presupuesto, POA, PAC, plan de contratación…"),
    ("APROBAR, AUTORIZAR", "general / administrativo",
     "administrativo si el objeto es acta, informe, presupuesto, POA, PAC, contratación, plan estratégico institucional…; "
     "general si es una norma, regulación, reglamento o Plan Nacional (p. ej. de Frecuencias); en otro caso administrativo"),
    ("DAR (por conocido/recibido/aprobado), CONOCER, CAMBIAR, ASIGNAR, TRANSFERIR", "administrativo", "decisiones internas de la agencia"),
    ("(cualquier verbo) + DELEGACIONES de competencias", "administrativo", "organización interna de la agencia; gana a los criterios de arriba"),
    ("AVOCAR, ACOGER, DECLARAR, NEGAR, INADMITIR, ACEPTAR, OTORGAR, DEJAR (sin efecto), ARCHIVAR, SANCIONAR, DESIGNAR, DELEGAR…",
     "individual", "deciden sobre una persona, entidad, trámite o proceso concretos"),
    ("DISPONER", "individual / general", "individual salvo que el objeto nombre a prestadores, operadores, licenciatarios o concesionarios"),
    ("EMITIR", "general / individual", "individual si emite una 'Disposición de Acceso' entre operadores concretos; general si el objeto es una norma"),
    ("(sin verbo reconocido)", "general", "solo si el primer artículo se titula Objeto/Ámbito/Finalidad/Alcance/Definiciones (estructura de regla general)"),
]


def _decidir(verbo: str, objeto: str) -> tuple[str, str] | None:
    """(alcance, regla) para un verbo y su objeto, o None si el verbo no es de los reconocidos."""
    if verbo in INDIVIDUALES:
        return "individual", f"verbo:{verbo}"
    if verbo == "DISPONER":
        return ("general", "verbo:DISPONER+destinatarios") if _DESTINATARIOS.search(objeto) else ("individual", "verbo:DISPONER")
    if verbo == "DAR":
        return ("administrativo", "verbo:DAR por conocido") if _CONOCIDO.match(objeto) else ("individual", "verbo:DAR")
    if verbo in ADMINISTRATIVOS:
        return "administrativo", f"verbo:{verbo}"
    if (verbo in ("EXPEDIR", "CODIFICAR", "DEROGAR", "APROBAR", "AUTORIZAR") or verbo in GENERALES) and _DELEGACION.search(objeto[:200]):
        return "administrativo", f"objeto:delegación de competencias ({verbo})"
    if verbo in ("EXPEDIR", "CODIFICAR", "DEROGAR"):
        return "general", f"verbo:{verbo}"
    if verbo == "EMITIR" and re.search(r"Disposici[óo]n", objeto, re.I):
        return "individual", "verbo:EMITIR+Disposición"
    if verbo in ("APROBAR", "AUTORIZAR") or verbo in GENERALES:
        fin = _FIN_NUCLEO.search(objeto)
        nucleo = objeto[:fin.start() if fin else len(objeto)]
        nucleo = _AGENCIA.sub("ARCOTEL", nucleo)         # el nombre de la agencia contiene "Regulación": no es el objeto
        if _OBJ_ADMIN.search(nucleo):
            return "administrativo", f"verbo+objeto:{verbo}→administrativo"
        if _OBJ_GENERAL.search(nucleo) or (verbo in GENERALES and _OBJ_PARTE_NORMA.search(nucleo)):
            return "general", f"verbo+objeto:{verbo}→general"
        return "administrativo", f"verbo+objeto:{verbo}→administrativo(por defecto)"
    return None


# Verbos de trámite con que el Directorio abre la parte dispositiva («Artículo 1.- Avocar conocimiento y acoger el informe…»): no dicen QUÉ se decide; lo decisivo
# («Artículo 2.- Expedir la reforma al Reglamento…») viene en un artículo posterior. Sin esto, la reforma del ROTH (Res. 01-03SE-ARCOTEL-2025) y otras reformas
# del Directorio quedaban como actos individuales/administrativos y fuera del corpus.
PRELIMINARES = {"AVOCAR", "ACOGER", "CONOCER", "DAR"}
_VERBOS_QUE_EXPIDEN = ("EXPEDIR", "CODIFICAR", "DEROGAR", "REFORMAR", "ACTUALIZAR", "MODIFICAR", "SUSTITUIR", "APROBAR")


def clasificar_alcance(texto: str) -> dict:
    """Alcance del acto según su parte dispositiva. Si el primer verbo es de trámite (avocar, acoger, conocer…), se mira si un artículo posterior (hasta el 8.º)
    expide, reforma, deroga o aprueba una NORMA: en ese caso el acto es general (`regla_alcance = verbo_posterior:…`)."""
    r = _clasificar_alcance_por_primer_verbo(texto)
    if r["verbo_operativo"] in PRELIMINARES and r["alcance_acto"] != "general":
        marcas = list(_MARCA.finditer(texto))
        zona = texto[marcas[-1].end():] if marcas else texto
        for m in itertools.islice(_ART.finditer(zona), 8):
            v = m.group(1).upper()
            if v in _VERBOS_QUE_EXPIDEN:
                d = _decidir(v, m.group(2))
                if d and d[0] == "general":
                    return {**r, "verbo_operativo": v, "objeto_operativo": m.group(2)[:100], "alcance_acto": "general",
                            "regla_alcance": f"verbo_posterior:{d[1]} (tras «{r['verbo_operativo'].lower()}», de trámite)",
                            "norma_interna": bool(_INTERNO.search(zona[m.start():m.start() + 300]))}
    return r


def _clasificar_alcance_por_primer_verbo(texto: str) -> dict:
    """Alcance del acto según su parte dispositiva (usa la ÚLTIMA marca RESUELVE: las citas de otras normas también la usan)."""
    marcas = list(_MARCA.finditer(texto))
    zona = texto[marcas[-1].end():] if marcas else texto
    ini = zona.lstrip(" \t\r\n:.-–—")
    interno = bool(_INTERNO.search(ini[:300]))        # "Reglamento Interno…", "Código de Ética de los servidores de la Agencia"

    def salida(verbo, objeto, alcance, regla):
        return {"verbo_operativo": verbo, "objeto_operativo": objeto[:100], "alcance_acto": alcance, "regla_alcance": regla,
                "norma_interna": bool(interno and alcance == "general")}

    m = _NOMINAL.match(ini)                            # "La actualización de la regulación que…"
    if m:
        raiz = m.group(1).lower()
        verbo = next(v for k, v in _NOMINAL_A_VERBO.items() if raiz.startswith(k))
        r = _decidir(verbo, m.group(2))
        if r:
            return salida(verbo, m.group(2), r[0], "nominal:" + r[1])
    m = _INICIO.match(ini)                             # "Expedir el…" o "Artículo N.- <VERBO> …"
    if m:
        r = _decidir(m.group(1).upper(), m.group(2))
        if r:
            return salida(m.group(1).upper(), m.group(2), r[0], r[1])
    # "Artículo 1.- Objeto.-" / "Ámbito de aplicación". Con marca dispositiva se busca justo tras ella; sin marca (textos consolidados
    # tipo Lexis, que no traen RESUELVE) se busca en el arranque del documento, donde está el articulado.
    if _ESTRUCTURA.search(ini[:1500] if marcas else texto[:40000]):
        return salida("(estructura)", "Artículo con título de objeto/ámbito", "general", "estructura:Objeto/Ámbito")
    for m in itertools.islice(_ART.finditer(zona), 6):
        r = _decidir(m.group(1).upper(), m.group(2))
        if r:
            return salida(m.group(1).upper(), m.group(2), r[0], r[1])
    return {"verbo_operativo": "", "objeto_operativo": "", "alcance_acto": "indeterminado", "regla_alcance": "sin_regla",
            "norma_interna": False}


FORMAS_NORMATIVAS = ("ley", "reglamento", "resolucion", "acuerdo_ministerial", "norma_tecnica")


def forma_acto(jerarquia: str, menciona_norma_tecnica: bool) -> str:
    if jerarquia in ("ley_organica", "ley_ordinaria"):
        return "ley"
    if jerarquia == "reglamento":
        return "reglamento"
    if jerarquia == "acuerdo_ministerial":
        return "acuerdo_ministerial"
    if jerarquia == "resolucion":
        return "norma_tecnica" if menciona_norma_tecnica else "resolucion"
    return "otro_instrumento"        # constitución, decreto ejecutivo, ordenanza, indeterminada


FORMAS_CON_PRUEBA_DE_ALCANCE = ("resolucion", "norma_tecnica", "acuerdo_ministerial")


def es_acto_normativo(forma: str, tipo_documento: str, alcance: str) -> bool:
    """Acto normativo = forma normativa, documento tipo norma y, si es una resolución, norma técnica o acuerdo ministerial, de alcance general.
    Ley y reglamento son generales por naturaleza. Un acuerdo ministerial también decide sobre personas o trámites concretos (delegaciones, designaciones,
    calificar un proyecto como emblemático, aprobar el plan de una empresa pública): solo cuenta si su parte dispositiva es de alcance general
    (mismo criterio que la autora fijó para las resoluciones; aplicado a los acuerdos al incorporar las normas de MINTEL, 2026-09-22)."""
    if tipo_documento != "norma" or forma not in FORMAS_NORMATIVAS:
        return False
    if forma in FORMAS_CON_PRUEBA_DE_ALCANCE:
        return alcance == "general"
    return True
