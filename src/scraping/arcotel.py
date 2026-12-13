"""Scraper reanudable y respetuoso de ARCOTEL (resoluciones 2025-2026).

Reglas que cumple el código (no son opcionales):
  - Lee robots.txt antes de pedir nada; si una URL está vedada, no se pide y se registra.
  - Nunca menos de 2 s entre peticiones (una sola conexión, sin paralelismo) y User-Agent identificable.
  - No fuerza el acceso: ante 403/429 no reintenta; tras N bloqueos seguidos detiene la corrida.
  - Errores de red o 5xx: reintenta con espera creciente, lo registra y sigue con el siguiente.
  - Reanudable: el listado se cachea por página y cada PDF descargado queda en el manifiesto; una
    corrida nueva no repite nada de lo ya obtenido.
  - Cada PDF queda con su metadata en manifiesto.jsonl (emisor, número, fecha de publicación en el sitio,
    número de edición RO si aplica, URL, fecha de descarga, hash). El registro de eventos va a
    reports/scraping_arcotel.jsonl.

Uso:  python -m src.scraping.arcotel [--solo-listar] [--max-descargas N] [--incluir-actos-individuales]
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import re
import time
import urllib.robotparser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from ..config import cargar


class Bloqueado(RuntimeError):
    """El sitio devolvió demasiados 403/429 seguidos: se detiene la corrida, no se insiste."""


# ------------------------------------------------------------------ clasificación (pura, testeable)
_INDIVIDUAL = re.compile(r"CTHB|CTDS|CTDE|CTDR|CZO\d|CZ\d|-RPAS-|AIPAS|COORDINACI[OÓ]N ZONAL", re.I)
_DIRECTORIO = re.compile(r"\d{1,2}-\d{1,2}\s*SO-ARCOTEL|\bSO-ARCOTEL|DIRECTORIO", re.I)
_GENERAL_NUM = re.compile(r"ARCOTEL-20(?:25|26)-\d{3,4}", re.I)
_NUM_DIRECTORIO = re.compile(r"(\d{1,2}-\d{1,2}\s*SO-ARCOTEL-\d{4})", re.I)
_NUM_ARCOTEL = re.compile(r"(ARCOTEL-(?:[A-Z0-9]+-)*20\d{2}-\d{2,4})", re.I)
_INTERNA = re.compile(r"PLAN OPERATIVO|\bPOA\b|PLAN ANUAL DE CONTRATACI|\bPAC\b|P[OÓ]LIZAS|ADJUDICACI[OÓ]N|TRANSFERENCIA GRATUITA|"
                      r"TALENTO HUMANO|VI[AÁ]TICOS|CAJA CHICA|BAJA DE BIENES|COMISI[OÓ]N DE SERVICIOS|ENCARGO|SUBROGACI[OÓ]N|"
                      r"PROCESO COTS|CONTRATACI[OÓ]N|INFORME PARA TRANSFERENCIA", re.I)
_ENTIDAD = re.compile(r'[«"“][^»"”]*(?:S\.A\.|\b(?:COMPA[NÑ][IÍ]A|COOPERATIVA|C[IÍ]A|LTDA|FUNDACI[OÓ]N|ASOCIACI[OÓ]N|CUERPO DE BOMBEROS|RADIO|TELEVISI[OÓ]N)\b)', re.I)


def clasificar(titulo: str, url: str) -> str:
    """acto_individual | directorio | resolucion_arcotel | otros (decide qué se descarga)."""
    s = f"{titulo} {unquote(url)}"
    if _INDIVIDUAL.search(s):
        return "acto_individual"          # habilitaciones y actos de coordinaciones: para una empresa o persona concreta
    if _DIRECTORIO.search(s):
        return "directorio"
    if _GENERAL_NUM.search(s.replace("_", "-")):
        return "resolucion_arcotel"       # numeradas ARCOTEL-AAAA-####: Dirección Ejecutiva y afines
    return "otros"


def subtipo_de(titulo: str, clase: str) -> str:
    """Solo orienta el reporte: administrativa_interna | habilitacion_o_entidad | general. No filtra la descarga."""
    if clase == "directorio":
        return "general"
    titulo = titulo.replace("_", " ").replace("-", " ")      # títulos tipo slug: "reforma_pac-signed"
    if _INTERNA.search(titulo):
        return "administrativa_interna"
    if _ENTIDAD.search(titulo):
        return "habilitacion_o_entidad"
    return "general"


def numero_de(titulo: str, url: str) -> str:
    s = f"{titulo} {unquote(url)}".replace("_", "-")
    m = _NUM_DIRECTORIO.search(s) or _NUM_ARCOTEL.search(s)
    return re.sub(r"\s+", "", m.group(1)).upper() if m else ""


def emisor_de(clase: str) -> str:
    return {"directorio": "ARCOTEL - Directorio", "acto_individual": "ARCOTEL - Coordinaciones"}.get(clase, "ARCOTEL")


def anio_de(titulo: str, url: str, fecha_sitio: str | None, anios: list[int]) -> int | None:
    """Año de la resolución: del número/título si aparece; si no, el de la fecha de publicación en el sitio."""
    texto = f"{titulo} {Path(unquote(urlparse(url).path)).name}"
    explicitos = [int(m.group(1)) for m in re.finditer(r"(?<!\d)(20\d{2})(?!\d)", texto)]
    en_rango = [a for a in explicitos if a in anios]
    if en_rango:
        return en_rango[0]
    if explicitos:
        return explicitos[-1]      # el año del propio título manda sobre la fecha de subida: si es otro, queda fuera del rango
    return int(fecha_sitio[:4]) if fecha_sitio else None


def nombre_local(url: str) -> str:
    n = unquote(Path(urlparse(url).path).name) or "documento.pdf"
    n = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", n).strip(" .")
    return n if n.lower().endswith(".pdf") else n + ".pdf"


def clave_url(url: str) -> str:
    p = urlparse(url)
    return f"{p.netloc.lower()}{unquote(p.path)}".replace("www.", "").lower()


# ------------------------------------------------------------------ cliente respetuoso
class Cliente:
    def __init__(self, cfg_sc: dict, log_path: Path, dormir=time.sleep, reloj=time.monotonic):
        self.base = cfg_sc["base_url"].rstrip("/")
        self.ua = cfg_sc["user_agent"]
        self.delay = max(2.0, float(cfg_sc["retardo_s"]))         # piso duro: nunca menos de 2 s
        self.timeout = cfg_sc["timeout_s"]
        self.max_reint = cfg_sc["max_reintentos"]
        self.max_bloq = cfg_sc["max_bloqueos_seguidos"]
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": self.ua, "Accept-Language": "es"})
        self.log_path = log_path
        self._dormir, self._reloj = dormir, reloj
        self._ultimo = -1e9
        self._bloqueos = 0
        self.rp: urllib.robotparser.RobotFileParser | None = None
        self.n_peticiones = 0

    def registrar(self, evento: str, **kw):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "evento": evento, **kw},
                                ensure_ascii=False) + "\n")

    def _esperar(self):
        falta = self.delay - (self._reloj() - self._ultimo)
        if falta > 0:
            self._dormir(falta)
        self._ultimo = self._reloj()

    def cargar_robots(self):
        url = self.base + "/robots.txt"
        for intento in range(self.max_reint + 1):
            self._esperar()
            try:
                r = self.s.get(url, timeout=self.timeout)
            except requests.RequestException as e:
                self.registrar("error_red", url=url, detalle=type(e).__name__)
                self._dormir(5 * 2 ** intento)
                continue
            self.n_peticiones += 1
            self.rp = urllib.robotparser.RobotFileParser()
            if r.status_code == 200:
                self.rp.parse(r.text.splitlines())
            elif r.status_code in (401, 403):
                self.rp.disallow_all = True                        # RFC 9309: acceso vedado = todo vedado
            else:
                self.rp.allow_all = True                           # 404 y afines: sin restricciones publicadas
            self.registrar("robots", codigo=r.status_code)
            return
        raise Bloqueado("no se pudo leer robots.txt: no se rastrea sin conocer sus reglas")

    def permitido(self, url: str) -> bool:
        return self.rp is not None and self.rp.can_fetch(self.ua.split("/")[0], url)

    def get(self, url: str, stream: bool = False):
        """Respuesta o None (con el motivo en el registro). Lanza Bloqueado si el sitio insiste en negar el acceso."""
        if not self.permitido(url):
            self.registrar("robots_veda", url=url)
            return None
        for intento in range(self.max_reint + 1):
            self._esperar()
            try:
                r = self.s.get(url, timeout=self.timeout, stream=stream)
            except requests.RequestException as e:
                self.registrar("error_red", url=url, intento=intento + 1, detalle=type(e).__name__)
                self._dormir(5 * 2 ** intento)
                continue
            self.n_peticiones += 1
            if r.status_code in (403, 429):
                self._bloqueos += 1
                self.registrar("bloqueo", url=url, codigo=r.status_code, seguidos=self._bloqueos)
                if self._bloqueos >= self.max_bloq:
                    raise Bloqueado(f"{self._bloqueos} bloqueos seguidos (HTTP {r.status_code}); se detiene sin forzar el acceso")
                return None
            self._bloqueos = 0
            if r.status_code >= 500:
                self.registrar("error_servidor", url=url, codigo=r.status_code, intento=intento + 1)
                self._dormir(5 * 2 ** intento)
                continue
            return r
        return None


# ------------------------------------------------------------------ listados
def listar_media(cli: Cliente, cfg_sc: dict, cache_dir: Path) -> list[dict]:
    """PDF subidos al sitio desde `desde` (WordPress /wp-json/wp/v2/media). Cachea cada página."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    desde, items, pagina, total = cfg_sc["desde"], [], 1, None
    while total is None or pagina <= total:
        cache = cache_dir / f"media_{desde}_p{pagina:03d}.json"
        if cache.exists():
            datos = json.loads(cache.read_text(encoding="utf-8"))
        else:
            url = (f"{cli.base}/wp-json/wp/v2/media?per_page=100&page={pagina}&mime_type=application/pdf"
                   f"&after={desde}T00:00:00&orderby=date&order=asc&_fields=id,date,slug,title,source_url")
            r = cli.get(url)
            if r is None or r.status_code != 200:
                cli.registrar("listado_incompleto", pagina=pagina, codigo=None if r is None else r.status_code)
                break
            datos = {"total_pages": int(r.headers.get("X-WP-TotalPages", 1)), "items": r.json()}
            cache.write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")
        total = datos["total_pages"]
        items += datos["items"]
        pagina += 1
    return items


def listar_directorio(cli: Cliente, url: str) -> list[dict]:
    r = cli.get(url)
    if r is None or r.status_code != 200:
        return []
    soup = BeautifulSoup(r.text, "lxml")
    cuerpo = soup.select_one(".entry-content, main, #content, article") or soup
    out, vistos = [], set()
    for a in cuerpo.find_all("a", href=True):
        href = urljoin(url, a["href"]).replace("http://", "https://")
        if href.lower().endswith(".pdf") and clave_url(href) not in vistos:
            vistos.add(clave_url(href))
            out.append({"titulo": a.get_text(" ", strip=True), "url": href, "fecha_sitio": None})
    return out


# ------------------------------------------------------------------ manifiesto
def leer_manifiesto(ruta: Path) -> dict[str, dict]:
    if not ruta.exists():
        return {}
    filas = [json.loads(l) for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {clave_url(f["url"]): f for f in filas if f.get("estado") == "ok"}


def agregar_manifiesto(ruta: Path, fila: dict):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(fila, ensure_ascii=False) + "\n")


def construir_candidatos(directorio: list[dict], media: list[dict], anios: list[int], alcance: set[str]) -> list[dict]:
    """Une ambas fuentes por URL, clasifica y deja solo lo que está dentro del alcance y de los años pedidos."""
    por_url: dict[str, dict] = {}
    for it in media:
        url = it["source_url"].replace("http://", "https://")
        titulo = re.sub(r"<[^>]+>", "", (it.get("title") or {}).get("rendered", "") or it.get("slug", ""))
        por_url[clave_url(url)] = {"titulo": titulo, "url": url, "fecha_sitio": (it.get("date") or "")[:10] or None,
                                   "fuente": "media_wp", "media_id": it.get("id")}
    for it in directorio:
        k = clave_url(it["url"])
        if k in por_url:
            por_url[k]["titulo"] = it["titulo"] or por_url[k]["titulo"]
            por_url[k]["fuente"] = "directorio+media_wp"
        else:
            por_url[k] = {**it, "fuente": "directorio", "media_id": None}
    out = []
    for c in por_url.values():
        c["clase"] = clasificar(c["titulo"], c["url"])
        c["anio"] = anio_de(c["titulo"], c["url"], c["fecha_sitio"], anios)
        if c["clase"] in alcance and c["anio"] in anios:
            out.append(c)
    return sorted(out, key=lambda c: (c["anio"], c["clase"], c["titulo"]))


# ------------------------------------------------------------------ descarga
def descargar(cli: Cliente, c: dict, salida: Path, max_mb: int) -> dict:
    fila = {"url": c["url"], "fuente": c["fuente"], "titulo": c["titulo"], "clase": c["clase"], "emisor": emisor_de(c["clase"]),
            "numero": numero_de(c["titulo"], c["url"]), "anio": c["anio"], "subtipo": subtipo_de(c["titulo"], c["clase"]),
            "fecha_publicacion_sitio": c["fecha_sitio"],       # fecha de subida al sitio; NO es la del RO
            "fecha_publicacion_ro": None, "numero_edicion_ro": None,   # Paso 3 (Registro Oficial), si hiciera falta
            "fecha_descarga": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    r = cli.get(c["url"], stream=True)
    if r is None:
        return {**fila, "estado": "error", "detalle": "sin respuesta útil (ver registro)"}
    if r.status_code != 200:
        return {**fila, "estado": "error", "detalle": f"HTTP {r.status_code}"}
    largo = int(r.headers.get("Content-Length") or 0)
    if largo > max_mb * 1_000_000:
        return {**fila, "estado": "omitido", "detalle": f"tamaño {largo / 1e6:.0f} MB > {max_mb} MB"}
    datos = r.content
    if not datos.startswith(b"%PDF"):
        return {**fila, "estado": "error", "detalle": "la respuesta no es un PDF"}
    sha = hashlib.sha256(datos).hexdigest()
    carpeta = salida / str(c["anio"])
    carpeta.mkdir(parents=True, exist_ok=True)
    destino = carpeta / nombre_local(c["url"])
    if destino.exists() and hashlib.sha256(destino.read_bytes()).hexdigest() != sha:
        destino = destino.with_name(f"{destino.stem}_{sha[:6]}.pdf")
    destino.write_bytes(datos)
    return {**fila, "estado": "ok", "ruta_local": str(destino.relative_to(salida)).replace("\\", "/"), "sha256": sha,
            "bytes": len(datos), "last_modified": r.headers.get("Last-Modified")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--solo-listar", action="store_true", help="solo metadatos (listado y clasificación); no descarga PDF")
    ap.add_argument("--max-descargas", type=int, default=None)
    ap.add_argument("--incluir-actos-individuales", action="store_true", help="incluye habilitaciones y actos zonales (miles; no son normativa)")
    a = ap.parse_args()
    cfg = cargar()
    sc = cfg["scraping"]["arcotel"]
    raiz: Path = cfg["_raiz"]
    salida = raiz / sc["salida"]
    cli = Cliente(sc, raiz / "reports" / "scraping_arcotel.jsonl")
    alcance = set(sc["alcance"]) | ({"acto_individual"} if a.incluir_actos_individuales else set())
    cli.registrar("inicio", alcance=sorted(alcance), anios=sc["anios"], solo_listar=a.solo_listar)
    try:
        cli.cargar_robots()
        directorio = listar_directorio(cli, sc["pagina_directorio"])
        media = listar_media(cli, sc, salida / "listado")
        todos = construir_candidatos(directorio, media, sc["anios"], {"acto_individual", "directorio", "resolucion_arcotel", "otros"})
        print(f"listado: {len(directorio)} enlaces PDF en la página del Directorio · {len(media)} PDF de medios desde {sc['desde']}")
        cuenta = collections.Counter((c["anio"], c["clase"]) for c in todos)
        for (anio, clase), n in sorted(cuenta.items()):
            print(f"   {anio} · {clase:20s} {n}")
        (salida / "listado").mkdir(parents=True, exist_ok=True)
        (salida / "listado" / "clasificacion.json").write_text(
            json.dumps([{"año": a, "clase": c, "PDF": n} for (a, c), n in sorted(cuenta.items())], ensure_ascii=False), encoding="utf-8")
        candidatos = [c for c in todos if c["clase"] in alcance]
        (salida / "listado").mkdir(parents=True, exist_ok=True)
        (salida / "listado" / "candidatos.json").write_text(json.dumps(candidatos, ensure_ascii=False, indent=1), encoding="utf-8")
        if a.solo_listar:
            print(f"candidatos dentro del alcance {sorted(alcance)}: {len(candidatos)} (no se descargó nada)")
            return
        hechos = leer_manifiesto(salida / "manifiesto.jsonl")
        pendientes = [c for c in candidatos if clave_url(c["url"]) not in hechos]
        print(f"candidatos {len(candidatos)} · ya descargados {len(candidatos) - len(pendientes)} · pendientes {len(pendientes)}")
        ok = err = 0
        for i, c in enumerate(pendientes[: a.max_descargas], start=1):
            fila = descargar(cli, c, salida, sc["max_pdf_mb"])
            agregar_manifiesto(salida / "manifiesto.jsonl", fila)
            cli.registrar("descarga", url=c["url"], estado=fila["estado"], detalle=fila.get("detalle"))
            ok += fila["estado"] == "ok"
            err += fila["estado"] != "ok"
            if i % 10 == 0:
                print(f"   {i}/{len(pendientes)} · ok {ok} · con problema {err}")
        print(f"descargas: ok {ok} · con problema {err} · peticiones totales {cli.n_peticiones}")
    except Bloqueado as e:
        cli.registrar("detenido", motivo=str(e))
        print(f"DETENIDO: {e}. Todo lo obtenido queda en el manifiesto; se puede reanudar más tarde.")
    finally:
        cli.registrar("fin", peticiones=cli.n_peticiones)


if __name__ == "__main__":
    main()
