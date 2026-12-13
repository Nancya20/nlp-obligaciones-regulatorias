"""Registro Oficial (registroficial.gob.ec): Índice Mensual y manifiesto de normas de ARCOTEL, MINTEL y SCE desde 2015-02-18.

El sitio solo publica EDICIONES COMPLETAS (un PDF por edición; una norma suelta no se puede bajar). La autora prohibió bajar
ediciones completas, así que este módulo NO las descarga: enumera los Índices Mensuales (un PDF pequeño por mes, que no es una
edición) y de ellos extrae, por norma, emisor, título, número, edición y fecha de publicación (la fecha canónica).

Reglas que cumple el código (no son opcionales):
  - robots.txt de CADA host (el sitio y el almacén de PDF), leído con la regla del RFC 9309: gana la regla más específica.
    (urllib.robotparser aplica la primera coincidencia: con «Disallow: /wp-admin/» antes de «Allow: /wp-admin/admin-ajax.php»
    daba «vedado» aunque el sitio permite ese endpoint expresamente, y es el que usa el listado por año/mes.)
  - Nunca menos de 2 s entre peticiones (una sola conexión, todos los hosts juntos) y User-Agent identificable.
  - No fuerza el acceso: ante 403/429 no reintenta; tras N bloqueos seguidos detiene la corrida. Errores de red/5xx: reintenta
    con espera creciente, lo registra y sigue.
  - Reanudable: cada respuesta del listado se cachea y cada PDF descargado queda en el manifiesto; una corrida nueva no repite nada.
  - Manifiesto de descargas (URL, fecha de descarga, hash, bytes) y registro de eventos en reports/scraping_registro_oficial.jsonl.

Uso:  python -m src.scraping.registro_oficial listar | indices [--max N] | resumen
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from ..config import cargar
from .arcotel import Bloqueado, Cliente

MESES = {"enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7, "agosto": 8, "septiembre": 9,
         "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12}
AJAX = "/wp-admin/admin-ajax.php"


# ------------------------------------------------------------------ robots.txt (RFC 9309)
class ReglasRobots:
    """Reglas de robots.txt para nuestro agente: gana la regla de patrón más largo; a igual largo, Allow."""

    def __init__(self, texto: str, agente: str):
        grupos, ags, reglas, en_reglas = [], [], [], False
        for linea in texto.splitlines():
            linea = linea.split("#", 1)[0].strip()
            if ":" not in linea:
                continue
            clave, valor = (x.strip() for x in linea.split(":", 1))
            clave = clave.lower()
            if clave == "user-agent":
                if en_reglas:
                    grupos.append((ags, reglas))
                    ags, reglas, en_reglas = [], [], False
                ags.append(valor.lower())
            elif clave in ("allow", "disallow"):
                en_reglas = True
                if valor:                                   # «Disallow:» vacío = nada vedado
                    reglas.append((clave == "allow", valor))
        if ags:
            grupos.append((ags, reglas))
        token = agente.split("/")[0].lower()
        propios = [r for a, r in grupos if any(x != "*" and x in token for x in a)]
        genericos = [r for a, r in grupos if "*" in a]
        self.reglas = [x for r in (propios or genericos) for x in r]

    @staticmethod
    def _coincide(patron: str, ruta: str) -> bool:
        fin = patron.endswith("$")
        rx = re.escape(patron.rstrip("$")).replace(r"\*", ".*")
        return re.match(rx + ("$" if fin else ""), ruta) is not None

    def permitido(self, ruta: str) -> bool:
        mejor = None
        for permitir, patron in self.reglas:
            if self._coincide(patron, ruta):
                if mejor is None or len(patron) > mejor[0] or (len(patron) == mejor[0] and permitir):
                    mejor = (len(patron), permitir)
        return True if mejor is None else mejor[1]


# ------------------------------------------------------------------ cliente respetuoso con varios hosts
class ClienteRO(Cliente):
    def __init__(self, cfg_sc: dict, log_path: Path, dormir=time.sleep, reloj=time.monotonic):
        super().__init__(cfg_sc, log_path, dormir, reloj)
        self._reglas: dict[str, ReglasRobots] = {}

    def _reglas_de(self, url: str) -> ReglasRobots:
        p = urlparse(url)
        host = p.netloc.lower()
        if host in self._reglas:
            return self._reglas[host]
        robots = f"{p.scheme}://{p.netloc}/robots.txt"
        for intento in range(self.max_reint + 1):
            self._esperar()
            try:
                r = self.s.get(robots, timeout=self.timeout)
            except requests.RequestException as e:
                self.registrar("error_red", url=robots, intento=intento + 1, detalle=type(e).__name__)
                self._dormir(5 * 2 ** intento)
                continue
            self.n_peticiones += 1
            if r.status_code == 200:
                reglas = ReglasRobots(r.text, self.ua)
            elif r.status_code in (401, 403):
                reglas = ReglasRobots("User-agent: *\nDisallow: /", self.ua)     # RFC 9309: acceso vedado = todo vedado
            else:
                reglas = ReglasRobots("", self.ua)                              # 404 y afines: sin restricciones publicadas
            self.registrar("robots", host=host, codigo=r.status_code, reglas=len(reglas.reglas))
            self._reglas[host] = reglas
            return reglas
        raise Bloqueado(f"no se pudo leer robots.txt de {host}: no se rastrea sin conocer sus reglas")

    def permitido(self, url: str) -> bool:
        p = urlparse(url)
        return self._reglas_de(url).permitido((p.path or "/") + (("?" + p.query) if p.query else ""))

    def post(self, url: str, data: dict):
        """POST con las mismas garantías que get(): robots, 2 s, sin forzar 403/429, reintentos con espera creciente."""
        if not self.permitido(url):
            self.registrar("robots_veda", url=url)
            return None
        for intento in range(self.max_reint + 1):
            self._esperar()
            try:
                r = self.s.post(url, data=data, timeout=self.timeout)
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


# ------------------------------------------------------------------ listados (puros, testeables)
def fecha_es(texto: str) -> str | None:
    """'sábado, 28 febrero 2015' -> '2015-02-28'."""
    m = re.search(r"(\d{1,2})\s+(?:de\s+)?([A-Za-záéíóúñ]+)\s+(?:de\s+)?(\d{4})", texto or "")
    if not m or m.group(2).lower() not in MESES:
        return None
    try:
        return dt.date(int(m.group(3)), MESES[m.group(2).lower()], int(m.group(1))).isoformat()
    except ValueError:
        return None


def descubrir_meses(html: str) -> list[dict]:
    """Árbol año/mes de una página de producto: cada mes trae los identificadores que pide el listado AJAX."""
    s = BeautifulSoup(html, "html.parser")
    filas = []
    for li in s.select("li.kilur-primer-li"):
        anio = next(iter(li.stripped_strings), "")
        if not re.fullmatch(r"\d{4}", anio):
            continue
        for a in li.select("a.post-imagen-link"):
            nombre = a.get("data-name", "")
            if nombre.lower() in MESES:
                filas.append({"anio": int(anio), "mes": MESES[nombre.lower()], "nombre_mes": nombre, "year_id": a["data-year-id"],
                              "mes_id": a["data-mes-id"], "carpeta": a["data-id-carpeta"]})
    return filas


def parsear_listado(html: str) -> tuple[list[dict], int]:
    """(tarjetas, nº de páginas) de la respuesta AJAX de un mes."""
    s = BeautifulSoup(html, "html.parser")
    tarjetas = []
    for c in s.select("div.card__item_post_imagen"):
        titulo = c.select_one("h4.card__title_post_imagen")
        num = c.select_one("h4.card__title_numero_imagen")
        ps = [p.get_text(" ", strip=True) for p in c.select("p.txt_fecha_post_imagen")]
        a = c.select_one("a.cta_post_imagen")
        m = re.search(r"Nº\s*(\d+)", num.get_text(" ", strip=True)) if num else None
        pag = re.search(r"(\d+)\s*P[ÁA]GINAS", ps[1], re.I) if len(ps) > 1 else None
        tarjetas.append({"producto": titulo.get_text(" ", strip=True) if titulo else None,
                         "rotulo": re.sub(r"\s+", " ", num.get_text(" ", strip=True)) if num else None,
                         "numero": int(m.group(1)) if m else None, "fecha": fecha_es(ps[0]) if ps else None,
                         "paginas": int(pag.group(1)) if pag else None, "url": a.get("href") if a else None,
                         "post_id": a.get("data-post-id") if a else None})
    paginas = [int(x["data-page"]) for x in s.select("a.button-post-imagen-link[data-page]") if str(x["data-page"]).isdigit()]
    return tarjetas, max(paginas, default=1)


class Registro:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.sc = cfg["scraping"]["registro_oficial"]
        self.raiz: Path = cfg["_raiz"]
        self.salida = self.raiz / self.sc["salida"]
        self.cli = ClienteRO(self.sc, self.raiz / "reports" / "scraping_registro_oficial.jsonl")
        self.ajax = self.sc["base_url"].rstrip("/") + AJAX

    # ---- listado por mes
    def meses(self, producto: str) -> list[dict]:
        cache = self.salida / "listado" / f"arbol_{producto}.html"
        if cache.exists():
            html = cache.read_text(encoding="utf-8")
        else:
            r = self.cli.get(self.sc["base_url"].rstrip("/") + self.sc["paginas_producto"][producto])
            if r is None:
                return []
            html = r.text
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(html, encoding="utf-8")
        desde = dt.date.fromisoformat(self.sc["desde"])
        hoy = dt.date.fromisoformat(self.cfg["fecha_corrida"]) if isinstance(self.cfg["fecha_corrida"], str) else self.cfg["fecha_corrida"]
        return [m for m in descubrir_meses(html)
                if (m["anio"], m["mes"]) >= (desde.year, desde.month) and (m["anio"], m["mes"]) <= (hoy.year, hoy.month)]

    def listar_mes(self, producto: str, mes: dict) -> list[dict] | None:
        """Tarjetas de un mes (todas las páginas). None si el sitio no respondió (se reintenta en otra corrida)."""
        todas, pagina, total = [], 1, 1
        while pagina <= total:
            cache = self.salida / "listado" / producto / f"{mes['anio']}-{mes['mes']:02d}_p{pagina}.json"
            if cache.exists():
                html = json.loads(cache.read_text(encoding="utf-8"))["data"]
            else:
                r = self.cli.post(self.ajax, {"action": "get_term_post_kilur_con_imagen", "year_id": mes["year_id"], "mes_id": mes["mes_id"],
                                              "name_folder": mes["nombre_mes"], "page": str(pagina), "id_carpeta": mes["carpeta"]})
                if r is None:
                    return None
                try:
                    cuerpo = r.json()
                    html = cuerpo["data"]
                except (ValueError, KeyError, TypeError):
                    self.cli.registrar("respuesta_inesperada", producto=producto, mes=f"{mes['anio']}-{mes['mes']:02d}", pagina=pagina)
                    return None
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps({"data": html}, ensure_ascii=False), encoding="utf-8")
            tarjetas, total = parsear_listado(html)
            for t in tarjetas:
                t.update(producto_clave=producto, anio=mes["anio"], mes=mes["mes"])
            todas += tarjetas
            pagina += 1
        return todas

    def listar(self, producto: str) -> list[dict]:
        filas = []
        for m in self.meses(producto):
            t = self.listar_mes(producto, m)
            if t is None:
                self.cli.registrar("mes_sin_listar", producto=producto, anio=m["anio"], mes=m["mes"])
                continue
            filas += t
        return filas

    # ---- índices mensuales (un PDF pequeño por mes; NO son ediciones)
    def manifiesto_indices(self) -> dict[str, dict]:
        ruta = self.salida / "manifiesto_indices.jsonl"
        if not ruta.exists():
            return {}
        return {json.loads(ln)["url"]: json.loads(ln) for ln in ruta.read_text(encoding="utf-8").splitlines() if ln.strip()}

    def descargar_indice(self, t: dict, max_mb: int = 60) -> dict | None:
        ya = self.manifiesto_indices()
        if t["url"] in ya:
            return ya[t["url"]]
        r = self.cli.get(t["url"], stream=True)
        if r is None or r.status_code != 200:
            self.cli.registrar("descarga_fallida", url=t["url"], codigo=getattr(r, "status_code", None))
            return None
        cuerpo = b""
        for trozo in r.iter_content(65536):
            cuerpo += trozo
            if len(cuerpo) > max_mb * 1024 * 1024:
                self.cli.registrar("descarga_excede_limite", url=t["url"], mb=max_mb)
                return None
        if not cuerpo.startswith(b"%PDF"):
            self.cli.registrar("no_es_pdf", url=t["url"], inicio=cuerpo[:20].decode("latin-1"))
            return None
        nombre = f"indice_{t['fecha']}_n{t['numero']}.pdf"
        destino = self.salida / "indices" / nombre
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(cuerpo)
        fila = {**t, "archivo": f"indices/{nombre}", "bytes": len(cuerpo), "sha256": hashlib.sha256(cuerpo).hexdigest(),
                "fecha_descarga": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "estado": "ok"}
        with open(self.salida / "manifiesto_indices.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(fila, ensure_ascii=False) + "\n")
        return fila


def construir_normas(reg: "Registro") -> tuple[list[dict], list[dict]]:
    """(normas seleccionadas, encabezados vistos). Lee los Índices Mensuales ya descargados; no hace ninguna petición."""
    from .indice_ro import parsear_indice_texto, texto_pdf
    desde = reg.sc["desde"]
    normas, encabezados = [], {}
    for url, m in sorted(reg.manifiesto_indices().items(), key=lambda kv: kv[1]["fecha"]):
        filas = parsear_indice_texto(texto_pdf(reg.salida / m["archivo"]), m["archivo"])
        for f in filas:
            clave = (f["encabezado"], f["emisor"], f["emisor_detalle"])
            e = encabezados.setdefault(clave, {"encabezado": f["encabezado"], "emisor": f["emisor"], "emisor_detalle": f["emisor_detalle"], "entradas": 0, "seleccionadas": 0})
            e["entradas"] += 1
            if f["motivo_seleccion"] and f["fecha_publicacion"] >= desde:
                e["seleccionadas"] += 1
                normas.append({**f, "indice_fecha": m["fecha"], "indice_url": url})
    return normas, sorted(encabezados.values(), key=lambda e: -e["entradas"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("orden", choices=["listar", "indices", "normas", "resumen"])
    ap.add_argument("--max", type=int, default=None, help="máximo de PDF a descargar en esta corrida")
    ap.add_argument("--productos", default="indice,registro_oficial,suplemento,edicion_especial", help="productos a listar (coma)")
    args = ap.parse_args()
    cfg = cargar()
    reg = Registro(cfg)
    try:
        if args.orden == "listar":
            for prod in args.productos.split(","):
                filas = reg.listar(prod)
                ruta = reg.salida / f"listado_{prod}.jsonl"
                ruta.write_text("\n".join(json.dumps(f, ensure_ascii=False) for f in filas) + "\n", encoding="utf-8")
                print(f"{prod}: {len(filas)} entradas · {reg.cli.n_peticiones} peticiones", flush=True)
        elif args.orden == "indices":
            filas = [json.loads(ln) for ln in (reg.salida / "listado_indice.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            desde = cfg["scraping"]["registro_oficial"]["desde"]
            n = 0
            for t in sorted(filas, key=lambda x: x["fecha"] or ""):
                if not t["url"] or (t["fecha"] or "") < desde[:7]:
                    continue
                if args.max is not None and n >= args.max:
                    break
                if t["url"] not in reg.manifiesto_indices():
                    n += 1
                res = reg.descargar_indice(t)
                print(f"  {t['fecha']} Nº {t['numero']}: {'ok' if res else 'FALLÓ'}", flush=True)
        elif args.orden == "normas":
            normas, encabezados = construir_normas(reg)
            lineas = [json.dumps(n, ensure_ascii=False) for n in normas]
            (reg.salida / "manifiesto_normas.jsonl").write_text(chr(10).join(lineas) + chr(10), encoding="utf-8")
            import pandas as pd
            pd.DataFrame(encabezados).to_csv(reg.raiz / "reports" / "ro_encabezados_indices.csv", index=False, encoding="utf-8-sig")
            print(f"normas seleccionadas: {len(normas)} · encabezados distintos: {len(encabezados)}")
    except Bloqueado as e:
        reg.cli.registrar("detenido", motivo=str(e))
        print("DETENIDO:", e)
    reg.cli.registrar("fin", peticiones=reg.cli.n_peticiones)
    print(f"peticiones: {reg.cli.n_peticiones}")


if __name__ == "__main__":
    main()
