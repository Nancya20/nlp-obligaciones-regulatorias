"""Recolección SEMANAL de resoluciones NUEVAS de ARCOTEL para el subconjunto posterior al corte (propuesta `contaminacion_subconjunto_posterior_PROPUESTA.md`, §2.2).

Qué hace (compone el scraper existente `src.scraping.arcotel`, con sus mismas reglas: robots.txt, al menos 2 s entre peticiones, una sola conexión, User-Agent identificable,
sin forzar el acceso ante 403/429):
  1. Lista las publicaciones del sitio (página del Directorio + PDF de medios desde la fecha de corte). Solo metadatos.
  2. Se queda con lo NUEVO: lo que no está en el manifiesto del raspado principal, ni en el de esta recolección, ni en lotes anteriores.
  3. Escribe un lote fechado (`lotes/<fecha>.json` y `.md`) y añade lo visto a `vistos.jsonl` (solo agregado). Cada elemento lleva `posterior_al_corte`
     (la fecha del SITIO es solo un indicador; la de expedición se conoce al leer el documento, que este script NO hace).
  4. Solo con `--descargar`: baja los PDF nuevos a `data/post_corte/pdf/` y los registra en `manifiesto.jsonl` con SHA-256 (reanudable: no repite lo ya bajado).

Lo que NO hace, a propósito:
  - No lee texto de ningún documento ni toca `fragmentos.parquet`, splits, test, gold ni `src.guard`.
  - No descarga ediciones del Registro Oficial: el uso recurrente necesita autorización expresa (la de 2026-09-21 fue puntual). El lote lista lo que quedaría pendiente.
  - No deduplica (necesita texto) ni crea el split `post_corte` (cambio de `run_fase1.py` y `config.yaml`, pendiente de aprobación).
  - No instala ninguna tarea programada: la orden está en `docs/decisiones/recoleccion_semanal_arcotel.md`.

NO hay fecha de corte supuesta. Sale de `config.yaml: anti_contaminacion.cutoffs_llm` (la lista APROBADA: cutoff más tardío + `margen_meses`) o, mientras esa lista esté vacía, se pasa
explícitamente con `--fecha-corte`. Sin ninguna de las dos, el script no hace nada. (La propuesta de `cutoffs_llm` con las fuentes oficiales está en
`docs/decisiones/subconjunto_post_corte_PROPUESTA.md`; `config.yaml` no se cambia hasta que la apruebe la investigadora.)

Procedimiento (manual, sin tarea programada): se corre a mano cada lunes SIN `--descargar`; la investigadora revisa `lotes/<fecha>.md`; solo después, y también a mano, se corre con `--descargar`.

Uso:  python -m src.scraping.recoleccion_semanal [--fecha-corte AAAA-MM-DD] [--descargar] [--max-descargas N] [--salida data/post_corte]
Salida: 0 completa; 2 no hay fecha de corte; 3 el sitio bloqueó (lo obtenido queda registrado; se reanuda en la próxima corrida); 4 ya hay otra corrida en curso.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path

from ..config import cargar
from .arcotel import (Bloqueado, Cliente, agregar_manifiesto, clave_url, construir_candidatos, descargar, leer_manifiesto, listar_directorio,
                      listar_media)

SALIDA_REL = Path("data") / "post_corte"
BLOQUEO_VIGENTE_S = 6 * 3600


class CorridaEnCurso(RuntimeError):
    pass


class SinFechaDeCorte(RuntimeError):
    pass


def sumar_meses(fecha: dt.date, meses: int) -> dt.date:
    """Suma meses de calendario; si el día no existe en el mes de destino, usa el último día de ese mes (2026-11-30 + 3 meses = 2027-02-28)."""
    m = fecha.month - 1 + meses
    anio, mes = fecha.year + m // 12, m % 12 + 1
    ultimo = (dt.date(anio + (mes == 12), mes % 12 + 1, 1) - dt.timedelta(days=1)).day
    return dt.date(anio, mes, min(fecha.day, ultimo))


def fecha_corte_aprobada(anti_contaminacion: dict) -> dt.date | None:
    """Fecha gobernante de la lista APROBADA (`cutoffs_llm`: {modelo: "AAAA-MM-DD"} o {modelo: {"cutoff": "AAAA-MM-DD", fuente, consultado, ...}}): el cutoff más
    tardío más `margen_meses`. None si la lista está vacía (aún sin aprobar)."""
    cutoffs = anti_contaminacion.get("cutoffs_llm") or {}
    if not cutoffs:
        return None
    fechas = [dt.date.fromisoformat(str(v["cutoff"] if isinstance(v, dict) else v)[:10]) for v in cutoffs.values()]
    return sumar_meses(max(fechas), int(anti_contaminacion["margen_meses"]))


def clasificar_respecto_al_corte(fecha_sitio: str | None, corte: dt.date) -> bool | None:
    """True si la fecha de subida al sitio es posterior al corte; False si no; None si el sitio no da fecha (p. ej. un enlace del Directorio)."""
    if not fecha_sitio:
        return None
    return dt.date.fromisoformat(fecha_sitio[:10]) > corte


def leer_vistos(ruta: Path) -> dict[str, dict]:
    if not ruta.is_file():
        return {}
    filas = [json.loads(l) for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {clave_url(f["url"]): f for f in filas}


def detectar_nuevas(candidatos: list[dict], conocidas: set[str], corte: dt.date) -> list[dict]:
    """Candidatos cuya URL no está en `conocidas`, con `posterior_al_corte` añadido. Conserva el orden de entrada."""
    return [{**c, "posterior_al_corte": clasificar_respecto_al_corte(c.get("fecha_sitio"), corte)} for c in candidatos if clave_url(c["url"]) not in conocidas]


class Candado:
    """Un solo proceso a la vez: un archivo creado de forma exclusiva. Un candado de más de 6 h se considera abandonado."""

    def __init__(self, ruta: Path):
        self.ruta = ruta

    def __enter__(self):
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        if self.ruta.exists() and time.time() - self.ruta.stat().st_mtime > BLOQUEO_VIGENTE_S:
            self.ruta.unlink()
        try:
            fd = os.open(self.ruta, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as e:
            raise CorridaEnCurso(f"ya hay una recolección en curso ({self.ruta.name}); si no es cierto, bórrelo") from e
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return self

    def __exit__(self, *a):
        self.ruta.unlink(missing_ok=True)


def _id_de_lote(salida: Path, hoy: dt.date) -> str:
    base, n = hoy.isoformat(), 1
    lote = base
    while (salida / "lotes" / f"{lote}.json").exists():
        n += 1
        lote = f"{base}-{n}"
    return lote


def _resumen_md(lote: dict) -> str:
    nuevas = lote["nuevas"]
    lineas = [f"# Lote {lote['lote']} — recolección de ARCOTEL", "",
              f"Fecha de ejecución: {lote['ejecutado']} · fecha de corte: **{lote['fecha_corte']}** (propuesta; la fecha del sitio es solo un indicador)", "",
              f"- Candidatos listados: {lote['n_candidatos']} · ya conocidos: {lote['n_conocidos']} · **nuevos: {len(nuevas)}**",
              f"- Posteriores al corte (por fecha del sitio): {sum(1 for c in nuevas if c['posterior_al_corte'] is True)} · anteriores: {sum(1 for c in nuevas if c['posterior_al_corte'] is False)} · sin fecha en el sitio: {sum(1 for c in nuevas if c['posterior_al_corte'] is None)}",
              f"- Descargados en esta corrida: {lote['descargas']['ok']} · con problema: {lote['descargas']['con_problema']} · modo: {'descarga' if lote['descargar'] else 'solo metadatos'}", "",
              "| Fecha del sitio | Clase | Posterior al corte | Título | URL |", "|---|---|---|---|---|"]
    for c in nuevas:
        lineas.append(f"| {c.get('fecha_sitio') or '—'} | {c['clase']} | {'sí' if c['posterior_al_corte'] else ('no' if c['posterior_al_corte'] is False else '¿?')} | {c['titulo'][:90].replace('|', '/')} | {c['url']} |")
    lineas += ["", "**Siguiente paso (no automático):** para los que solo traen el extracto de la parte resolutiva, el texto completo llega por el Registro Oficial; ese uso recurrente necesita autorización expresa.", ""]
    return "\n".join(lineas)


def ejecutar(sc: dict, raiz: Path, salida: Path, corte: dt.date, hoy: dt.date, cli, *, descargar_pdfs: bool = False, max_descargas: int | None = None,
             listar_dir=listar_directorio, listar_med=listar_media, descargar_fn=descargar) -> dict:
    """Una recolección completa. Las funciones de listado y descarga se pueden inyectar (las pruebas no usan la red)."""
    salida = Path(salida)
    lote_id = _id_de_lote(salida, hoy)
    anios = list(range(corte.year, hoy.year + 1))
    alcance = set(sc["alcance"])
    cli.registrar("recoleccion_inicio", lote=lote_id, fecha_corte=corte.isoformat(), descargar=descargar_pdfs)
    cli.cargar_robots()
    directorio = listar_dir(cli, sc["pagina_directorio"])
    media = listar_med(cli, {**sc, "desde": corte.isoformat()}, salida / "cache" / lote_id)          # caché propio de cada lote: nunca un listado viejo
    candidatos = construir_candidatos(directorio, media, anios, alcance)
    conocidas = (set(leer_manifiesto(raiz / sc["salida"] / "manifiesto.jsonl")) | set(leer_manifiesto(salida / "manifiesto.jsonl")) | set(leer_vistos(salida / "vistos.jsonl")))
    nuevas = detectar_nuevas(candidatos, conocidas, corte)
    lote = {"lote": lote_id, "ejecutado": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "fecha_corte": corte.isoformat(), "anios": anios, "alcance": sorted(alcance),
            "n_enlaces_directorio": len(directorio), "n_pdf_medios": len(media), "n_candidatos": len(candidatos), "n_conocidos": len(candidatos) - len(nuevas),
            "descargar": descargar_pdfs, "nuevas": nuevas, "descargas": {"ok": 0, "con_problema": 0}, "detenido": None}
    (salida / "lotes").mkdir(parents=True, exist_ok=True)
    for c in nuevas:
        agregar_manifiesto(salida / "vistos.jsonl", {"url": c["url"], "titulo": c["titulo"], "fecha_sitio": c.get("fecha_sitio"), "clase": c["clase"], "lote": lote_id})
    try:
        if descargar_pdfs:
            # Pendientes = todo lo listado que aún no se descargó (no solo lo nuevo de hoy): así se reanuda tras un bloqueo y se baja lo visto en lotes de solo metadatos.
            bajados = set(leer_manifiesto(raiz / sc["salida"] / "manifiesto.jsonl")) | set(leer_manifiesto(salida / "manifiesto.jsonl"))
            for c in [c for c in detectar_nuevas(candidatos, bajados, corte)][:max_descargas]:
                fila = descargar_fn(cli, c, salida / "pdf", sc["max_pdf_mb"])
                fila = {**fila, "lote": lote_id, "posterior_al_corte": c["posterior_al_corte"]}
                agregar_manifiesto(salida / "manifiesto.jsonl", fila)
                cli.registrar("descarga", url=c["url"], estado=fila["estado"], detalle=fila.get("detalle"))
                lote["descargas"]["ok" if fila["estado"] == "ok" else "con_problema"] += 1
    except Bloqueado as e:
        lote["detenido"] = str(e)
        cli.registrar("detenido", motivo=str(e))
        raise
    finally:
        (salida / "lotes" / f"{lote_id}.json").write_text(json.dumps(lote, ensure_ascii=False, indent=1), encoding="utf-8")
        (salida / "lotes" / f"{lote_id}.md").write_text(_resumen_md(lote), encoding="utf-8")
        cli.registrar("recoleccion_fin", lote=lote_id, nuevas=len(nuevas), peticiones=cli.n_peticiones)
    return lote


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fecha-corte", default=None, help="AAAA-MM-DD; si se omite se toma de config.yaml (cutoffs_llm aprobada) y, si está vacía, el script no corre")
    ap.add_argument("--descargar", action="store_true", help="descarga los PDF nuevos (por defecto solo metadatos)")
    ap.add_argument("--max-descargas", type=int, default=None)
    ap.add_argument("--salida", default=None, help=f"carpeta de salida (por defecto {SALIDA_REL.as_posix()})")
    a = ap.parse_args(argv)
    cfg = cargar()
    sc = cfg["scraping"]["arcotel"]
    raiz: Path = cfg["_raiz"]
    salida = Path(a.salida) if a.salida else raiz / SALIDA_REL
    try:
        corte = dt.date.fromisoformat(a.fecha_corte) if a.fecha_corte else fecha_corte_aprobada(cfg.get("anti_contaminacion", {}))
        if corte is None:
            raise SinFechaDeCorte("`anti_contaminacion.cutoffs_llm` está vacío (lista de modelos sin aprobar) y no se pasó --fecha-corte: no se usa ninguna fecha supuesta")
    except SinFechaDeCorte as e:
        print("NO SE EJECUTÓ:", e)
        return 2
    cli = Cliente(sc, raiz / "reports" / "scraping_arcotel.jsonl")
    try:
        with Candado(salida / ".candado"):
            lote = ejecutar(sc, raiz, salida, corte, dt.date.today(), cli, descargar_pdfs=a.descargar, max_descargas=a.max_descargas)
    except CorridaEnCurso as e:
        print("NO SE EJECUTÓ:", e)
        return 4
    except Bloqueado as e:
        print(f"DETENIDO: {e}. Lo obtenido queda en el lote y en el manifiesto; la próxima corrida continúa.")
        return 3
    n = lote["nuevas"]
    print(f"lote {lote['lote']}: {lote['n_candidatos']} candidatos · conocidos {lote['n_conocidos']} · NUEVOS {len(n)} "
          f"(posteriores al corte {sum(1 for c in n if c['posterior_al_corte'] is True)}, anteriores {sum(1 for c in n if c['posterior_al_corte'] is False)}, sin fecha {sum(1 for c in n if c['posterior_al_corte'] is None)})"
          f" · descargas ok {lote['descargas']['ok']} · peticiones {cli.n_peticiones}")
    print(f"resumen: {(salida / 'lotes' / (lote['lote'] + '.md')).relative_to(raiz) if salida.is_relative_to(raiz) else salida / 'lotes' / (lote['lote'] + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
