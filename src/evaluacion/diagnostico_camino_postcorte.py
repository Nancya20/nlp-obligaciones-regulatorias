"""Diagnóstico del CAMINO de código del post-corte (2026-11-21; segunda ampliación del criterio, registrada a las 13:53 en el plan y la bitácora): solo CIFRAS, sin API, sin imprimir texto y SIN comparar nunca con el gold.

Pasa por `src.guard` con el propósito `diagnostico_camino_postcorte` (lee texto del gold congelado y del post-corte SOLO para estadísticas agregadas; no abre etiquetas del gold). Calcula:
  a) intercambio 1: los textos de la principal (los ids salen de las predicciones guardadas, no del gold) por el lector del post-corte y el generador local, solo con B1, B2, BETO y RoBERTalex: «sí» por brazo y % de acuerdo con las predicciones guardadas de la principal;
  b) intercambio 2: los textos del post-corte por el lector y el generador de la principal (los mismos locales): «sí» por brazo y % de acuerdo con las predicciones guardadas del post-corte;
  c) formato agregado de los tres grupos (post-corte, principal y una muestra de entrenamiento): longitud, saltos de línea por 1000 caracteres, % de caracteres no ASCII, mojibake, entidades HTML, escapes literales, espacios duros y de ancho cero, BOM y CRLF en bytes, y % que empiezan con líneas de metadatos;
  d) B1: distribución de coincidencias de patrón por fragmento y condiciones previas de la regla (el código no tiene ninguna: ni longitud máxima, ni sección, ni encabezado); codificadores: % truncado a 256 (MAX_LEN de la inferencia) y a 512 tokens y % de tokens desconocidos.
Los dos lectores (`leer_como_postcorte`, `leer_como_principal`) replican byte a byte la lógica de `_leer_textos_post_corte` y `_leer_textos_de_test` de `evaluacion_final` (una prueba lo comprueba); solo difieren en el prefijo de carpeta de los paquetes.
No cambia código de evaluación ni regenera ninguna predicción.

Uso:  python -m src.evaluacion.diagnostico_camino_postcorte --gold-manifiesto M --gold-paquetes P --pc-manifiesto M --pc-paquetes P --predicciones-principal D --predicciones-postcorte D --modelos-dir D --corridas J --salida S
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

from .. import guard

PROPOSITO = "diagnostico_camino_postcorte"
LOCALES = ("B1", "B2", "E-beto", "E-robertalex")
CODIFICADORES = {"E-robertalex": "robertalex", "E-beto": "beto"}
RX_MOJIBAKE = re.compile("Ã|Â|â€")
RX_ENTIDAD = re.compile(r"&(?:[A-Za-z]{2,8}|#\d{1,6}|#[xX][0-9A-Fa-f]{1,6});")
RX_ESCAPE = re.compile(r"\\[ntr]|\\u[0-9a-fA-F]{4}|\\x[0-9a-fA-F]{2}")
RX_METADATOS = re.compile(r"^\s*(?:#|---|\[|<|(?:frag_id|doc_id|norma|fuente|archivo|fecha|t[ií]tulo|documento|secci[oó]n|id)\s*[:=])", re.I)
ANCHO_CERO = "​‌‍⁠﻿"


class DiagnosticoInvalido(RuntimeError):
    pass


# ------------------------------------------------------------------ lectores (réplicas de los de evaluacion_final)
def _leer(manifiesto: Path, paquetes: Path, patron: str, ids: list[str] | None) -> dict[str, bytes]:
    with open(manifiesto, encoding="utf-8-sig", newline="") as fh:
        man = {r["frag_id"]: r for r in csv.DictReader(fh)}
    disponibles = {}
    for d in sorted(Path(paquetes).glob(patron)):
        for f in d.glob("frag_*.txt"):
            disponibles.setdefault(f.name, f)
    out = {}
    for fid in (ids if ids is not None else list(man)):
        r = man.get(fid)
        if r is None:
            raise DiagnosticoInvalido("un fragmento no está en el manifiesto")
        ruta = disponibles.get(r["nombre_opaco"])
        if ruta is None:
            raise DiagnosticoInvalido("falta un documento en los paquetes")
        b = ruta.read_bytes()
        if hashlib.sha256(b).hexdigest() != r["sha256"].strip():
            raise DiagnosticoInvalido("un documento no coincide con el SHA-256 del manifiesto")
        out[fid] = b
    return out


def leer_como_postcorte(manifiesto: Path, paquetes: Path, patron: str = "paquete_postcorte_*/documentos", ids: list[str] | None = None) -> dict[str, bytes]:
    """Lógica de `_leer_textos_post_corte` (todas las filas del manifiesto, carpetas `paquete_postcorte_*`)."""
    return _leer(manifiesto, paquetes, patron, ids)


def leer_como_principal(manifiesto: Path, paquetes: Path, ids: list[str], patron: str = "paquete_gold_*/documentos") -> dict[str, bytes]:
    """Lógica de `_leer_textos_de_test` con manifiesto (los ids dados, carpetas `paquete_gold_*`)."""
    return _leer(manifiesto, paquetes, patron, ids)


# ------------------------------------------------------------------ predictores locales (mismas funciones que `predicciones_final.generar`)
class PredictorLocal:
    def __init__(self, modelos_dir: Path, corridas: Path, b2=None, predictor_encoders=None):
        from . import inferir_encoders as enc
        from . import predicciones_final as pf
        self.enc, self.pf = enc, pf
        self.modelos_dir = Path(modelos_dir)
        reg = json.loads(Path(corridas).read_text(encoding="utf-8"))
        self.sha = {c["corrida"]: c["sha256_checkpoint_mejor_pt"] for c in reg["corridas"]}
        self.b2 = b2 if b2 is not None else pf.entrenar_b2_desde_corpus()
        self.predecir_enc = predictor_encoders or enc.predecir
        self._verificados = set()

    def predecir(self, textos: list[str]) -> dict[str, list[str]]:
        """{brazo: ['si'|'no', ...]} para B1, B2, E-beto y E-robertalex (semilla 42, la representante)."""
        from ..train.baseline import clasificar_reglas_aprobado
        out = {"B1": [clasificar_reglas_aprobado(t)["es_obligacion"] for t in textos]}
        cab_es, cab_tipo, _, _ = self.b2
        out["B2"] = [d["es_obligacion"] for d in self.pf.predecir_b2(cab_es, cab_tipo, textos)]
        for brazo, nombre in CODIFICADORES.items():
            ck = f"{nombre}_s42"
            if ck not in self._verificados:
                self.enc.verificar_checkpoint(self.modelos_dir / ck, self.sha.get(ck))
                self._verificados.add(ck)
            p_es, p_tipo, _, _ = self.predecir_enc(self.modelos_dir / ck, textos)
            out[brazo] = [self.enc.decision(float(pe), pt)["es_obligacion"] for pe, pt in zip(p_es, p_tipo)]
        return out


def _guardadas(carpeta: Path, ids: list[str]) -> dict[str, list[str]]:
    out = {}
    for b in LOCALES:
        filas = {}
        for l in (Path(carpeta) / f"{b}.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                p = r["prediccion"]
                filas[r["frag_id"]] = p.get("es_obligacion") if isinstance(p, dict) else p
        out[b] = [filas[i] for i in ids]
    return out


def intercambio(textos: list[str], ids: list[str], predictor, carpeta_guardadas: Path) -> dict:
    """«sí» por brazo y % de acuerdo con las predicciones guardadas del MISMO conjunto (solo predicciones; nunca el gold)."""
    nuevas, viejas = predictor.predecir(textos), _guardadas(carpeta_guardadas, ids)
    n = len(ids)
    return {b: {"n": n, "si_ahora": sum(x == "si" for x in nuevas[b]), "si_guardadas": sum(x == "si" for x in viejas[b]),
                "acuerdo_pct": round(100 * sum(a == c for a, c in zip(nuevas[b], viejas[b])) / n, 1)} for b in LOCALES}


# ------------------------------------------------------------------ formato agregado
def _resumen(xs, d=1):
    return {"min": round(min(xs), d), "mediana": round(statistics.median(xs), d), "max": round(max(xs), d)}


def formato(textos: list[str], crudos: list[bytes] | None = None) -> dict:
    n = len(textos)
    lon = [len(t) for t in textos]
    nl = [1000 * t.count("\n") / max(1, len(t)) for t in textos]
    total, no_ascii = sum(lon), sum(1 for t in textos for c in t if ord(c) > 127)
    pct = lambda k: round(100 * k / n, 1)  # noqa: E731
    r = {"n": n, "longitud_caracteres": _resumen(lon, 0), "saltos_de_linea_por_1000_caracteres": _resumen(nl, 2), "pct_caracteres_no_ascii": round(100 * no_ascii / max(1, total), 2),
         "pct_textos_con_mojibake": pct(sum(bool(RX_MOJIBAKE.search(t)) for t in textos)), "pct_textos_con_entidades_html": pct(sum(bool(RX_ENTIDAD.search(t)) for t in textos)),
         "pct_textos_con_escapes_literales": pct(sum(bool(RX_ESCAPE.search(t)) for t in textos)), "pct_textos_con_espacio_duro": pct(sum(" " in t for t in textos)),
         "pct_textos_con_ancho_cero": pct(sum(any(c in t for c in ANCHO_CERO) for t in textos)), "pct_textos_con_retorno_de_carro": pct(sum("\r" in t for t in textos)),
         "pct_textos_que_empiezan_con_metadatos": pct(sum(bool(RX_METADATOS.match(next((l for l in t.splitlines() if l.strip()), ""))) for t in textos))}
    if crudos is not None:
        r["bytes"] = {"pct_con_bom": pct(sum(b[:3] == b"\xef\xbb\xbf" for b in crudos)), "pct_con_crlf": pct(sum(b"\r\n" in b for b in crudos)), "pct_utf8_valido": pct(sum(_utf8(b) for b in crudos))}
    return r


def _utf8(b: bytes) -> bool:
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


# ------------------------------------------------------------------ B1 y codificadores
def coincidencias_b1(textos: list[str]) -> dict:
    """Distribución (cuántos fragmentos) del número de patrones y de clases de B1 que coinciden por fragmento. B1 no tiene condiciones previas de longitud, sección ni encabezado."""
    from collections import Counter
    from ..segment.heuristica_modal import _PRECEDENCIA, _RX
    from ..segment.heuristica_modal import sin_tildes
    pat, cla = Counter(), Counter()
    por_clase = Counter()
    for t in textos:
        u = sin_tildes(t.lower())
        hits = {c: sum(1 for rx in _RX[c] if rx.search(u)) for c in _PRECEDENCIA}
        pat[sum(hits.values())] += 1
        cla[sum(1 for v in hits.values() if v)] += 1
        for c, v in hits.items():
            por_clase[c] += v > 0
    return {"n": len(textos), "fragmentos_por_numero_de_patrones": dict(sorted(pat.items())), "fragmentos_por_numero_de_clases": dict(sorted(cla.items())), "fragmentos_con_alguna_coincidencia_por_clase": dict(sorted(por_clase.items())),
            "condiciones_previas": "ninguna en el código (sin longitud máxima, sección ni encabezado): la regla aplica expresiones regulares al texto en minúsculas y sin tildes"}


def tokenizacion(textos: list[str], carpeta: Path) -> dict:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(carpeta, local_files_only=True)
    ids = tok(textos, truncation=False, add_special_tokens=True)["input_ids"]
    largos = [len(x) for x in ids]
    unk = tok.unk_token_id
    total = sum(largos)
    desconocidos = sum(1 for x in ids for i in x if i == unk)
    n = len(textos)
    return {"n": n, "tokens_por_fragmento": _resumen(largos, 0), "pct_truncados_a_256": round(100 * sum(l > 256 for l in largos) / n, 1), "pct_truncados_a_512": round(100 * sum(l > 512 for l in largos) / n, 1),
            "pct_tokens_desconocidos": round(100 * desconocidos / max(1, total), 3)}


def muestra_entrenamiento(parquet: Path, n: int = 200, semilla: int = 42) -> list[str]:
    import pandas as pd
    f = pd.read_parquet(parquet, columns=["texto", "split", "candidato"], filters=[("split", "==", "train")])
    assert set(f.split.unique()) <= {"train"}
    f = f[f.candidato.astype(bool) & f.texto.notna()]
    return f.sample(n=min(n, len(f)), random_state=semilla).texto.tolist()


def diagnosticar(pc_bytes: dict, pr_bytes: dict, train: list[str], predictor, pred_pr: Path, pred_pc: Path, modelos_dir: Path | None = None) -> dict:
    ids_pc, ids_pr = list(pc_bytes), list(pr_bytes)
    t_pc, t_pr = [pc_bytes[i].decode("utf-8") for i in ids_pc], [pr_bytes[i].decode("utf-8") for i in ids_pr]
    res = {"intercambio_1_principal_por_el_camino_del_postcorte": intercambio(t_pr, ids_pr, predictor, pred_pr),
           "intercambio_2_postcorte_por_el_camino_de_la_principal": intercambio(t_pc, ids_pc, predictor, pred_pc),
           "formato": {"postcorte_31": formato(t_pc, list(pc_bytes.values())), "principal_134": formato(t_pr, list(pr_bytes.values())), "train_200": formato(train)},
           "b1": {"postcorte_31": coincidencias_b1(t_pc), "principal_134": coincidencias_b1(t_pr), "train_200": coincidencias_b1(train)}}
    if modelos_dir is not None:
        res["codificadores"] = {nombre: {g: tokenizacion(ts, Path(modelos_dir) / f"{nombre}_s42") for g, ts in (("postcorte_31", t_pc), ("principal_134", t_pr), ("train_200", train))} for nombre in CODIFICADORES.values()}
    res["nota"] = "solo cifras agregadas; sin API; el texto no se imprime ni se guarda; nunca se compara con el gold"
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("gold-manifiesto", "gold-paquetes", "pc-manifiesto", "pc-paquetes", "predicciones-principal", "predicciones-postcorte", "modelos-dir", "corridas", "salida"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--parquet", type=Path, default=None)
    a = ap.parse_args(argv)
    from .evaluacion_final import PARQUET
    guard.autorizar_test("diagnóstico del camino de código y del formato del post-corte: estadísticas agregadas de texto del gold congelado y del post-corte y predicciones locales; sin API, sin etiquetas del gold", PROPOSITO, gold=True)
    try:
        ids_pr = [json.loads(l)["frag_id"] for l in (a.predicciones_principal / "B1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        pr = leer_como_postcorte(a.gold_manifiesto, a.gold_paquetes, "paquete_gold_*/documentos", ids_pr)         # intercambio 1: lector del post-corte sobre los 134
        pc = leer_como_principal(a.pc_manifiesto, a.pc_paquetes, list(_ids(a.pc_manifiesto)), "paquete_postcorte_*/documentos")    # intercambio 2: lector de la principal sobre los 31
        tr = muestra_entrenamiento(a.parquet or PARQUET, 200)
        res = diagnosticar(pc, pr, tr, PredictorLocal(a.modelos_dir, a.corridas), a.predicciones_principal, a.predicciones_postcorte, a.modelos_dir)
    except DiagnosticoInvalido as e:
        print("NO CALCULADO:", e, file=sys.stderr)
        return 2
    a.salida.mkdir(parents=True, exist_ok=True)
    (a.salida / "diagnostico_camino_postcorte.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


def _ids(manifiesto: Path):
    with open(manifiesto, encoding="utf-8-sig", newline="") as fh:
        return [r["frag_id"] for r in csv.DictReader(fh)]


if __name__ == "__main__":
    sys.exit(main())
