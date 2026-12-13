"""Predicciones de los 10 brazos para la evaluación final (puerta 3): UN solo código, el mismo en la prueba en seco (fragmentos de VALIDATION) y en la corrida real (los 134 del gold).

Brazos (los mismos de `evaluacion_final.BRAZOS`, una carpeta con un `<brazo>.jsonl` cada uno, `{"frag_id", "prediccion": decisión | "SIN_PREDICCION", "costo_usd", ...}`):
  B1            detector de marcadores deónticos traducido al esquema aprobado (`train.baseline.clasificar_reglas_aprobado`).
  B2            TF-IDF + SVM lineal (1–2 gramas, `max_features` y `C` de la CV con purga registrada: 30 000 y 50,78; pesos balanceados), entrenado con las etiquetas DÉBILES de train
                (clase heurística traducida al esquema aprobado), dos cabezas (`es_obligacion` y `tipo`); no predice destinatario.
  E-robertalex / E-beto   el checkpoint de la semilla 42 (representante de los codificadores), EN LOCAL (CPU; nunca en la VM). Antes de predecir se verifican los SHA-256 de cada archivo y de `mejor.pt`.
                Las semillas 43 y 44 se predicen aparte (`encoders_semillas/`), solo para la media y la desviación descriptivas.
  Z / F / R × GPT-5.5 y Claude Opus 5   por el banco (`banco.corrida.correr`), con la configuración sellada, el tope de gasto de la orden y el tope total del banco; solo normas públicas.
Garantías: ningún fragmento confidencial; todas las predicciones se validan con `metricas_aprobado.normalizar` antes de darlas por buenas; si el tope de gasto se alcanza, TODA la corrida se declara incompleta
(no se evalúa con brazos a medias). Este módulo no abre test ni gold: recibe los fragmentos ya elegidos (el acceso al texto de prueba, bajo `src.guard`, lo hace `evaluacion_final`).

Uso (prueba en seco, validation, sin test ni gold):
  python -m src.evaluacion.predicciones_final prueba-en-seco --n 10 --api real --tope-usd 1 --salida D:/.../prueba_en_seco --modelos-dir D:/.../modelos --corridas tesis/resultados/encoders_vm_corridas_v1.json
  (`--api simulado` usa respuestas falsas del banco: sin red ni gasto.)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Callable

import pandas as pd

from ..banco import cache as cache_mod
from ..banco.clientes import ClienteSimulado, crear_cliente
from ..banco.config import cargar
from ..banco.corrida import SIN_PREDICCION, correr, exportar
from ..banco.gasto import ControlGasto, TopeExcedido
from ..eval.metricas_aprobado import normalizar
from ..train.baseline import clasificar_reglas_aprobado, decision_desde_clase
from . import inferir_encoders as enc

RAIZ = Path(__file__).resolve().parents[2]
BRAZOS = ("B1", "B2", "Z-gpt", "Z-claude", "F-gpt", "F-claude", "R-gpt", "R-claude", "E-robertalex", "E-beto")
LLM = {"Z-gpt": ("gpt-5.5", "Z"), "Z-claude": ("claude-opus-5", "Z"), "F-gpt": ("gpt-5.5", "F"), "F-claude": ("claude-opus-5", "F"),
       "R-gpt": ("gpt-5.5", "R"), "R-claude": ("claude-opus-5", "R")}
CODIFICADORES = {"E-robertalex": "robertalex", "E-beto": "beto"}
SEMILLA_REPRESENTANTE = 42
SEMILLAS_DESCRIPTIVAS = (43, 44)
B2_CONFIG = {"max_features": 30_000, "ngramas": [1, 2], "C": 50.78, "class_weight": "balanced", "semilla": 42, "sublinear_tf": True, "etiquetas": "débiles (clase heurística traducida al esquema aprobado) de train",
             "fuente": "docs/decisiones/resultado_cv_por_documento.md (CV con purga)"}
ZONA = ("dispositivo", "anexo")
PARQUET = RAIZ / "data" / "interim_v2" / "fragmentos.parquet"
CONFIDENCIALES = RAIZ / "data" / "interim_v2" / "documentos_confidenciales.csv"
REGISTRO_GLOBAL = RAIZ / "data" / "banco" / "gasto_global.jsonl"
COLUMNAS = ("frag_id", "doc_id", "texto")


class PrediccionesIncompletas(RuntimeError):
    """Se alcanzó el tope de gasto, una predicción es inválida o falta un brazo: no se evalúa con brazos a medias."""


def _sha_archivo(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _sha_codigo(*rutas: str) -> dict:
    return {r: _sha_archivo(RAIZ / r) for r in rutas}


# ------------------------------------------------------------------------------------------------------ descripción de los brazos (para la orden)
def describir_brazos(cfg, modelos_dir: Path, corridas: Path) -> list[dict]:
    """Los 10 brazos con la versión exacta de cada modelo y la huella de cada checkpoint, CALCULADAS de los archivos (nunca a mano); es lo que la orden de la puerta 3 fija y lo que
    la corrida real vuelve a calcular y compara antes de abrir nada."""
    reg = json.loads(Path(corridas).read_text(encoding="utf-8"))
    sha_ck = {c["corrida"]: c["sha256_checkpoint_mejor_pt"] for c in reg["corridas"]}
    out = [{"brazo": "B1", "tipo": "reglas", "modelo": "detector de marcadores deónticos (train.baseline.clasificar_reglas_aprobado)", "huella_codigo": _sha_codigo("src/train/baseline.py")},
           {"brazo": "B2", "tipo": "tfidf_svm", "modelo": "TF-IDF + LinearSVC", "configuracion": B2_CONFIG, "huella_codigo": _sha_codigo("src/train/baseline.py", "src/evaluacion/predicciones_final.py")}]
    for brazo, (modelo, letra) in LLM.items():
        p = cfg.modelo(modelo)
        out.append({"brazo": brazo, "tipo": "llm", "modelo": p["id"], "api": p.get("api"), "brazo_del_banco": letra, "version_config_banco": cfg.version, "huella_config_banco": cfg.huella_de(modelo, letra)})
    for brazo, nombre in CODIFICADORES.items():
        ck = f"{nombre}_s{SEMILLA_REPRESENTANTE}"
        hs = enc.verificar_checkpoint(Path(modelos_dir) / ck, sha_ck.get(ck))
        extra = {}
        for s in SEMILLAS_DESCRIPTIVAS:
            n = f"{nombre}_s{s}"
            extra[n] = enc.verificar_checkpoint(Path(modelos_dir) / n, sha_ck.get(n))["mejor.pt"]
        out.append({"brazo": brazo, "tipo": "codificador", "checkpoint": ck, "sha256_mejor_pt": hs["mejor.pt"], "semillas_descriptivas_sha256_mejor_pt": extra})
    orden = {b: i for i, b in enumerate(BRAZOS)}
    return sorted(out, key=lambda x: orden[x["brazo"]])


# ------------------------------------------------------------------------------------------------------ B2
def _pipeline_svm(textos, etiquetas):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC
    c = B2_CONFIG
    pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=c["max_features"], ngram_range=tuple(c["ngramas"]), sublinear_tf=c["sublinear_tf"])),
                     ("clf", LinearSVC(C=c["C"], random_state=c["semilla"], class_weight=c["class_weight"]))])
    pipe.fit(list(textos), list(etiquetas))
    return pipe


def entrenar_b2(train: pd.DataFrame, confidenciales: set[str]):
    """B2 con la configuración registrada (`B2_CONFIG`). `train`: split train con candidato, seccion, heur_modal, doc_id, texto. Devuelve (cabeza es, cabeza tipo, n_train, n_obligaciones)."""
    tr = train[(train.split == "train") & train.candidato.astype(bool) & train.seccion.isin(ZONA) & train.heur_modal.notna() & ~train.doc_id.isin(confidenciales)]
    dec = [decision_desde_clase(c.upper()) for c in tr.heur_modal]
    es = ["si" if d["es_obligacion"] == "si" else "no" for d in dec]
    textos = tr.texto.tolist()
    cab_es = _pipeline_svm(textos, es)
    ob = [i for i, e in enumerate(es) if e == "si"]
    cab_tipo = _pipeline_svm([textos[i] for i in ob], [dec[i]["pares"][0]["tipo"] for i in ob])
    return cab_es, cab_tipo, len(tr), len(ob)


def predecir_b2(cab_es, cab_tipo, textos: list[str]) -> list[dict]:
    es = list(cab_es.predict(textos))
    si = [i for i, e in enumerate(es) if e == "si"]
    tipos = dict(zip(si, cab_tipo.predict([textos[i] for i in si]))) if si else {}
    return [({"es_obligacion": "si", "pares": [{"tipo": tipos[i], "destinatario": None}], "evidencia": t, "motivo": None} if i in tipos
             else {"es_obligacion": "no", "pares": [], "evidencia": "", "motivo": None}) for i, t in enumerate(textos)]


def entrenar_b2_desde_corpus(parquet: Path = PARQUET, confidenciales_csv: Path = CONFIDENCIALES):
    """Lee SOLO el split train (filtro al leer) y entrena B2. El test, validation y el gold ni se cargan."""
    from ..lectura_segura import leer_fragmentos                      # API segura: filtra por split AL LEER y exige columnas explícitas
    f = leer_fragmentos(parquet, ["train"], ["frag_id", "doc_id", "candidato", "seccion", "texto", "heur_modal"])
    assert set(f.split.unique()) == {"train"}
    conf = set(pd.read_csv(confidenciales_csv, encoding="utf-8-sig").doc_id)
    return entrenar_b2(f, conf)


# ------------------------------------------------------------------------------------------------------ escritura y verificación
def _escribir(ruta: Path, filas: list[dict]) -> str:
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        for r in filas:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return _sha_archivo(Path(ruta))


def _fila(frag_id: str, pred, **extra) -> dict:
    return {"frag_id": frag_id, "prediccion": pred, "costo_usd": 0.0, **extra}


def verificar_carpeta(carpeta: Path, frag_ids: list[str], brazos=BRAZOS) -> dict:
    """Comprueba que cada brazo tiene su archivo, todos los fragmentos, y que cada predicción es una decisión válida del esquema aprobado (o SIN_PREDICCION). Devuelve el informe por brazo."""
    inf = {}
    for b in brazos:
        p = Path(carpeta) / f"{b}.jsonl"
        if not p.is_file():
            raise PrediccionesIncompletas(f"falta el archivo del brazo {b}")
        lineas = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        ids = [r["frag_id"] for r in lineas]
        if sorted(ids) != sorted(frag_ids):
            raise PrediccionesIncompletas(f"{b}: los fragmentos del archivo no coinciden con los pedidos (hay {len(set(ids))} de {len(frag_ids)})")
        sin, invalidas = 0, 0
        for r in lineas:
            if r["prediccion"] == SIN_PREDICCION:
                sin += 1
                continue
            try:
                normalizar(r["prediccion"])
            except (ValueError, TypeError, KeyError):
                invalidas += 1
        if invalidas:
            raise PrediccionesIncompletas(f"{b}: {invalidas} predicciones no son una decisión válida del esquema aprobado")
        inf[b] = {"n": len(lineas), "sin_prediccion": sin, "costo_usd": round(sum(r.get("costo_usd", 0.0) for r in lineas), 6), "sha256": _sha_archivo(p)}
    return inf


# ------------------------------------------------------------------------------------------------------ generación
def generar(fragmentos: pd.DataFrame, salida: Path, *, cfg, modelos_dir: Path, corridas: Path, tope_usd: float, entrenamiento_b2: Callable | None = None,
            predictor_encoders: Callable | None = None, fabrica_cliente: Callable | None = None, indice=None, cache_dir: Path | None = None,
            registro_global: Path | None = None, simulado: bool = False, brazos=BRAZOS, esperas=None, compartido: dict | None = None) -> dict:
    """Genera `<brazo>.jsonl` para cada brazo en `salida` y devuelve el informe (tiempos, costos, huellas). `fragmentos`: frag_id, doc_id, texto (y grupo para R).
    Solo normas públicas: si trae `confidencial` verdadero en algún fragmento, se detiene. `compartido`: estado que se reutiliza entre conjuntos en la MISMA corrida (B2 entrenado, índice de recuperación,
    descripción de los brazos y, sobre todo, el control de gasto: el tope de la orden es UNO para todos los conjuntos)."""
    comp = compartido if compartido is not None else {}
    faltan = [c for c in COLUMNAS if c not in fragmentos.columns]
    if faltan:
        raise ValueError(f"a los fragmentos les faltan columnas: {faltan}")
    if "confidencial" in fragmentos.columns and fragmentos["confidencial"].fillna(False).astype(bool).any():
        raise PrediccionesIncompletas("hay fragmentos de documentos confidenciales: solo normas públicas pueden ir a las APIs")
    if fragmentos.frag_id.duplicated().any():
        raise ValueError("frag_id repetido")
    fr = fragmentos.sort_values("frag_id").reset_index(drop=True)
    textos, ids = fr.texto.tolist(), fr.frag_id.tolist()
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    informe: dict = {"n_fragmentos": len(fr), "tope_usd": tope_usd, "simulado": simulado, "tiempos_s": {}, "huellas_checkpoints": {}}
    if "brazos" not in comp:
        comp["brazos"] = describir_brazos(cfg, modelos_dir, corridas) if modelos_dir else None
    informe["brazos"] = comp["brazos"]
    # B1
    t0 = time.time()
    _escribir(salida / "B1.jsonl", [_fila(i, clasificar_reglas_aprobado(t), brazo="B1") for i, t in zip(ids, textos)])
    informe["tiempos_s"]["B1"] = round(time.time() - t0, 3)
    # B2
    t0 = time.time()
    if "b2" not in comp:
        comp["b2"] = (entrenamiento_b2 or entrenar_b2_desde_corpus)()
    cab_es, cab_tipo, n_tr, n_ob = comp["b2"]
    preds = predecir_b2(cab_es, cab_tipo, textos)
    _escribir(salida / "B2.jsonl", [_fila(i, p, brazo="B2") for i, p in zip(ids, preds)])
    informe["tiempos_s"]["B2"] = round(time.time() - t0, 3)
    informe["b2"] = {"n_entrenamiento": n_tr, "n_obligaciones": n_ob, "configuracion": B2_CONFIG}
    # codificadores (local; semilla 42 = representante; 43 y 44 aparte, descriptivas)
    reg = json.loads(Path(corridas).read_text(encoding="utf-8"))
    sha_ck = {c["corrida"]: c["sha256_checkpoint_mejor_pt"] for c in reg["corridas"]}
    predecir = predictor_encoders or enc.predecir
    for brazo, nombre in CODIFICADORES.items():
        for semilla in (SEMILLA_REPRESENTANTE, *SEMILLAS_DESCRIPTIVAS):
            ck = f"{nombre}_s{semilla}"
            hs = enc.verificar_checkpoint(Path(modelos_dir) / ck, sha_ck.get(ck))               # SHA-256 verificados ANTES de cargar nada
            t0 = time.time()
            p_es, p_tipo, seg, epoca = predecir(Path(modelos_dir) / ck, textos)
            filas = [_fila(i, enc.decision(float(pe), pt), modelo_exacto=ck, p_es=round(float(pe), 6)) for i, pe, pt in zip(ids, p_es, p_tipo)]
            ruta = salida / (f"{brazo}.jsonl" if semilla == SEMILLA_REPRESENTANTE else f"encoders_semillas/{ck}.jsonl")
            _escribir(ruta, filas)
            informe["huellas_checkpoints"][ck] = hs["mejor.pt"]
            informe["tiempos_s"][ck] = round(time.time() - t0, 2)
    # brazos de API
    g = cfg.parametros["gasto"]
    if "control" not in comp:                                              # un solo control (y un solo tope) para todos los conjuntos de la corrida
        if simulado:
            comp["control"] = ControlGasto(tope_usd=tope_usd, registro=salida / "gasto.jsonl")
        else:
            comp["control"] = ControlGasto(tope_usd=tope_usd, registro=salida / "gasto.jsonl", tope_total_usd=float(g["tope_total_usd"]), aviso_usd=float(g["aviso_usd"]),
                                           registro_global=registro_global or REGISTRO_GLOBAL)
        comp["gastado_previo"] = 0.0
    control = comp["control"]
    gasto_antes = control.gastado
    if "cache" not in comp:
        comp["cache"] = cache_mod.CacheDisco(Path(cache_dir) if cache_dir else RAIZ / "data" / "banco" / ("cache_pred_simulado" if simulado else "cache_pred"))
    cache = comp["cache"]
    indice = indice if indice is not None else comp.get("indice")
    from ..banco.rag import Indice, cargar_corpus
    for brazo in [b for b in brazos if b in LLM]:
        modelo, letra = LLM[brazo]
        if letra == "R" and indice is None:
            indice = Indice(cargar_corpus(cfg.rag), cfg.rag)
            comp["indice"] = indice
        cliente = (fabrica_cliente or (lambda m: crear_cliente(cfg, m, dry_run=simulado)))(modelo)
        t0 = time.time()
        try:
            res = correr(cfg, modelo, letra, fr, cliente, cache, control, indice=indice if letra == "R" else None, **({"esperas": esperas} if esperas is not None else {}))
        except TopeExcedido as e:
            raise PrediccionesIncompletas(f"se alcanzó el tope de gasto ({tope_usd} USD) en {brazo}: la evaluación no se corre con brazos a medias ({e})") from e
        exportar(res, salida / f"{brazo}.jsonl")
        informe["tiempos_s"][brazo] = round(time.time() - t0, 2)
    informe["gasto_api_usd"] = round(control.gastado - gasto_antes, 6)                 # lo gastado en ESTE conjunto
    informe["gasto_api_acumulado_de_la_corrida_usd"] = round(control.gastado, 6)
    informe["gasto_acumulado_del_banco_usd"] = round(control.total_global, 6)
    informe["verificacion"] = verificar_carpeta(salida, ids, brazos)
    informe["costos_por_fragmento_api_usd"] = {b: round(v["costo_usd"] / len(fr), 5) for b, v in informe["verificacion"].items() if b in LLM}
    (salida / "PREDICCIONES_INFORME.json").write_text(json.dumps(informe, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return informe


# ------------------------------------------------------------------------------------------------------ prueba en seco (validation)
def prueba_en_seco(n: int, salida: Path, modelos_dir: Path, corridas: Path, *, api: str, tope_usd: float, config: str = "v1") -> dict:
    """El MISMO `generar`, con los primeros `n` fragmentos de la submuestra de VALIDATION (sin copias de train): ni test ni gold; sin `guard`."""
    from ..banco.muestra import muestra_validacion
    cfg = cargar(config)
    m = muestra_validacion().sort_values("frag_id").head(n)
    assert set(m.get("split", ["val"])) <= {"val"}
    return generar(m[["frag_id", "doc_id", "texto", "grupo"]], salida, cfg=cfg, modelos_dir=modelos_dir, corridas=corridas, tope_usd=tope_usd, simulado=(api == "simulado"),
                   cache_dir=RAIZ / "data" / "banco" / ("cache_pred_simulado" if api == "simulado" else "cache_pred_prueba_en_seco"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prueba-en-seco")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--api", choices=["simulado", "real"], default="simulado")
    p.add_argument("--tope-usd", type=float, default=1.0)
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--modelos-dir", type=Path, required=True)
    p.add_argument("--corridas", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.api == "real" and a.tope_usd > 1.0:
        ap.error("la prueba en seco con la API real tiene un tope de 1 USD")
    try:
        inf = prueba_en_seco(a.n, a.salida, a.modelos_dir, a.corridas, api=a.api, tope_usd=a.tope_usd)
    except PrediccionesIncompletas as e:
        print("PREDICCIONES INCOMPLETAS:", e, file=sys.stderr)
        return 2
    print(json.dumps({"n_fragmentos": inf["n_fragmentos"], "simulado": inf["simulado"], "gasto_api_usd": inf["gasto_api_usd"], "tiempos_s": inf["tiempos_s"],
                      "costos_por_fragmento_api_usd": inf["costos_por_fragmento_api_usd"],
                      "archivos": {b: {k: v[k] for k in ("n", "sin_prediccion", "costo_usd")} for b, v in inf["verificacion"].items()}}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
