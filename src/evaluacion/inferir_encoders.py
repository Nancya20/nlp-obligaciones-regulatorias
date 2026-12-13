"""Inferencia de los codificadores YA ENTRENADOS (BETO y RoBERTalex, semillas 42, 43 y 44) sobre VALIDATION, en local y SIN reentrenar (decisión de la investigadora, 2026-11-17).

Qué hace:
  1. Verifica los SHA-256 ANTES de usar nada: cada archivo de la carpeta de un checkpoint contra su `SHA256SUMS.txt`; `mejor.pt` contra el SHA-256 registrado en la corrida original
     (`tesis/resultados/encoders_vm_corridas_v1.json`); y el `val.jsonl` contra la huella de validation que se usó al entrenar. Si algo no coincide, se detiene (salida 2) sin predecir.
  2. Carga el modelo exactamente como en el entrenamiento (`gpu_vm/entrenar_encoder.py`): encoder sin pooler + dos cabezas sobre el primer token (`es_obligacion`: 1 logit; `tipo`: 3 logits, multietiqueta),
     longitud máxima 256, umbral 0,5. Los checkpoints son de nuestro entrenamiento y su huella ya se comprobó (se carga con `weights_only`).
  3. Predice TODO validation (con y sin copias de train; la marca `copia_en_train` va en cada fila) y escribe, por checkpoint, un JSONL en el MISMO formato que los demás brazos (`banco.corrida.exportar`):
     {"frag_id", "doc_id", "copia_en_train", "prediccion": {"es_obligacion", "subtipo_no_obligacion", "pares": [{"tipo", "destinatario": null}], "evidencia": ""}, "p_es", "p_tipo", "costo_usd": 0.0, "latencia_s", "modelo_exacto"}.
     Los codificadores no predicen destinatario (decisión aprobada: el destinatario lo dan los LLM), así que los pares llevan destinatario vacío. Un «sí» sin ningún tipo sobre el umbral queda con `pares` vacío.
  4. NO calcula métricas ni elige nada: eso lo hace la selección (`seleccion_validation`), con reglas registradas en el plan.
Solo lee validation (nunca test ni gold); no necesita `src.guard`. CPU; sin red.

Uso:  python -m src.evaluacion.inferir_encoders --modelos-dir D:/.../modelos --val data/vm/val.jsonl --corridas tesis/resultados/encoders_vm_corridas_v1.json --salida SALIDA
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

TIPOS = ("mandato", "prohibicion", "habilitacion")
MAX_LEN = 256
UMBRAL = 0.5
LOTE = 32
SEMILLAS = (42, 43, 44)
MODELOS = ("beto", "robertalex")


class IntegridadFallida(RuntimeError):
    pass


def sha256_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def verificar_checkpoint(carpeta: Path, sha_registrado: str | None) -> dict:
    """SHA-256 de cada archivo contra `SHA256SUMS.txt` y de `mejor.pt` contra la huella registrada en la corrida original. Devuelve {archivo: sha}. Lanza `IntegridadFallida` si algo no coincide."""
    carpeta = Path(carpeta)
    sumas = carpeta / "SHA256SUMS.txt"
    if not sumas.is_file():
        raise IntegridadFallida(f"{carpeta.name}: falta SHA256SUMS.txt")
    esperado = {}
    for l in sumas.read_text(encoding="utf-8").splitlines():
        if l.strip():
            h, nombre = l.split(None, 1)
            esperado[nombre.strip().lstrip("*")] = h
    if "mejor.pt" not in esperado:
        raise IntegridadFallida(f"{carpeta.name}: SHA256SUMS.txt no trae mejor.pt")
    real = {}
    for nombre, h in esperado.items():
        ruta = carpeta / nombre
        if not ruta.is_file():
            raise IntegridadFallida(f"{carpeta.name}: falta {nombre}")
        real[nombre] = sha256_archivo(ruta)
        if real[nombre] != h:
            raise IntegridadFallida(f"{carpeta.name}: {nombre} no coincide con SHA256SUMS.txt")
    if sha_registrado is not None and real["mejor.pt"] != sha_registrado:
        raise IntegridadFallida(f"{carpeta.name}: mejor.pt no coincide con el SHA-256 registrado en la corrida original")
    return real


def decision(p_es: float, p_tipo) -> dict:
    """Decisión en el esquema aprobado a partir de las probabilidades (umbral 0,5, como en el entrenamiento). Sin destinatario."""
    if p_es >= UMBRAL:
        return {"es_obligacion": "si", "subtipo_no_obligacion": None, "pares": [{"tipo": t, "destinatario": None} for t, p in zip(TIPOS, p_tipo) if p >= UMBRAL], "evidencia": ""}
    return {"es_obligacion": "no", "subtipo_no_obligacion": None, "pares": [], "evidencia": ""}


def _cargar_modelo(carpeta: Path):
    import torch
    from torch import nn
    from transformers import AutoConfig, AutoModel
    config = AutoConfig.from_pretrained(carpeta, local_files_only=True)
    encoder = AutoModel.from_config(config, add_pooling_layer=False)        # como en el entrenamiento: sin pooler

    class Clasificador(nn.Module):
        def __init__(self, enc, hidden, dropout=0.1):
            super().__init__()
            self.encoder, self.drop = enc, nn.Dropout(dropout)
            self.cabeza_es, self.cabeza_tipo = nn.Linear(hidden, 1), nn.Linear(hidden, len(TIPOS))

        def forward(self, input_ids, attention_mask):
            h = self.drop(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0])
            return self.cabeza_es(h).squeeze(-1), self.cabeza_tipo(h)

    m = Clasificador(encoder, config.hidden_size)
    ck = torch.load(carpeta / "mejor.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(ck["modelo"])
    m.eval()
    return m, int(ck.get("epoca", -1))


def predecir(carpeta: Path, textos: list[str]) -> tuple[np.ndarray, np.ndarray, float, int]:
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(carpeta, local_files_only=True)
    modelo, epoca = _cargar_modelo(carpeta)
    ids = tok(textos, truncation=True, max_length=MAX_LEN, add_special_tokens=True)["input_ids"]
    orden = np.argsort([len(x) for x in ids], kind="stable")
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    p_es, p_tipo = np.zeros(len(textos)), np.zeros((len(textos), len(TIPOS)))
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(orden), LOTE):
            idx = orden[i:i + LOTE]
            largo = max(len(ids[j]) for j in idx)
            x = torch.full((len(idx), largo), pad, dtype=torch.long)
            mask = torch.zeros((len(idx), largo), dtype=torch.long)
            for k, j in enumerate(idx):
                x[k, :len(ids[j])] = torch.tensor(ids[j])
                mask[k, :len(ids[j])] = 1
            le, lt = modelo(x, mask)
            p_es[idx] = torch.sigmoid(le.float()).numpy()
            p_tipo[idx] = torch.sigmoid(lt.float()).numpy()
    return p_es, p_tipo, time.time() - t0, epoca


def correr(modelos_dir: Path, val: Path, corridas: Path, salida: Path, modelos=MODELOS, semillas=SEMILLAS) -> dict:
    modelos_dir, salida = Path(modelos_dir), Path(salida)
    reg = json.loads(Path(corridas).read_text(encoding="utf-8"))
    sha_ck = {c["corrida"]: c["sha256_checkpoint_mejor_pt"] for c in reg["corridas"]}
    sha_val = reg["datos"]["val_sha256_16"]
    if sha256_archivo(Path(val)) != sha_val:
        raise IntegridadFallida("val.jsonl no coincide con la huella de validation registrada al entrenar")
    huellas = {}
    for m in modelos:                                            # TODA la verificación antes de predecir con nada
        for s in semillas:
            nombre = f"{m}_s{s}"
            huellas[nombre] = verificar_checkpoint(modelos_dir / nombre, sha_ck.get(nombre))
    filas = [json.loads(l) for l in Path(val).read_text(encoding="utf-8").splitlines() if l.strip()]
    textos = [r["texto"] for r in filas]
    salida.mkdir(parents=True, exist_ok=True)
    info = {"val_sha256": sha_val, "n_val": len(filas), "n_sin_copias": sum(1 for r in filas if not r.get("copia_en_train")), "checkpoints": {}}
    for nombre, hs in huellas.items():
        p_es, p_tipo, seg, epoca = predecir(modelos_dir / nombre, textos)
        ruta = salida / f"{nombre}.jsonl"
        with open(ruta, "w", encoding="utf-8") as f:
            for r, pe, pt in zip(filas, p_es, p_tipo):
                f.write(json.dumps({"frag_id": r["frag_id"], "doc_id": r["doc_id"], "copia_en_train": bool(r.get("copia_en_train")), "prediccion": decision(float(pe), pt),
                                    "p_es": round(float(pe), 6), "p_tipo": [round(float(x), 6) for x in pt], "costo_usd": 0.0, "latencia_s": round(seg / len(filas), 5), "modelo_exacto": nombre}, ensure_ascii=False) + "\n")
        info["checkpoints"][nombre] = {"sha256_mejor_pt": hs["mejor.pt"], "epoca_del_checkpoint": epoca, "segundos_inferencia": round(seg, 1), "segundos_por_fragmento": round(seg / len(filas), 4),
                                        "predicciones_sha256": sha256_archivo(ruta)}
    (salida / "INFERENCIA.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--modelos-dir", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--corridas", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        info = correr(a.modelos_dir, a.val, a.corridas, a.salida)
    except IntegridadFallida as e:
        print("INFERENCIA NO EJECUTADA (integridad):", e, file=sys.stderr)
        return 2
    print(json.dumps({"n_val": info["n_val"], "n_sin_copias": info["n_sin_copias"], "checkpoints": {k: v["segundos_por_fragmento"] for k, v in info["checkpoints"].items()}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
