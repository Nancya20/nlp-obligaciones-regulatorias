"""Ejemplos del brazo F (few-shot): fijos, SOLO de train y documentados.

Salen de los ejemplos de la guía de anotación v2.1 (`docs/guia_anotacion_v2_1.md`, secciones 3 a 5), cuya lectura es la que fija la guía. Se dejan fuera los
que la guía muestra pero que no son de la parte dispositiva (considerandos) y los dos casos que reproducen la misma lectura que otro. Cada ejemplo se verifica
contra `data/interim_v2/fragmentos.parquet`: debe ser del split `train`, y la evidencia debe ser una frase literal del fragmento.

Uso:  python -m src.banco.ejemplos            # escribe configs/banco/<version>/ejemplos_fewshot.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ..lectura_segura import leer_fragmentos

RAIZ = Path(__file__).resolve().parents[2]

# (frag_id, decisión de la guía, evidencia literal, sección de la guía de donde sale)
EJEMPLOS = [
    ("tel-5c145ce86d:00221", {"es_obligacion": "si", "subtipo_no_obligacion": None, "pares": [{"tipo": "mandato", "destinatario": "operador"}]},
     "deberán mantener actualizadas las ofertas de compartición de infraestructura física y publicarlas en el sitio web del prestador", "guía §3.4"),
    ("tel-89932ff96d:00743", {"es_obligacion": "si", "subtipo_no_obligacion": None, "pares": [{"tipo": "prohibicion", "destinatario": None}]},
     "no podrá realizarse si los cesionarios o adquirentes se encontrasen incursos en cualquier supuesto de inhabilitación", "guía §3.4 (el sujeto es una cosa)"),
    ("tel-3cc434a209:00198", {"es_obligacion": "si", "subtipo_no_obligacion": None, "pares": [{"tipo": "habilitacion", "destinatario": "usuario_final"}]},
     "tendrán derecho", "guía §3.4 (encabezado de una lista)"),
    ("tel-89932ff96d:00133", {"es_obligacion": "si", "subtipo_no_obligacion": None, "pares": [{"tipo": "habilitacion", "destinatario": "regulador"}]},
     "podrá incluir en dicho anexo, condiciones específicas para el uso de una determinada banda de frecuencias", "guía §3.4"),
    ("tel-5c145ce86d:00120", {"es_obligacion": "si", "subtipo_no_obligacion": None, "pares": [{"tipo": "habilitacion", "destinatario": "regulador"}]},
     "podrá imponer obligaciones particulares a los prestadores declarados con poder de mercado o preponderantes", "guía §4.2 (potestad del regulador)"),
    ("tel-89932ff96d:00319", {"es_obligacion": "si", "subtipo_no_obligacion": None, "pares": [{"tipo": "mandato", "destinatario": None}]},
     "se sujetará a lo dispuesto en el Reglamento de derechos y tarifas por uso de frecuencias vigente", "guía §4 (remisión pura)"),
    ("tel-bdd2730080:07442", {"es_obligacion": "si", "subtipo_no_obligacion": None,
                              "pares": [{"tipo": "mandato", "destinatario": None}, {"tipo": "prohibicion", "destinatario": None}]},
     "no se deberá causar interferencia perjudicial a los servicios fijos", "guía §4 (dos conductas, dos pares)"),
    ("tel-c36920a923:00130", {"es_obligacion": "no", "subtipo_no_obligacion": "constitutiva", "pares": []},
     "Se define el término insumo e infraestructura en desuso", "guía §3.4 (definición)"),
    ("tel-01a0388ea9:00173", {"es_obligacion": "no", "subtipo_no_obligacion": "constitutiva", "pares": []},
     "Esta Norma Técnica aplica a todas las personas naturales y jurídicas", "guía §3.4 (ámbito)"),
    ("tel-89932ff96d:00160", {"es_obligacion": "no", "subtipo_no_obligacion": None, "pares": []},
     "", "guía §3.4 (encabezado)"),
]


def construir(fragmentos: Path | None = None) -> list[dict]:
    f = leer_fragmentos(fragmentos or RAIZ / "data" / "interim_v2" / "fragmentos.parquet", ["train", "val"], ["frag_id", "split", "texto", "doc_id"]).set_index("frag_id")      # val solo para detectar un ejemplo mal elegido; el test ni se carga
    salida = []
    for frag_id, decision, evidencia, fuente in EJEMPLOS:
        r = f.loc[frag_id]
        if r.split != "train":
            raise ValueError(f"{frag_id} no es de train ({r.split}): no puede ser un ejemplo")
        if evidencia and evidencia not in r.texto:
            raise ValueError(f"{frag_id}: la evidencia no es literal")
        salida.append({"frag_id": frag_id, "doc_id": r.doc_id, "split": r.split, "texto": r.texto, "fuente": fuente,
                       "respuesta": {**decision, "evidencia": evidencia}})
    return salida


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", default="v1")
    a = ap.parse_args(argv)
    destino = RAIZ / "configs" / "banco" / a.version / "ejemplos_fewshot.json"
    destino.write_text(json.dumps(construir(), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(EJEMPLOS)} ejemplos de train escritos en {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
