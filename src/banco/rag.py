"""Recuperación del brazo R: TF-IDF (scikit-learn, coseno) sobre el corpus público, EXCLUYENDO el propio documento del fragmento consultado.

Índice (`configs/banco/<v>/rag.yaml`): fragmentos candidatos de los splits `train` y `aux_train` de `data/interim_v2/fragmentos.parquet`, en parte dispositiva o anexo,
sin normas internas. Nunca entran validation, test ni gold. Para cada consulta se excluyen: los fragmentos del mismo `doc_id`, los del mismo grupo de casi-duplicados
(Jaccard de shingles >= 0,85) y los de igual texto normalizado. Cada predicción guarda lo recuperado (frag_id, similitud, SHA-256 del texto).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..lectura_segura import leer_fragmentos
from sklearn.feature_extraction.text import TfidfVectorizer

RAIZ = Path(__file__).resolve().parents[2]


def _hash_norm(t: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", t).strip().lower().encode("utf-8")).hexdigest()


def cargar_corpus(rag: dict, fragmentos: Path | None = None) -> pd.DataFrame:
    """Corpus de recuperación según `rag['indice']`; ningún fragmento de validation, test ni gold."""
    ind = rag["indice"]
    f = leer_fragmentos(fragmentos or RAIZ / "data" / "interim_v2" / "fragmentos.parquet", list(ind["corpus_splits"]),
                        ["frag_id", "doc_id", "split", "candidato", "seccion", "texto", "grupo", "excluir_aux_train"])      # los demás conjuntos (incluido el test) ni se cargan en memoria
    f = f[f.split.isin(ind["corpus_splits"])]
    assert not f.split.isin(["val", "validation", "test", "gold_ood"]).any()
    if ind.get("solo_candidatos"):
        f = f[f.candidato.astype(bool)]
    f = f[f.seccion.isin(ind["seccion"])]
    if ind.get("excluir_normas_internas"):
        f = f[~f.excluir_aux_train.fillna(False).astype(bool)]
    return f[["frag_id", "doc_id", "texto", "grupo"]].reset_index(drop=True)


class Indice:
    def __init__(self, corpus: pd.DataFrame, rag: dict):
        self.rag = rag
        self.corpus = corpus.reset_index(drop=True)
        v = dict(rag["indice"]["vectorizador"])
        v["ngram_range"] = tuple(v["ngram_range"])
        self.vec = TfidfVectorizer(**v)
        self.matriz = self.vec.fit_transform(self.corpus.texto.astype(str))
        self.hashes = self.corpus.texto.astype(str).map(_hash_norm).to_numpy()
        self.sha = self.corpus.texto.astype(str).map(lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()).to_numpy()
        self.grupos = self.corpus["grupo"].fillna(-1).to_numpy()
        self.docs = self.corpus.doc_id.to_numpy()

    def recuperar(self, texto: str, doc_id: str, grupo: int | None = None) -> list[dict]:
        """Hasta `k` fragmentos más similares; nunca del mismo documento, del mismo grupo de casi-duplicados ni con el mismo texto."""
        k, minimo = int(self.rag["k"]), float(self.rag["umbral_similitud_minimo"])
        q = self.vec.transform([texto])
        sim = (self.matriz @ q.T).toarray().ravel()
        excluir = self.docs == doc_id
        excluir |= self.hashes == _hash_norm(texto)
        if grupo is not None and grupo != -1:
            excluir |= self.grupos == grupo
        sim = np.where(excluir, -1.0, sim)
        orden = np.argsort(-sim, kind="stable")[: k * 3]
        salida = []
        for i in orden:
            if sim[i] < minimo or len(salida) >= k:
                break
            salida.append({"frag_id": str(self.corpus.frag_id.iloc[i]), "similitud": round(float(sim[i]), 4), "sha256": str(self.sha[i]), "texto": str(self.corpus.texto.iloc[i])})
        return salida
