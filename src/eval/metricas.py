"""Métricas de evaluación con intervalos de confianza por bootstrap, POR CLASE (no solo el F1 global).

Decisión de la autora (2026-09-21): el reporte de evaluación trae, para cada clase, precisión, recall y F1 con su intervalo de confianza; el F1 global (macro y
micro) también lleva IC, pero nunca es lo único que se reporta.

Diseño:
  - Todo se reduce a conteos [TP, FP, FN] por fragmento y por clase; sirve igual para la Tarea A (clase del fragmento) y la Tarea B (spans por tipo).
  - El remuestreo por defecto es POR DOCUMENTO (bootstrap de conglomerados): los fragmentos de un mismo documento no son independientes (misma redacción, mismo
    emisor, mismas plantillas), y remuestrear fragmentos sueltos da intervalos demasiado estrechos. Con pocos documentos el IC por documento es inestable: el
    reporte lo dice (`n_documentos`) y marca `ic_poco_fiable`; se puede pedir también el remuestreo simple para comparar (`metodo="simple"`).
  - Intervalo percentil. Una métrica no definida en una réplica (p. ej. recall de una clase que no salió en el remuestreo) se excluye de esa réplica; si
    queda definida en menos de la mitad de las réplicas, el IC se reporta como indefinido.
  - F1 = 2·TP / (2·TP + FP + FN): vale 0 si hay errores y ningún acierto, y es indefinido solo si la clase no aparece ni en el gold ni en las predicciones.
    macro-F1 = promedio del F1 de las clases con soporte > 0 en el gold (de la réplica).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

TP, FP, FN = 0, 1, 2


# ------------------------------------------------------------------ conteos por fragmento
def conteos_tarea_a(y_true: Sequence[str], y_pred: Sequence[str], clases: Sequence[str]) -> np.ndarray:
    """(n_fragmentos, n_clases, 3) con [TP, FP, FN] de una clasificación de una sola clase por fragmento."""
    yt, yp = np.asarray(list(y_true), dtype=object), np.asarray(list(y_pred), dtype=object)
    if len(yt) != len(yp):
        raise ValueError("y_true y y_pred deben tener el mismo largo")
    if len(set(clases)) != len(clases) or set(yt) - set(clases) or set(yp) - set(clases):
        raise ValueError("catálogo duplicado o etiquetas fuera del catálogo de evaluación")
    c = np.zeros((len(yt), len(clases), 3), dtype=np.int64)
    for j, k in enumerate(clases):
        c[:, j, TP] = (yt == k) & (yp == k)
        c[:, j, FP] = (yt != k) & (yp == k)
        c[:, j, FN] = (yt == k) & (yp != k)
    return c


# ------------------------------------------------------------------ matriz de confusión NxN (Tarea A)
def matriz_confusion(y_true: Sequence[str], y_pred: Sequence[str], clases: Sequence[str]) -> pd.DataFrame:
    """Matriz de confusión NxN de la Tarea A (clasificación de una sola etiqueta por fragmento): fila = clase
    real, columna = clase predicha, celda [i, j] = cuántos fragmentos con clase real `clases[i]` se predijeron
    `clases[j]` (la diagonal son los aciertos). No es aplicable a la Tarea B (spans): ahí un fragmento puede
    tener varios elementos de distinto tipo a la vez, no una sola etiqueta que confundir con otra."""
    yt, yp = list(y_true), list(y_pred)
    if len(yt) != len(yp):
        raise ValueError("y_true y y_pred deben tener el mismo largo")
    idx = {c: i for i, c in enumerate(clases)}
    faltantes = {v for v in (*yt, *yp) if v not in idx}
    if faltantes:
        raise ValueError(f"clase(s) fuera del catálogo `clases`: {sorted(faltantes)}")
    m = np.zeros((len(clases), len(clases)), dtype=np.int64)
    for a, b in zip(yt, yp):
        m[idx[a], idx[b]] += 1
    return pd.DataFrame(m, index=pd.Index(list(clases), name="real"), columns=pd.Index(list(clases), name="predicha"))


def matriz_confusion_normalizada(matriz: pd.DataFrame) -> pd.DataFrame:
    """`matriz_confusion` normalizada por fila: cada celda es la fracción de los fragmentos de esa clase REAL
    que se predijeron como cada clase (la fila suma 1). Fila NaN si la clase no tiene ningún caso en el gold
    (soporte 0) — no se reporta como 0 para no confundir "sin error" con "sin datos"."""
    sumas = matriz.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return matriz.astype(float).div(sumas.replace(0, np.nan), axis=0)


def exportar_matriz_confusion(matriz: pd.DataFrame, matriz_normalizada: pd.DataFrame, destino: Path, nombre: str) -> dict[str, Path]:
    """Escribe `<nombre>_conteos.csv`, `<nombre>_normalizada.csv` y `<nombre>.png` (heatmap: color = fracción
    por fila, número anotado = conteo real) en `destino`. Devuelve las rutas escritas."""
    import matplotlib
    matplotlib.use("Agg")          # sin backend interactivo: debe poder correr en un script/CI sin pantalla
    import matplotlib.pyplot as plt

    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    ruta_conteos = destino / f"{nombre}_conteos.csv"
    ruta_normalizada = destino / f"{nombre}_normalizada.csv"
    ruta_figura = destino / f"{nombre}.png"
    matriz.to_csv(ruta_conteos, encoding="utf-8-sig")
    matriz_normalizada.to_csv(ruta_normalizada, encoding="utf-8-sig")

    n = len(matriz)
    fig, ax = plt.subplots(figsize=(max(4, n * 1.1), max(3.5, n * 1.0)))
    im = ax.imshow(matriz_normalizada.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(matriz.columns, rotation=45, ha="right")
    ax.set_yticks(range(n)); ax.set_yticklabels(matriz.index)
    ax.set_xlabel("Predicha"); ax.set_ylabel("Real")
    ax.set_title(nombre)
    for i in range(n):
        for j in range(n):
            frac = matriz_normalizada.iat[i, j]
            color = "white" if (not np.isnan(frac) and frac > 0.5) else "black"
            ax.text(j, i, str(matriz.iat[i, j]), ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(im, ax=ax, label="fracción por fila")
    fig.tight_layout()
    fig.savefig(ruta_figura, dpi=150)
    plt.close(fig)
    return {"conteos": ruta_conteos, "normalizada": ruta_normalizada, "figura": ruta_figura}


def _iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def conteos_tarea_b(gold: Sequence[Sequence[tuple[str, int, int]]], pred: Sequence[Sequence[tuple[str, int, int]]], tipos: Sequence[str],
                    criterio: str = "exacto", iou_min: float = 0.5) -> np.ndarray:
    """(n_fragmentos, n_tipos, 3) para la Tarea B. Cada fragmento trae una lista de spans (tipo, inicio, fin) con offsets de carácter.
    criterio = 'exacto' (mismos límites) o 'solapamiento' (IoU ≥ iou_min). Emparejamiento uno a uno, voraz por mayor IoU."""
    if len(gold) != len(pred):
        raise ValueError("gold y pred deben tener el mismo número de fragmentos")
    if criterio not in {"exacto", "solapamiento"} or not 0 < iou_min <= 1:
        raise ValueError("criterio inválido o iou_min fuera de (0, 1]")
    if len(set(tipos)) != len(tipos):
        raise ValueError("tipos duplicados")
    for spans in [*gold, *pred]:
        for t, a, b in spans:
            if t not in tipos or type(a) is not int or type(b) is not int or not 0 <= a < b:
                raise ValueError("span inválido o tipo fuera del catálogo")
    c = np.zeros((len(gold), len(tipos), 3), dtype=np.int64)
    pos = {t: j for j, t in enumerate(tipos)}
    for i, (g, p) in enumerate(zip(gold, pred)):
        for t in tipos:
            gs = [(a, b) for (tt, a, b) in g if tt == t]
            ps = [(a, b) for (tt, a, b) in p if tt == t]
            pares = sorted(((_iou(x, y), gi, pi) for gi, x in enumerate(gs) for pi, y in enumerate(ps)), reverse=True)
            usados_g: set[int] = set()
            usados_p: set[int] = set()
            aciertos = 0
            for iou, gi, pi in pares:
                ok = (gs[gi] == ps[pi]) if criterio == "exacto" else (iou >= iou_min)
                if ok and gi not in usados_g and pi not in usados_p:
                    usados_g.add(gi)
                    usados_p.add(pi)
                    aciertos += 1
            j = pos[t]
            c[i, j, TP], c[i, j, FP], c[i, j, FN] = aciertos, len(ps) - aciertos, len(gs) - aciertos
    return c


# ------------------------------------------------------------------ métricas a partir de conteos
def _prf(suma: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """P, R, F1 por clase (NaN donde no están definidos) desde sumas (n_clases, 3)."""
    tp, fp, fn = suma[..., TP].astype(float), suma[..., FP].astype(float), suma[..., FN].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        r = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        f = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
    return p, r, f


def _globales(suma: np.ndarray) -> tuple[float, float]:
    """(macro-F1 sobre las clases con soporte > 0, micro-F1)."""
    _, _, f = _prf(suma)
    con_soporte = (suma[..., TP] + suma[..., FN]) > 0
    macro = float(np.nanmean(f[con_soporte])) if con_soporte.any() else np.nan
    tp, fp, fn = suma[..., TP].sum(), suma[..., FP].sum(), suma[..., FN].sum()
    micro = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else np.nan
    return macro, micro


def _globales_pr(suma: np.ndarray) -> tuple[float, float, float, float]:
    """Macro sobre clases con soporte; valores indefinidos no se imputan. Micro desde conteos."""
    p, r, _ = _prf(suma)
    soporte = suma[..., TP] + suma[..., FN] > 0
    def media(v):
        valores = v[soporte & ~np.isnan(v)]
        return float(valores.mean()) if len(valores) else np.nan
    pm, rm, _ = _prf(suma.sum(axis=0))
    return media(p), media(r), float(pm), float(rm)


def _por_grupo(conteos: np.ndarray, grupos: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Suma los conteos por grupo (documento). Devuelve (sumas por grupo, etiquetas de grupo)."""
    g = np.asarray(list(grupos), dtype=object)
    etiquetas = np.array(sorted(set(g.tolist())), dtype=object)
    sumas = np.stack([conteos[g == e].sum(axis=0) for e in etiquetas])
    return sumas, etiquetas


def _replicas(conteos: np.ndarray, grupos: Sequence | None, metodo: str, n_boot: int, semilla: int) -> tuple[np.ndarray, np.ndarray]:
    """(sumas por réplica (n_boot, n_clases, 3), índices remuestreados no se devuelven). metodo: 'por_documento' | 'simple'."""
    rng = np.random.default_rng(semilla)
    if metodo == "por_documento":
        if grupos is None:
            raise ValueError("el bootstrap por documento necesita `grupos` (doc_id de cada fragmento)")
        base, _ = _por_grupo(conteos, grupos)
    elif metodo == "simple":
        base = conteos
    else:
        raise ValueError("metodo debe ser 'por_documento' o 'simple'")
    n = len(base)
    idx = rng.integers(0, n, size=(n_boot, n))
    sumas = np.empty((n_boot, base.shape[1], 3), dtype=np.int64)
    for a in range(0, n_boot, 250):                  # por lotes: con remuestreo simple y miles de fragmentos, base[idx] entero no cabe en memoria
        sumas[a:a + 250] = base[idx[a:a + 250]].sum(axis=1)
    return sumas, idx


def _ic(x: np.ndarray, nivel: float) -> tuple[float, float, int]:
    v = x[~np.isnan(x)]
    if len(v) < len(x) / 2 or len(v) == 0:
        return np.nan, np.nan, int(len(v))
    a = (1 - nivel) / 2
    return float(np.quantile(v, a)), float(np.quantile(v, 1 - a)), int(len(v))


def evaluar_con_ic(conteos: np.ndarray, clases: Sequence[str], grupos: Sequence | None = None, metodo: str = "por_documento", n_boot: int = 2000,
                   nivel: float = 0.95, semilla: int = 42, min_documentos: int = 10, min_soporte: int = 20) -> pd.DataFrame:
    """Tabla por clase (y macro/micro) con estimación puntual e IC bootstrap de precisión, recall y F1.

    Columnas: clase, soporte, [precision|recall|f1] y sus _lo/_hi, n_replicas_validas_f1, n_documentos, metodo, ic_poco_fiable (menos de `min_documentos` documentos),
    solo_descriptiva (clase con menos de `min_soporte` casos en el gold: sin IC, se declara)."""
    if conteos.ndim != 3 or conteos.shape[1:] != (len(clases), 3) or len(set(clases)) != len(clases):
        raise ValueError("forma de conteos o catálogo inválidos")
    if (conteos < 0).any() or not np.isfinite(conteos).all():
        raise ValueError("conteos deben ser finitos y no negativos")
    if n_boot < 1 or not 0 < nivel < 1:
        raise ValueError("n_boot y nivel inválidos")
    if grupos is not None and len(grupos) != len(conteos):
        raise ValueError("grupos debe tener un doc_id por fragmento")
    total = conteos.sum(axis=0)
    p0, r0, f0 = _prf(total)
    if metodo not in {"por_documento", "simple"} or (metodo == "por_documento" and grupos is None):
        raise ValueError("método inválido o faltan grupos por documento")
    rep = _replicas(conteos, grupos, metodo, n_boot, semilla)[0] if len(conteos) else np.zeros((n_boot, len(clases), 3))
    p_b, r_b, f_b = _prf(rep)
    macro_b, micro_b = zip(*[_globales(s) for s in rep])
    macro0, micro0 = _globales(total)
    pr0 = _globales_pr(total)
    pr_b = np.asarray([_globales_pr(s) for s in rep])
    n_docs = len(set(grupos)) if grupos is not None else None
    filas = []
    for j, clase in enumerate(clases):
        pl, ph, _ = _ic(p_b[:, j], nivel)
        rl, rh, _ = _ic(r_b[:, j], nivel)
        fl, fh, nv = _ic(f_b[:, j], nivel)
        sop = int(total[j, TP] + total[j, FN])
        if sop < min_soporte:          # regla de la autora (2026-09-22): con menos de 20 casos en el gold, la clase se reporta SOLO de forma descriptiva, sin intervalos de confianza
            pl = ph = rl = rh = fl = fh = np.nan
        filas.append({"clase": clase, "soporte": sop, "precision": p0[j], "precision_lo": pl, "precision_hi": ph, "recall": r0[j], "recall_lo": rl, "recall_hi": rh,
                      "f1": f0[j], "f1_lo": fl, "f1_hi": fh, "n_replicas_validas_f1": nv, "solo_descriptiva": sop < min_soporte,
                      "tp": int(total[j, TP]), "fp": int(total[j, FP]), "fn": int(total[j, FN])})
    for pos, (nombre, punto, serie) in enumerate((("macro", macro0, macro_b), ("micro", micro0, micro_b))):
        lo, hi, nv = _ic(np.asarray(serie, dtype=float), nivel)
        pl, ph, _ = _ic(pr_b[:, pos * 2], nivel)
        rl, rh, _ = _ic(pr_b[:, pos * 2 + 1], nivel)
        filas.append({"clase": f"{nombre}-F1", "soporte": int(total[..., TP].sum() + total[..., FN].sum()), "precision": pr0[pos * 2], "precision_lo": pl, "precision_hi": ph,
                      "recall": pr0[pos * 2 + 1], "recall_lo": rl, "recall_hi": rh, "f1": punto, "f1_lo": lo, "f1_hi": hi, "n_replicas_validas_f1": nv, "solo_descriptiva": False,
                      "tp": int(total[..., TP].sum()), "fp": int(total[..., FP].sum()), "fn": int(total[..., FN].sum())})
    out = pd.DataFrame(filas)
    out["n_documentos"] = n_docs
    out["metodo"] = metodo
    out["nivel"] = nivel
    pocos_docs = metodo == "por_documento" and n_docs is not None and n_docs < min_documentos
    out["ic_poco_fiable"] = bool(pocos_docs)
    return out


def bootstrap_diferencia(conteos_a: np.ndarray, conteos_b: np.ndarray, clases: Sequence[str], grupos: Sequence | None = None, metodo: str = "por_documento",
                         n_boot: int = 2000, nivel: float = 0.95, semilla: int = 42) -> pd.DataFrame:
    """IC de la diferencia de F1 (A − B) por clase y macro entre dos sistemas evaluados sobre los MISMOS fragmentos: el remuestreo es pareado (mismos documentos
    en A y B). Un IC que no contiene 0 es evidencia de diferencia; con pocos documentos casi nunca lo será."""
    if conteos_a.shape != conteos_b.shape:
        raise ValueError("los conteos de A y B deben tener la misma forma (mismos fragmentos y clases)")
    rep_a, idx = _replicas(conteos_a, grupos, metodo, n_boot, semilla)
    base_b = _por_grupo(conteos_b, grupos)[0] if metodo == "por_documento" else conteos_b
    rep_b = np.empty_like(rep_a)
    for a in range(0, n_boot, 250):
        rep_b[a:a + 250] = base_b[idx[a:a + 250]].sum(axis=1)
    fa, fb = _prf(rep_a)[2], _prf(rep_b)[2]
    a0, b0 = conteos_a.sum(axis=0), conteos_b.sum(axis=0)
    fa0, fb0 = _prf(a0)[2], _prf(b0)[2]
    filas = []
    for j, clase in enumerate(clases):
        lo, hi, nv = _ic(fa[:, j] - fb[:, j], nivel)
        filas.append({"clase": clase, "f1_A": fa0[j], "f1_B": fb0[j], "diferencia": fa0[j] - fb0[j], "ic_lo": lo, "ic_hi": hi, "contiene_cero": bool(lo <= 0 <= hi) if not np.isnan(lo) else None})
    ma_b = np.asarray([_globales(s)[0] for s in rep_a]) - np.asarray([_globales(s)[0] for s in rep_b])
    lo, hi, _ = _ic(ma_b, nivel)
    d0 = _globales(a0)[0] - _globales(b0)[0]
    filas.append({"clase": "macro-F1", "f1_A": _globales(a0)[0], "f1_B": _globales(b0)[0], "diferencia": d0, "ic_lo": lo, "ic_hi": hi,
                  "contiene_cero": bool(lo <= 0 <= hi) if not np.isnan(lo) else None})
    return pd.DataFrame(filas)


def formatear(tabla: pd.DataFrame, decimales: int = 2) -> pd.DataFrame:
    """Versión para el informe: «0.62 [0.41, 0.80]» por métrica; «n/d» cuando no está definida; ⚠ si el IC es poco fiable (pocos documentos); † si la clase tiene menos de 20
    casos en el gold: solo se muestra la estimación puntual («descriptivo») y debe declararse en el informe."""
    def celda(v, lo, hi, desc):
        if pd.isna(v):
            return "n/d"
        if desc:
            return f"{v:.{decimales}f} (descriptivo)"
        if pd.isna(lo):
            return f"{v:.{decimales}f} [indef.]"
        return f"{v:.{decimales}f} [{lo:.{decimales}f}, {hi:.{decimales}f}]"
    desc = tabla.solo_descriptiva if "solo_descriptiva" in tabla else pd.Series(False, index=tabla.index)
    etiqueta = tabla.clase + tabla.ic_poco_fiable.map({True: " ⚠", False: ""}) + desc.map({True: " †", False: ""})
    return pd.DataFrame({"clase": etiqueta, "soporte": tabla.soporte,
                         "precisión": [celda(*t) for t in zip(tabla.precision, tabla.precision_lo, tabla.precision_hi, desc)],
                         "recall": [celda(*t) for t in zip(tabla.recall, tabla.recall_lo, tabla.recall_hi, desc)],
                         "F1": [celda(*t) for t in zip(tabla.f1, tabla.f1_lo, tabla.f1_hi, desc)]})
