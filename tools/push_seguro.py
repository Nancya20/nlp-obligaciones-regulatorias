#!/usr/bin/env python3
"""Push de ramas propias con TODAS las comprobaciones antes de empujar nada (regla de la investigadora, 2026-11-21: ningún push si alguna comprobación falla).

Comprobaciones por rama (se evalúan todas las ramas antes de cualquier push; si UNA falla en CUALQUIERA, no se empuja ninguna):
  1. no es `master`/`main`;  2. existe;  3. contiene `origin/master` (sin esto, el push se niega);  4. el escáner de secretos (ver `--escaner`) no reporta hallazgos.
Nunca usa force. Con `--simular` solo imprime el resultado de las comprobaciones.

Uso:  python tools/push_seguro.py [--repo RUTA] [--escaner RUTA.py] [--simular] RAMA [RAMA ...]
Salida: 0 todo empujado (o simulación sin fallos); 1 alguna comprobación falló (nada empujado); 2 error de uso o de git.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROHIBIDAS = {"master", "main"}


def _git(repo: Path, *a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, encoding="utf-8", errors="replace")


def comprobar(repo: Path, rama: str, base: str = "origin/master", escaner: Path | None = None) -> list[str]:
    """Lista de problemas de la rama (vacía = puede empujarse)."""
    if rama in PROHIBIDAS:
        return [f"{rama}: no se empuja nunca"]
    if _git(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{rama}").returncode != 0:
        return [f"{rama}: no existe"]
    problemas = []
    if _git(repo, "merge-base", "--is-ancestor", base, rama).returncode != 0:
        problemas.append(f"{rama}: no contiene {base}")
    if escaner is not None:
        r = subprocess.run([sys.executable, "-X", "utf8", str(escaner), rama], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            problemas.append(f"{rama}: el escáner de secretos reportó hallazgos o falló")
    return problemas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ramas", nargs="+")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--base", default="origin/master")
    ap.add_argument("--escaner", type=Path, default=None, help="script que recibe la rama y sale con 0 si no hay hallazgos")
    ap.add_argument("--remoto", default="origin")
    ap.add_argument("--simular", action="store_true")
    a = ap.parse_args(argv)
    problemas = [p for r in a.ramas for p in comprobar(a.repo, r, a.base, a.escaner)]
    for p in problemas:
        print("FALLA:", p)
    if problemas:
        print("NO SE EMPUJA NINGUNA RAMA.")
        return 1
    if a.simular:
        print("comprobaciones ok (simulación; nada empujado)")
        return 0
    for r in a.ramas:
        p = _git(a.repo, "push", "-u", a.remoto, r)
        print(f"push {r}: {'ok' if p.returncode == 0 else 'ERROR ' + p.stderr.strip().splitlines()[-1] if p.stderr.strip() else 'ERROR'}")
        if p.returncode != 0:
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
