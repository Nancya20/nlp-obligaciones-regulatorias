"""push_seguro: ninguna rama se empuja si CUALQUIER comprobación de CUALQUIER rama falla (2026-11-21). Repositorios sintéticos en tmp_path; no toca el remoto real."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import push_seguro as ps  # noqa: E402


def g(repo, *a):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    remoto = tmp_path / "remoto.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remoto)], check=True)
    r = tmp_path / "r"
    subprocess.run(["git", "init", "-q", "-b", "master", str(r)], check=True)
    (r / "a.txt").write_text("1")
    g(r, "add", "."); g(r, "commit", "-qm", "base")
    g(r, "remote", "add", "origin", str(remoto)); g(r, "push", "-q", "origin", "master")
    g(r, "fetch", "-q", "origin")
    for nombre in ("buena", "vieja"):
        g(r, "checkout", "-q", "-b", nombre, "master")
        (r / f"{nombre}.txt").write_text(nombre)
        g(r, "add", "."); g(r, "commit", "-qm", nombre)
    g(r, "checkout", "-q", "master")
    (r / "b.txt").write_text("2")                                                    # master avanza: «vieja» y «buena» quedan detrás de origin/master
    g(r, "add", "."); g(r, "commit", "-qm", "avance"); g(r, "push", "-q", "origin", "master")
    g(r, "checkout", "-q", "-b", "al_dia", "master")
    (r / "c.txt").write_text("3")
    g(r, "add", "."); g(r, "commit", "-qm", "al dia")
    g(r, "checkout", "-q", "master"); g(r, "fetch", "-q", "origin")
    return r


def remotas(repo):
    return subprocess.run(["git", "-C", str(repo), "ls-remote", "--heads", "origin"], capture_output=True, text=True).stdout


def test_una_rama_que_no_contiene_origin_master_no_se_empuja(repo):
    assert ps.comprobar(repo, "al_dia") == []
    assert ps.comprobar(repo, "vieja") == ["vieja: no contiene origin/master"]


def test_si_una_sola_rama_falla_no_se_empuja_ninguna(repo, capsys):
    assert ps.main(["--repo", str(repo), "al_dia", "vieja"]) == 1
    assert "refs/heads/al_dia" not in remotas(repo) and "refs/heads/vieja" not in remotas(repo)
    assert "NO SE EMPUJA NINGUNA RAMA" in capsys.readouterr().out


def test_si_todas_pasan_se_empuja_y_master_nunca(repo):
    assert ps.main(["--repo", str(repo), "al_dia"]) == 0 and "refs/heads/al_dia" in remotas(repo)
    assert ps.main(["--repo", str(repo), "master"]) == 1
    assert ps.comprobar(repo, "no_existe") == ["no_existe: no existe"]


def test_simular_no_empuja(repo):
    assert ps.main(["--repo", str(repo), "--simular", "al_dia"]) == 0 and "al_dia" not in remotas(repo)


def test_un_escaner_con_hallazgos_detiene_el_push(repo, tmp_path):
    malo = tmp_path / "escaner_malo.py"
    malo.write_text("import sys\nprint('hallazgo')\nsys.exit(1)\n")
    bueno = tmp_path / "escaner_bueno.py"
    bueno.write_text("import sys\nsys.exit(0)\n")
    assert ps.main(["--repo", str(repo), "--escaner", str(malo), "al_dia"]) == 1 and "al_dia" not in remotas(repo)
    assert ps.main(["--repo", str(repo), "--escaner", str(bueno), "al_dia"]) == 0
