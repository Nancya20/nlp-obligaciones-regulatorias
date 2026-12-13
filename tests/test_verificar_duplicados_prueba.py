"""Fuga en la prueba por grupos de duplicados guardados: SINTÉTICO; solo identificadores, particiones y grupos; sin texto."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("verificar_duplicados_prueba", Path(__file__).resolve().parents[1] / "tools" / "verificar_duplicados_prueba.py")
vd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vd)


def _tabla():
    filas = [("g1", "test", 7), ("g2", "test", 7), ("g3", "test", 8), ("g4", "test", -1), ("g5", "test", 9),          # lista: g1 y g2 comparten grupo entre sí; g3 con train; g5 con test; g4 sin grupo
             ("t1", "train", 8), ("t2", "val", 5), ("a1", "aux_train", 6), ("x1", "excluido", 9), ("o1", "test", 10), ("o2", "test", 10)]
    return pd.DataFrame(filas, columns=["frag_id", "split", "grupo"])


def test_cuenta_los_grupos_compartidos_con_cada_particion_sin_texto():
    r = vd.contar(_tabla(), {"g1", "g2", "g3", "g4", "g5"})
    assert r["fragmentos"] == 5 and r["con_grupo_de_duplicados"] == 4
    assert r["en_grupo_con_entrenamiento_validacion_o_auxiliar"] == 1          # g3 con un fragmento de train
    assert r["en_grupo_con_fragmentos_excluidos"] == 1                         # g5 con un excluido
    assert r["en_grupo_con_otro_fragmento_de_la_propia_lista"] == 2            # g1 y g2
    assert r["splits_de_la_lista"] == {"test": 5}


def test_los_grupos_con_otros_fragmentos_de_prueba_no_cuentan_a_los_de_la_propia_lista():
    t = pd.concat([_tabla(), pd.DataFrame([("g6", "test", 10)], columns=["frag_id", "split", "grupo"])])
    r = vd.contar(t, {"g6", "g4"})
    assert r["en_grupo_con_otros_fragmentos_de_la_particion_de_prueba"] == 1 and r["en_grupo_con_otro_fragmento_de_la_propia_lista"] == 0


def test_un_identificador_ausente_se_rechaza():
    with pytest.raises(ValueError):
        vd.contar(_tabla(), {"g1", "no_existe"})
