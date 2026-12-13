import pandas as pd
import pytest

from src.lectura_segura import LecturaNoPermitida, leer_fragmentos


@pytest.fixture()
def parquet(tmp_path):
    splits = ["train", "val", "test", "gold_ood", "aux_train", "sin_fecha", "excluido"]
    df = pd.DataFrame({"frag_id": [f"f{i}" for i in range(14)], "split": splits * 2, "texto": ["x"] * 14, "doc_id": ["d"] * 14})
    ruta = tmp_path / "fragmentos.parquet"
    df.to_parquet(ruta, index=False)
    return ruta


def test_solo_devuelve_los_splits_pedidos(parquet):
    r = leer_fragmentos(parquet, ["val"], ["frag_id", "doc_id"])
    assert set(r.split) == {"val"} and len(r) == 2


def test_no_trae_test_ni_gold_aunque_se_pida_todo_el_desarrollo(parquet):
    r = leer_fragmentos(parquet, ["train", "val", "aux_train"], ["frag_id"])
    assert not set(r.split) & {"test", "gold_ood", "sin_fecha", "excluido"}


@pytest.mark.parametrize("split", ["test", "gold_ood", "sin_fecha", "excluido"])
def test_rechaza_splits_fuera_del_desarrollo(parquet, split):
    with pytest.raises(LecturaNoPermitida):
        leer_fragmentos(parquet, ["train", split], ["frag_id"])


@pytest.mark.parametrize("cols", [None, []])
def test_exige_columnas_explicitas(parquet, cols):
    with pytest.raises(LecturaNoPermitida):
        leer_fragmentos(parquet, ["train"], cols)


def test_exige_algun_split(parquet):
    with pytest.raises(LecturaNoPermitida):
        leer_fragmentos(parquet, [], ["frag_id"])


def test_acepta_un_split_como_cadena(parquet):
    assert set(leer_fragmentos(parquet, "train", ["frag_id"]).split) == {"train"}
