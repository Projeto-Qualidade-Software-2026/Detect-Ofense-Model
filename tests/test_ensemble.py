import numpy as np
import pytest

from detect_ofense.models.ensemble import EnsembleModel


class Fake:
    def __init__(self, p, cats, pc):
        self.label_names = ["NAO_OFENSIVO", "OFENSIVO", "DISCURSO_ODIO", "SENSIVEL"]
        self.category_names, self._p, self._pc = cats, np.array(p, np.float32), np.array(pc, np.float32)

    def predict_proba(self, texts):
        n = len(texts)
        return np.tile(self._p, (n, 1)), np.tile(self._pc, (n, 1))


def test_media_das_probabilidades_e_categorias_por_nome():
    a = Fake([0.8, 0.1, 0.05, 0.05], ["insulto", "racismo"], [0.2, 0.4])
    b = Fake([0.4, 0.4, 0.1, 0.1], ["racismo", "obsceno"], [0.8, 0.6])
    e = EnsembleModel([a, b], [])
    p, c = e.predict_proba(["x", "y"])
    assert p.shape == (2, 4) and np.allclose(p.sum(1), 1) and np.allclose(p[0], [0.6, 0.25, 0.075, 0.075])
    cats = dict(zip(e.category_names, c[0]))
    assert cats["racismo"] == pytest.approx(0.6)       # média dos dois que têm
    assert cats["insulto"] == pytest.approx(0.2)       # só um modelo tem: não é diluído por zero
    assert cats["obsceno"] == pytest.approx(0.6)


def test_rotulos_diferentes_dao_erro():
    a = Fake([1, 0, 0, 0], [], np.zeros((0,)))
    b = Fake([1, 0, 0, 0], [], np.zeros((0,)))
    b.label_names = ["A", "B", "C", "D"]
    with pytest.raises(ValueError):
        EnsembleModel([a, b], [])
