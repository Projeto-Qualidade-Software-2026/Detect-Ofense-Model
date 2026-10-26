from fastapi.testclient import TestClient

from detect_ofense.api.app import create_app
from detect_ofense.inference.policy import DecisionPolicy


class FakePredictor:
    """Simula o modelo: 'idiota' é ofensivo. Testa a API sem precisar de modelo treinado."""

    policy = DecisionPolicy.from_dict({"offensive": {"review_at": 0.45, "block_at": 0.8}})
    info = {"name": "fake", "version": "test", "labels": ["NAO_OFENSIVO", "OFENSIVO"], "categories": ["insulto"]}

    def analyze(self, texts):
        out = []
        for t in texts:
            score = 0.95 if "idiota" in t.lower() else 0.05
            status, reasons = self.policy.decide(score, {})
            label = "OFENSIVO" if score > 0.5 else "NAO_OFENSIVO"
            out.append({
                "status": status, "label": label, "label_scores": {"NAO_OFENSIVO": 1 - score, "OFENSIVO": score},
                "offensive_score": score, "categories": {"insulto": score}, "reasons": reasons,
            })
        return out

    def reload_policy(self):
        pass


SETTINGS = {"api_key": "segredo", "model": "fake", "version": "test", "policy": "", "max_chars": 50, "device": "cpu"}


def client():
    return TestClient(create_app(predictor=FakePredictor(), settings=SETTINGS))


def test_requires_key():
    with client() as c:
        assert c.post("/v1/analyze", json={"text": "oi"}).status_code == 401


def test_analyze_ok():
    with client() as c:
        r = c.post("/v1/analyze", json={"text": "seu idiota", "id": "c1"}, headers={"X-API-Key": "segredo"})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "blocked" and body["id"] == "c1" and body["model"]["name"] == "fake"
        assert body["label"] == "OFENSIVO" and abs(sum(body["label_scores"].values()) - 1) < 1e-6


def test_batch():
    with client() as c:
        r = c.post(
            "/v1/analyze/batch",
            json={"items": [{"text": "bom dia", "id": "a"}, {"text": "idiota", "id": "b"}]},
            headers={"X-API-Key": "segredo"},
        )
        assert [x["status"] for x in r.json()["results"]] == ["approved", "blocked"]


def test_text_too_long():
    with client() as c:
        r = c.post("/v1/analyze", json={"text": "a" * 51}, headers={"X-API-Key": "segredo"})
        assert r.status_code == 413


def test_health():
    with client() as c:
        assert c.get("/health").json()["status"] == "ok"
