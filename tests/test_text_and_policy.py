from detect_ofense.inference.policy import DecisionPolicy
from detect_ofense.text import normalize

POLICY = DecisionPolicy.from_dict(
    {
        "offensive": {"review_at": 0.45, "block_at": 0.8},
        "categories": {"racism": {"review_at": 0.3, "block_at": 0.6}, "obscene": {"review_at": 0.6}},
    }
)


def test_normalize():
    assert normalize("RT @fulano Olha isso https://x.com/a KKKKKKK") == "@user olha isso <url> kkk"
    assert normalize("  ") == ""
    assert normalize(None) == ""


def test_policy_approved():
    status, reasons = POLICY.decide(0.1, {"racism": 0.05, "obscene": 0.1})
    assert status == "approved" and reasons == []


def test_policy_review_by_offensive():
    status, reasons = POLICY.decide(0.5, {"racism": 0.0})
    assert status == "review" and reasons[0]["rule"] == "offensive"


def test_policy_category_is_stricter():
    # score ofensivo baixo, mas racismo alto -> bloqueia
    status, reasons = POLICY.decide(0.3, {"racism": 0.7})
    assert status == "blocked" and reasons[0]["rule"] == "category:racism"


def test_policy_obscene_never_blocks():
    status, _ = POLICY.decide(0.1, {"obscene": 0.99})
    assert status == "review"


POLICY_4 = DecisionPolicy.from_dict(
    {
        "offensive": {"review_at": 0.5},
        "labels": {
            "DISCURSO_ODIO": {"review_at": 0.3, "block_at": 0.7},
            "OFENSIVO": {"review_at": 0.45, "block_at": 0.9},
            "SENSIVEL": {"review_at": 0.4},
        },
    }
)


def test_policy_hate_blocks_with_lower_threshold():
    labs = {"NAO_OFENSIVO": 0.2, "OFENSIVO": 0.05, "DISCURSO_ODIO": 0.75, "SENSIVEL": 0.0}
    status, reasons = POLICY_4.decide(0.8, {}, labs)
    assert status == "blocked" and reasons[0]["rule"] == "label:DISCURSO_ODIO"


def test_policy_sensitive_only_reviews():
    labs = {"NAO_OFENSIVO": 0.01, "OFENSIVO": 0.0, "DISCURSO_ODIO": 0.0, "SENSIVEL": 0.99}
    status, _ = POLICY_4.decide(0.99, {}, labs)
    assert status == "review"


def test_policy_without_label_scores_still_works():
    # chamada antiga (só score + categorias) continua válida
    assert POLICY_4.decide(0.1, {})[0] == "approved"
