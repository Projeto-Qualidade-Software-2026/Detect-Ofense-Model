from detect_ofense.training.diagnostics import diagnose


def h(epoch, tr_f1, va_f1, va_loss):
    return {"epoch": epoch, "train_f1": tr_f1, "val_f1": va_f1, "train_loss": 0.3, "val_loss": va_loss}


def test_underfitting():
    d = diagnose([h(1, 0.40, 0.39, 0.6), h(2, 0.45, 0.44, 0.59)])
    assert d["verdict"] == "underfitting"


def test_overfitting():
    d = diagnose([h(1, 0.75, 0.68, 0.45), h(2, 0.90, 0.70, 0.44), h(3, 0.99, 0.66, 0.60)])
    assert d["verdict"].startswith("overfitting") and d["best_epoch"] == 2


def test_balanced():
    d = diagnose([h(1, 0.75, 0.70, 0.45), h(2, 0.80, 0.72, 0.43)])
    assert d["verdict"] == "equilibrado"
