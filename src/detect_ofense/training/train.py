"""Orquestra: carregar dados -> treinar -> avaliar -> salvar modelo + relatório."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config import ARTIFACTS, REPORTS, load_yaml, new_version
from ..data import DEFAULT_DATA_CONFIG, load_split
from ..inference.policy import DecisionPolicy
from ..models import get_model_class, load_model
from .diagnostics import diagnose, plot_curves
from .evaluate import best_threshold, evaluate, problem_score, simulate_policy


def run_training(
    config_path: str, policy_path: str = "configs/policy.yaml", device: str | None = None, epochs: int | None = None
) -> Path:
    cfg = load_yaml(config_path)
    name = cfg["model"]
    if device:
        cfg.setdefault("train", {})["device"] = device
    if epochs:
        cfg.setdefault("train", {})["epochs"] = epochs
    version = cfg.get("version") or new_version()
    if cfg.get("version_suffix"):
        version = f"{version}-{cfg['version_suffix']}"  # ex.: 20261023-021500-v2

    data_cfg = cfg.get("data") or DEFAULT_DATA_CONFIG
    train, val, test = (load_split(s, data_cfg) for s in ("train", "val", "test"))
    print(f"[dados] {data_cfg} | rótulos {train.label_names} | treino={len(train)} validação={len(val)} teste={len(test)}")

    cls = get_model_class(name)
    model = cls(cfg, train.label_names, train.category_names)
    t0 = time.time()
    fit_info = model.fit(train, val)
    train_secs = round(time.time() - t0, 1)
    print(f"[treino] concluído em {train_secs}s")

    out_dir = ARTIFACTS / name / version
    report = build_report(model, val, test, policy_path)
    if fit_info.get("history"):
        report["training_curves"] = fit_info["history"]
        report["diagnosis"] = diagnose(fit_info["history"])
    meta = {
        "version": version,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "train_seconds": train_secs,
        "fit": fit_info,
        "suggested_threshold": report["suggested_threshold"],
        "data_config": data_cfg,
        "test_metrics": {"labels": {k: report["test"]["labels"][k] for k in ("macro_f1", "accuracy")},
                         "labels_sem_sinteticos": {k: report["test"].get("labels_sem_sinteticos", {}).get(k)
                                                   for k in ("macro_f1", "accuracy")},
                         "offensive": report["test"]["offensive"]},
    }
    model.save(out_dir, meta)

    # sanity check: o que foi salvo carrega e prevê igual
    reloaded = load_model(out_dir, device="cpu")
    reloaded.predict_proba(test.texts[:4])

    REPORTS.mkdir(parents=True, exist_ok=True)
    rep_file = REPORTS / f"{name}_{version}.json"
    rep_file.write_text(
        json.dumps({"model": name, "version": version, "data_config": data_cfg, **report}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print_summary(name, version, report)
    if "diagnosis" in report:
        d = report["diagnosis"]
        print(f"  diagnóstico: {d['verdict']} | melhor época {d['best_epoch']} | " + " ".join(d["notes"]))
        png = plot_curves(fit_info["history"], REPORTS / f"{name}_{version}_curvas.png", f"{name} ({version})")
        if png:
            print(f"[ok] curvas em {png}")
    print(f"[ok] modelo em {out_dir}\n[ok] relatório em {rep_file}")
    return out_dir


def build_report(model, val, test, policy_path: str) -> dict[str, Any]:
    pv_lab, _ = model.predict_proba(val.texts)
    thr = best_threshold(val.offensive, problem_score(pv_lab))
    t0 = time.time()
    pt_lab, pt_cat = model.predict_proba(test.texts)
    ms = (time.time() - t0) * 1000 / max(1, len(test))
    policy = DecisionPolicy.from_yaml(policy_path)
    return {
        "suggested_threshold": round(thr, 3),
        "inference_ms_per_text": round(ms, 3),
        "test": evaluate(test, pt_lab, pt_cat, tuned_threshold=thr),
        "policy_on_test": simulate_policy(policy, test, pt_lab, pt_cat),
    }


def print_summary(name: str, version: str, report: dict[str, Any]) -> None:
    lab = report["test"]["labels"]
    o = report["test"]["offensive"]
    print(f"\n===== {name} ({version}) — conjunto de TESTE =====")
    print(f"RÓTULO: macro-F1 {lab['macro_f1']} | acurácia {lab['accuracy']}")
    if "labels_sem_sinteticos" in report["test"]:
        r = report["test"]["labels_sem_sinteticos"]
        print(f"  só dados REAIS ({r['rows']} textos, sem ToxSyn): macro-F1 {r['macro_f1']} | acurácia {r['accuracy']}"
              "  <- o número honesto")
    for n, m in lab["per_label"].items():
        print(f"  {n:<14} F1 {m['f1']:.4f} | precisão {m['precision']:.4f} | recall {m['recall']:.4f} | "
              f"{m['support']} exemplos" + (f"  ({m['note']})" if "note" in m else ""))
    names = list(lab["confusion"])
    print("  confusão (linha = verdade, coluna = previsto):")
    print("    " + " ".join(f"{n[:9]:>9}" for n in [""] + names))
    for t in names:
        print("    " + f"{t[:9]:>9} " + " ".join(f"{lab['confusion'][t][p]:>9}" for p in names))
    print(f"TEM PROBLEMA? (sim/não): AUC {o['roc_auc']} | F1@0.5 {o['at_0.5']['f1']} | "
          f"precisão {o['at_0.5']['precision']} | recall {o['at_0.5']['recall']}")
    if "at_tuned" in o:
        print(f"  F1 com limiar ajustado ({o['at_tuned']['threshold']}): {o['at_tuned']['f1']}")
    for src, s in report["test"]["by_source"].items():
        print(f"  {src}: macro-F1 {s['macro_f1']} | acurácia {s['accuracy']} | AUC sim/não {s['roc_auc']}")
    cats = report["test"]["categories"]
    print("  categorias (AUC): " + ", ".join(f"{c}={v.get('roc_auc', '-')}" for c, v in cats.items()))
    pol = report["policy_on_test"]
    print(f"  política: {pol['distribution']} | ofensivo aprovado {pol['offensive_escaped_as_approved']} | limpo bloqueado {pol['clean_wrongly_blocked']}")
    print(f"  inferência: {report['inference_ms_per_text']} ms/texto")
