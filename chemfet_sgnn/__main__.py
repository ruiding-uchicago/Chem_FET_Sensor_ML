"""Command line: python -m chemfet_sgnn <command> [options]   (one JSON object or one CSV table on stdout)

  info                                                                  data overview (JSON)
  train    --model KIND [KIND ...] --profile --repeats --no-augment --params --tune --groups --out
           train/test evaluation of one or more models (JSON); --out refits on all records and saves the model
  tune     --model --profile --method --trials --folds --groups      BALLET or random search on all records (JSON)
  screen   --model --target --medium --sensor-type --temperature --pH --top    rank probe materials (CSV)
  explain  --model --method ig|shap --top-k                             feature-importance frequencies (CSV)
  rmt                                                                   Marchenko-Pastur + sparse PCA check (JSON)

Every command accepts --data DIR: read samples.csv / substances.csv (same columns) from DIR.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _params(text: str | None) -> dict | None:
    """--params: a JSON object, or a JSON file (e.g. the output of `tune`, whose "best" entry is used)."""
    if not text:
        return None
    obj = json.loads(Path(text).read_text()) if os.path.isfile(text) else json.loads(text)
    return obj.get("best", obj) if isinstance(obj, dict) else obj


def _dump(obj):
    print(json.dumps(obj, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))


def main(argv=None):
    from . import config
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", metavar="DIR", help="directory with samples.csv and substances.csv (default: bundled data)")
    p = argparse.ArgumentParser(prog="chemfet_sgnn", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", parents=[common])

    t = sub.add_parser("train", parents=[common])
    t.add_argument("--model", nargs="+", default=["sgnn"], choices=config.MODELS, metavar="KIND",
                   help=f"one or more of {' '.join(config.MODELS)}")
    t.add_argument("--profile", default="quick", choices=list(config.PROFILES))
    t.add_argument("--repeats", type=int, help="train/test runs (default: profile)")
    t.add_argument("--no-augment", action="store_true", help="train on original records only")
    t.add_argument("--params", metavar="JSON", help="hyper-parameters: JSON object or file (tune output); one model")
    t.add_argument("--tune", type=int, default=0, metavar="TRIALS", help="tune.search with TRIALS candidates per run")
    t.add_argument("--groups", metavar="COLUMN", help="optional column for grouped splitting, e.g. doi")
    t.add_argument("--out", help="refit on all records and save the model here (.pkl; one file per model)")

    u = sub.add_parser("tune", parents=[common])
    u.add_argument("--model", default="sgnn", choices=config.MODELS)
    u.add_argument("--profile", default="quick", choices=list(config.PROFILES))
    u.add_argument("--method", default=config.TUNE["method"], choices=["ballet", "random"])
    u.add_argument("--trials", type=int, default=config.TUNE["trials"])
    u.add_argument("--folds", type=int, default=config.TUNE["folds"])
    u.add_argument("--groups", metavar="COLUMN", help="optional column for grouped splitting, e.g. doi")

    c = config.SCREEN
    s = sub.add_parser("screen", parents=[common])
    s.add_argument("--model", required=True, help="model saved by train --out")
    s.add_argument("--target", action="append", help=f"repeatable (default: {c['target']})")
    s.add_argument("--medium", action="append", help=f"medium substance, repeatable (default: {' '.join(c['medium'])})")
    s.add_argument("--sensor-type", choices=["liquid", "gas"], help=f"default: {c['sensor_type']}")
    s.add_argument("--temperature", type=float, help=f"operating temperature in C (default: {c['temperature_C']})")
    s.add_argument("--pH", type=float, help=f"medium pH (default: {c['pH']}; -1 for gas sensing)")
    s.add_argument("--top", type=int, default=c["top"], help="probes per target; 0 = all")

    e = sub.add_parser("explain", parents=[common])
    e.add_argument("--model", required=True)
    e.add_argument("--method", default="ig", choices=["ig", "shap"])
    e.add_argument("--top-k", type=int, default=config.EXPLAIN["top_k"])

    sub.add_parser("rmt", parents=[common])
    a = p.parse_args(argv)
    if a.cmd == "train" and a.params and len(a.model) > 1:
        p.error("--params takes one --model")
    if a.data:
        from .data import use
        use(a.data)

    if a.cmd == "info":
        from .data import summary
        _dump(summary())
    elif a.cmd == "train":
        from .data import load_samples
        from .train import compare, fit
        samples = load_samples()
        params = _params(a.params)
        res = compare(a.model, a.profile, repeats=a.repeats, augment=not a.no_augment, params=params,
                      tune_trials=a.tune, samples=samples, groups=a.groups)
        res = {"profile": a.profile, "augment": not a.no_augment, "groups": a.groups, **res}
        if a.out:
            data = samples if not a.no_augment else samples[samples.variant == "original"]
            out, saved = Path(a.out), {}
            for kind in res["models"]:
                path = out if len(res["models"]) == 1 else out.with_name(f"{out.stem}_{kind}{out.suffix}")
                p_kind = params
                if a.tune:
                    from .tune import search
                    p_kind, _ = search(kind, data, trials=a.tune, profile=a.profile, groups=a.groups)
                fit(kind, data, p_kind, a.profile).save(str(path))
                saved[kind] = str(path)
            res["saved"] = saved
        _dump(res)
    elif a.cmd == "tune":
        from .data import load_samples
        from .tune import search
        best, table = search(a.model, load_samples(), a.trials, a.folds, a.profile, a.groups, a.method)
        _dump({"model": a.model, "method": a.method, "profile": a.profile, "folds": a.folds, "best": best,
               "candidates": table.to_dict("records")})
    elif a.cmd == "screen":
        from .screen import screen_probes, screen_targets
        from .train import Trained
        model = Trained.load(a.model)
        targets = a.target or [c["target"]]
        kw = {"medium": a.medium, "sensor_type": a.sensor_type, "temperature_C": a.temperature, "pH": a.pH,
              "top": a.top}
        df = (screen_probes(model, targets[0], **kw) if len(targets) == 1 else screen_targets(model, targets, **kw))
        df.to_csv(sys.stdout, index=False)
    elif a.cmd == "explain":
        from . import explain
        from .data import load_samples
        from .train import Trained
        model, samples = Trained.load(a.model), load_samples()
        orig = samples[samples.variant == "original"]
        df = (explain.integrated_gradients(model, orig, top_k=a.top_k) if a.method == "ig"
              else explain.shap_attributions(model, orig, samples, top_k=a.top_k))
        df.to_csv(sys.stdout, index=False)
    elif a.cmd == "rmt":
        from .explain import rmt
        df = rmt()
        _dump({**df.attrs, "features": df.to_dict("records")})


if __name__ == "__main__":
    main()
