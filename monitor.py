"""Drift check for a batch of new applications.

    python monitor.py build           # reference from the development data -> artifacts/reference.json
    python monitor.py check new.csv   # exit code 1 when any field or the score is in alert
    python monitor.py simulate        # unchanged test data vs three made-up problems -> reports/drift.csv
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.credit import prepare
from src.drift import make_reference, report

ART = Path("artifacts")
META = json.loads((ART / "model_meta.json").read_text())


def with_score(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.reindex(columns=META["raw_cols"])
    booster = lgb.Booster(model_file=str(ART / "model.txt"))
    return raw.assign(SCORE=booster.predict(prepare(raw, META["cats"])[META["features"]]))


def load_split():
    """Same split as the notebook: the development part is the reference, the test part plays the new applicants."""
    app = pd.read_csv("data/raw/application_train.csv")
    dev, test = train_test_split(app, test_size=0.2, stratify=app["TARGET"], random_state=42)
    return dev, test


def simulate(test: pd.DataFrame, ref: dict) -> pd.DataFrame:
    test = test.sample(10_000, random_state=0)
    scenarios = {
        "no change": {},
        "incomes 30% lower": {"AMT_INCOME_TOTAL": test["AMT_INCOME_TOTAL"] * 0.7},
        "external score 3 stops arriving": {"EXT_SOURCE_3": np.nan},
        "younger applicants (20 years less, minimum 21)": {"DAYS_BIRTH": (test["DAYS_BIRTH"] + 20 * 365.25).clip(upper=-21 * 365.25)},
    }
    rows = []
    for name, change in scenarios.items():
        scored = with_score(test.assign(**change))
        r = report(scored, ref)
        fields = r[r.field != "SCORE"]
        rows.append({"scenario": name, "fields in alert": ", ".join(fields[fields.status == "alert"].field) or "none",
                     "highest field PSI": fields.psi.max(), "score PSI": r.set_index("field").psi["SCORE"],
                     "approved": (scored.SCORE < META["t1"]).mean()})
    return pd.DataFrame(rows).round(3)


def main(cmd: str, *args: str) -> int:
    path = ART / "reference.json"
    if cmd == "build":
        path.write_text(json.dumps(make_reference(with_score(load_split()[0]))))
        return 0
    ref = json.loads(path.read_text())
    if cmd == "simulate":
        out = simulate(load_split()[1], ref)
        Path("reports").mkdir(exist_ok=True)
        out.to_csv("reports/drift.csv", index=False)
        print(out.to_string(index=False))
        return 0
    r = report(with_score(pd.read_csv(args[0])), ref)
    print(r.head(10).round(3).to_string(index=False))
    return int((r.status == "alert").any())


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
