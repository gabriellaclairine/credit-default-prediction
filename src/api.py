"""Scoring API: raw application fields in, calibrated default probability and approve / review / reject out."""
import json
import os
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.credit import decide, prepare

ART = Path(os.getenv("ARTIFACT_DIR", Path(__file__).resolve().parents[1] / "artifacts"))
meta = json.loads((ART / "model_meta.json").read_text())
booster = lgb.Booster(model_file=str(ART / "model.txt"))

app = FastAPI(title="Credit default scoring demo")


class Application(BaseModel):
    features: dict[str, float | str | None]  # any subset of the application columns; missing ones are treated as unknown


def thresholds() -> tuple[float, float]:
    """Defaults come from the notebook; set the environment variables T1 and T2 to change them without retraining."""
    t1 = float(os.getenv("T1") or meta["t1"])
    t2 = float(os.getenv("T2") or meta["t2"])
    if not 0 <= t1 <= t2 <= 1:
        raise ValueError("thresholds must satisfy 0 <= T1 <= T2 <= 1")
    return t1, t2


@app.get("/health")
def health():
    return {"status": "ok", "model_version": meta["model_version"]}


@app.post("/score")
def score(req: Application):
    unknown = sorted(set(req.features) - set(meta["raw_cols"]))
    if unknown:
        raise HTTPException(422, f"unknown fields: {unknown}")
    row = pd.DataFrame([req.features]).reindex(columns=meta["raw_cols"])
    x = prepare(row, meta["cats"])[meta["features"]]
    p = float(booster.predict(x)[0])  # already a calibrated probability (see notebook, section 5)
    t1, t2 = thresholds()
    return {"decision": decide(p, t1, t2), "score": round(p, 4), "model_version": meta["model_version"]}
