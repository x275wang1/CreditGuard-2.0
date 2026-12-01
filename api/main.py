from functools import lru_cache
from pathlib import Path
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from src.data import FEATURES
app=FastAPI(title="CreditGuard Educational API")
class Applicant(BaseModel):
    loan_amnt: float=Field(gt=0)
    annual_inc: float=Field(gt=0)
    dti: float=Field(ge=0,le=100)
    fico: float=Field(ge=300,le=850)
    revol_util: float=Field(ge=0,le=150)
    term: Literal[36,60]
@lru_cache
def artifacts():
    p=Path("artifacts")
    return joblib.load(p/"model.joblib"),json.loads((p/"metrics.json").read_text())
@app.get("/health")
def health(): return {"trained":Path("artifacts/model.joblib").exists()}
@app.post("/predict")
def predict(a:Applicant):
    try: model,report=artifacts()
    except FileNotFoundError: raise HTTPException(503,"Train the model first")
    if report["mode"]!="synthetic demo" and a.term!=36:
        raise HTTPException(422,"Historical model supports 36-month loans only")
    pd_=float(model.predict_proba(pd.DataFrame([a.model_dump()])[FEATURES])[:,1][0])
    return {"pd":pd_,"expected_loss":pd_*a.loan_amnt*.45,
            "simulated_policy":"eligible" if pd_<=report["threshold"] else "review","mode":report["mode"]}
