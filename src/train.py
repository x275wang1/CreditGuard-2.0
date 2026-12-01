import argparse, json, sqlite3
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve
from src.data import FEATURES, synthetic, load_real
from src.risk import sweep, portfolio

def metrics(y,p):
    f,t,_=roc_curve(y,p)
    return dict(roc_auc=roc_auc_score(y,p),pr_auc=average_precision_score(y,p),
                brier=brier_score_loss(y,p),ks=float(max(t-f)))

def train(path=None,out="artifacts",logistic_only=False):
    d=(load_real(path) if path else synthetic()).sort_values("issue_date").reset_index(drop=True)
    # Four chronological partitions: fit, calibration, selection, final test.
    dates=d.issue_date.drop_duplicates().sort_values().tolist()
    cuts=[dates[int(len(dates)*f)] for f in (.55,.70,.85)]
    groups=[d[d.issue_date<cuts[0]],d[(d.issue_date>=cuts[0])&(d.issue_date<cuts[1])],
            d[(d.issue_date>=cuts[1])&(d.issue_date<cuts[2])],d[d.issue_date>=cuts[2]]]
    fit,cal,val,test=groups
    if any(g.target.nunique()!=2 for g in groups):
        raise ValueError("Each chronological partition needs both outcomes.")
    candidates={"logistic":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(max_iter=1000))}
    if not logistic_only:
        from sklearn.ensemble import RandomForestClassifier
        candidates["random_forest"]=make_pipeline(SimpleImputer(strategy="median"),RandomForestClassifier(n_estimators=120,min_samples_leaf=20,n_jobs=2,random_state=42))
        from xgboost import XGBClassifier
        candidates["xgboost"]=make_pipeline(SimpleImputer(strategy="median"),XGBClassifier(n_estimators=150,max_depth=3,learning_rate=.05,n_jobs=2,random_state=42))
    models={}; scores={}
    for name,m in candidates.items():
        m.fit(fit[FEATURES],fit.target)
        # Prefitted estimator, independent chronological calibration sample.
        try:
            from sklearn.frozen import FrozenEstimator
            c=CalibratedClassifierCV(FrozenEstimator(m),method="sigmoid")
        except ImportError:
            c=CalibratedClassifierCV(m,cv="prefit",method="sigmoid")
        c.fit(cal[FEATURES],cal.target)
        models[name]=c
        scores[name]=metrics(val.target,c.predict_proba(val[FEATURES])[:,1])
    winner=min(scores,key=lambda k:scores[k]["brier"])
    model=models[winner]
    def scored(g):
        a=g.copy()
        a["pd"]=model.predict_proba(a[FEATURES])[:,1]
        return a
    v,t=scored(val),scored(test)
    grid=sweep(v)
    threshold=float(grid.loc[grid.profit.idxmax(),"threshold"])
    report=dict(mode="historical accepted loans" if path else "synthetic demo",model=winner,
        validation=scores,test=metrics(t.target,t.pd),threshold=threshold,
        test_policy=portfolio(t,threshold),partition_sizes=[len(g) for g in groups])
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    joblib.dump(model,out/"model.joblib")
    fit[FEATURES].sample(min(100,len(fit)),random_state=42).to_csv(out/"background.csv",index=False)
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    v.to_csv(out/"validation.csv",index=False);t.to_csv(out/"test.csv",index=False)
    with sqlite3.connect(out/"creditguard.db") as con:
        t.to_sql("loans",con,index=False,if_exists="replace")
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data");p.add_argument("--out",default="artifacts")
    p.add_argument("--logistic-only",action="store_true")
    a=p.parse_args()
    print(json.dumps(train(a.data,a.out,a.logistic_only),indent=2))
