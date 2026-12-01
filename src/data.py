import numpy as np
import pandas as pd

FEATURES = ["loan_amnt","annual_inc","dti","fico","revol_util","term"]
def synthetic(n=12000, seed=42):
    r=np.random.default_rng(seed)
    d=pd.DataFrame(dict(loan_amnt=r.uniform(1000,35000,n),
        annual_inc=r.lognormal(11,0.55,n),dti=r.uniform(2,40,n),
        fico=r.uniform(660,820,n),revol_util=r.uniform(0,100,n),
        term=r.choice([36,60],n)))
    z=-2.5+0.055*(d.dti-15)-0.025*(d.fico-700)+0.015*(d.revol_util-40)+0.5*(d.term==60)+0.8*d.loan_amnt/d.annual_inc
    d["target"]=r.binomial(1,1/(1+np.exp(-z)))
    d["issue_date"]=pd.date_range("2010-01-01",periods=n,freq="4h")
    return d

def load_real(path):
    # Restrict to older 36-month cohorts to reduce maturity bias.
    # Snapshot date is assumed to be end-2018; verify against source metadata.
    cols=["loan_amnt","annual_inc","dti","fico_range_low","fico_range_high","revol_util","term","issue_d","loan_status"]
    parts=[]
    for d in pd.read_csv(path,usecols=cols,chunksize=100000,low_memory=False):
        d["issue_date"]=pd.to_datetime(d.issue_d,format="%b-%Y",errors="coerce")
        d["term"]=pd.to_numeric(d.term.astype(str).str.extract(r"(\d+)")[0],errors="coerce")
        d=d[(d.issue_date < "2015-01-01") & (d.term==36) & d.loan_status.isin(["Fully Paid","Charged Off"])].copy()
        d["fico"]=(pd.to_numeric(d.fico_range_low,errors="coerce")+pd.to_numeric(d.fico_range_high,errors="coerce"))/2
        d["target"]=(d.loan_status=="Charged Off").astype(int)
        for c in FEATURES:
            d[c]=pd.to_numeric(d[c].astype(str).str.replace("%","",regex=False),errors="coerce")
        parts.append(d[FEATURES+["target","issue_date"]])
    return pd.concat(parts,ignore_index=True).dropna(subset=["issue_date","loan_amnt"]).sort_values("issue_date").reset_index(drop=True)
