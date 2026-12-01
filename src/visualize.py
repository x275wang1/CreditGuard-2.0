from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve
from src.data import FEATURES
from src.risk import sweep
def generate():
    out=Path("docs/charts");out.mkdir(parents=True,exist_ok=True)
    t=pd.read_csv("artifacts/test.csv");v=pd.read_csv("artifacts/validation.csv")
    report=json.loads(Path("artifacts/metrics.json").read_text())
    mode=report["mode"]
    if mode != "synthetic demo":
        raise ValueError("Public gallery export is restricted to synthetic data; build private historical analysis separately.")
    def plot(name,title,draw):
        fig,ax=plt.subplots(figsize=(8,4.4))
        draw(ax);ax.set_title(title,loc="left",fontweight="bold")
        ax.grid(axis="y",alpha=.2);ax.spines[["top","right"]].set_visible(False)
        fig.text(.02,.015,"CreditGuard | "+mode+" | Educational analysis",fontsize=8)
        fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(out/(name+".png"),dpi=130);plt.close(fig)
    for f in FEATURES:
        plot("distribution_"+f,"Distribution | "+f,lambda a,f=f:a.hist(t[f].dropna(),bins=25))
        def grouped(a,f=f):
            g=t.groupby(pd.qcut(t[f],5,duplicates="drop"),observed=True).target.mean()
            a.bar(range(len(g)),g);a.set_xticks(range(len(g)),[str(x) for x in g.index],rotation=20,fontsize=8);a.set_ylabel("Observed default rate")
        plot("default_"+f,"Default rate by "+f,grouped)
    def corr(a):
        c=t[FEATURES+["target"]].corr();im=a.imshow(c,vmin=-1,vmax=1);a.set_xticks(range(len(c)),c.columns,rotation=45,ha="right");a.set_yticks(range(len(c)),c.columns);a.figure.colorbar(im,ax=a)
    plot("correlation","Feature correlations",corr)
    plot("pd_distribution","Predicted default probability",lambda a:a.hist(t.pd,bins=30))
    fpr,tpr,_=roc_curve(t.target,t.pd)
    plot("roc","Held-out ROC curve",lambda a:(a.plot(fpr,tpr),a.plot([0,1],[0,1],linestyle="--"),a.set(xlabel="False positive rate",ylabel="True positive rate")))
    precision,recall,_=precision_recall_curve(t.target,t.pd)
    plot("pr","Held-out precision-recall",lambda a:(a.plot(recall,precision),a.set(xlabel="Recall",ylabel="Precision")))
    obs,pred=calibration_curve(t.target,t.pd,n_bins=10,strategy="quantile")
    plot("calibration","Probability calibration",lambda a:(a.plot(pred,obs,marker="o"),a.plot([0,1],[0,1],linestyle="--"),a.set(xlabel="Mean predicted PD",ylabel="Observed rate")))
    m=pd.DataFrame(report["validation"]).T
    for metric in m:
        plot("model_"+metric,"Validation model comparison | "+metric,lambda a,metric=metric:a.bar(m.index,m[metric]))
    grid=sweep(v)
    for k in ["profit","approval_rate","expected_loss"]:
        plot("policy_"+k,"Validation policy | "+k,lambda a,k=k:(a.plot(grid.threshold,grid[k]),a.set_xlabel("Maximum PD")))
    approved=t[t.pd<=report["threshold"]]
    stress=pd.DataFrame({"scenario":["Baseline","Mild","Recession","Severe"],"pd_multiplier":[1,1.25,1.75,2.5],"lgd":[.45,.50,.60,.70]})
    stress["expected_loss"]=[(np.minimum(approved.pd*m,1)*approved.loan_amnt*l).sum() for m,l in zip(stress.pd_multiplier,stress.lgd)]
    plot("stress","Fixed-policy portfolio stress test",lambda a:a.bar(stress.scenario,stress.expected_loss))
    t["band"]=pd.cut(t.pd,[0,.05,.1,.2,.4,1],include_lowest=True)
    g=t.groupby("band",observed=True).agg(exposure=("loan_amnt","sum"),pd=("pd","mean"),observed=("target","mean"))
    plot("concentration","Exposure by PD band",lambda a:(a.bar(g.index.astype(str),g.exposure),a.tick_params(axis="x",rotation=20)))
    plot("band_calibration","Risk band calibration",lambda a:g[["pd","observed"]].plot.bar(ax=a))
    stress.to_csv("docs/stress.csv",index=False)
    v[["pd","loan_amnt"]].to_csv("docs/policy_data.csv",index=False)
    Path("docs/results.json").write_text(json.dumps(report,indent=2))
    Path("docs/data.js").write_text("window.CG="+json.dumps({"report":report,"loans":v[["pd","loan_amnt"]].values.tolist(),"charts":sorted(p.name for p in out.glob("*.png"))})+";")
if __name__=="__main__": generate()
