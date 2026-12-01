import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_curve, precision_recall_curve
from src.data import FEATURES
from src.risk import portfolio,sweep
st.set_page_config(page_title="CreditGuard",layout="wide")
st.title("CreditGuard | Credit Risk Intelligence")
p=Path("artifacts")
if not (p/"metrics.json").exists():
    st.error("Run python -m src.train first.");st.stop()
report=json.loads((p/"metrics.json").read_text())
st.info("Data mode: "+report["mode"]+" — educational simulation, not a lending decision tool.")
@st.cache_resource
def load_model(): return joblib.load(p/"model.joblib")
model=load_model()
v=pd.read_csv(p/"validation.csv");t=pd.read_csv(p/"test.csv")
page=st.sidebar.radio("Navigation",["Overview","Applicant assessment","Portfolio analytics","Strategy simulator","Model performance"])
if page=="Overview":
    m=portfolio(t,report["threshold"])
    cols=st.columns(4)
    for c,k,fmt in zip(cols,["approved","approval_rate","expected_loss","profit"],["{:,}","{:.1%}","${:,.0f}","${:,.0f}"]):
        c.metric(k.replace("_"," ").title(),fmt.format(m[k]))
    st.caption("Held-out cohort; assumed LGD 45%, cumulative pre-loss margin 8%.")
    st.dataframe(t.head(100))
elif page=="Applicant assessment":
    if report["mode"]!="synthetic demo":
        st.caption("Historical model supports 36-month loans only.")
    defaults=[10000,60000,20,700,40,36]
    ranges=[(1000,35000),(1000,1000000),(0,100),(660,850),(0,150),(36,60)]
    values={}
    for f,x,(lo,hi) in zip(FEATURES,defaults,ranges):
        values[f]=st.selectbox(f,[36] if report["mode"]!="synthetic demo" else [36,60]) if f=="term" else st.number_input(f,lo,hi,x)
    x=pd.DataFrame([values]);pd_=float(model.predict_proba(x)[:,1][0])
    st.metric("Estimated cohort default probability",f"{pd_:.2%}")
    st.metric("Illustrative expected loss",f"${pd_*values['loan_amnt']*.45:,.2f}")
    st.write("Simulated policy:", "Eligible" if pd_<=report["threshold"] else "Review")
    if st.button("Explain prediction with SHAP"):
        import shap
        bg=pd.read_csv(p/"background.csv")
        explainer=shap.Explainer(lambda a:model.predict_proba(pd.DataFrame(a,columns=FEATURES))[:,1],bg,algorithm="permutation")
        e=explainer(x,max_evals=65)
        st.bar_chart(pd.Series(e.values[0],index=FEATURES,name="PD contribution"))
        st.caption("Associational explanation, not a regulatory adverse-action notice.")
elif page=="Portfolio analytics":
    a=t.copy();a["risk_band"]=pd.cut(a.pd,[0,.05,.10,.20,.40,1],include_lowest=True).astype(str)
    a["expected_loss"]=a.pd*a.loan_amnt*.45
    g=a.groupby("risk_band").agg(loans=("target","size"),observed_default=("target","mean"),mean_pd=("pd","mean"),exposure=("loan_amnt","sum"),expected_loss=("expected_loss","sum"))
    st.dataframe(g);st.bar_chart(g[["observed_default","mean_pd"]])
elif page=="Strategy simulator":
    st.caption("Explore validation cohort only; assumptions apply over the modeled loan horizon.")
    lgd=st.slider("LGD",0.,1.,.45);margin=st.slider("Pre-loss margin",0.,.3,.08)
    threshold=st.slider("Maximum PD",0.,1.,float(report["threshold"]))
    m=portfolio(v,threshold,lgd,margin)
    for c,(k,value) in zip(st.columns(4),[(k,m[k]) for k in ["approval_rate","expected_default_rate","expected_loss","profit"]]):
        c.metric(k.replace("_"," ").title(),f"{value:.1%}" if "rate" in k else f"${value:,.0f}")
    grid=sweep(v,lgd,margin);st.line_chart(grid.set_index("threshold")["profit"])
    st.write("Best grid threshold:",float(grid.loc[grid.profit.idxmax(),"threshold"]))
else:
    st.json(report)
    fpr,tpr,_=roc_curve(t.target,t.pd);precision,recall,_=precision_recall_curve(t.target,t.pd)
    st.subheader("ROC curve");st.line_chart(pd.DataFrame({"FPR":fpr,"TPR":tpr}).set_index("FPR"))
    st.subheader("Precision-recall curve");st.line_chart(pd.DataFrame({"Recall":recall,"Precision":precision}).set_index("Recall"))
    from sklearn.calibration import calibration_curve
    obs,pred=calibration_curve(t.target,t.pd,n_bins=10,strategy="quantile")
    st.subheader("Calibration");st.line_chart(pd.DataFrame({"Predicted":pred,"Observed":obs}).set_index("Predicted"))
