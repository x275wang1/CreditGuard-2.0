import numpy as np
import pandas as pd

def portfolio(frame, threshold, lgd=.45, margin=.08):
    if not 0<=threshold<=1 or not 0<=lgd<=1:
        raise ValueError("Threshold and LGD must be in [0,1]")
    a=frame.loc[frame.pd<=threshold]
    exposure=float(a.loan_amnt.sum())
    loss=float((a.pd*a.loan_amnt*lgd).sum())
    return dict(approved=len(a),approval_rate=len(a)/max(len(frame),1),
        expected_default_rate=float(a.pd.mean()) if len(a) else 0.,
        exposure=exposure,expected_loss=loss,profit=exposure*margin-loss)

def sweep(frame,lgd=.45,margin=.08):
    return pd.DataFrame([dict(threshold=float(t),**portfolio(frame,t,lgd,margin))
                         for t in np.linspace(0,1,101)])
