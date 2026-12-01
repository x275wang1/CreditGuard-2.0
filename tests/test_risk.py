import pandas as pd
import pytest
from src.risk import portfolio,sweep
def test_expected_loss():
    d=pd.DataFrame({"pd":[.02,.2],"loan_amnt":[10000,10000]})
    m=portfolio(d,.1,.45,.08)
    assert m["approved"]==1
    assert m["expected_loss"]==pytest.approx(90)
    assert m["profit"]==pytest.approx(710)
def test_empty_policy():
    d=pd.DataFrame({"pd":[.2],"loan_amnt":[10000]})
    assert portfolio(d,0)["profit"]==0
def test_sweep():
    d=pd.DataFrame({"pd":[.02,.2],"loan_amnt":[10000,10000]})
    assert len(sweep(d))==101
