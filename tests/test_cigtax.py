import numpy as np
import pandas as pd
import pytest

from cigtax import data
from cigtax.estimators import demean_twoway, ols, tsls


# --- 1. Reproduce published textbook numbers (Stock & Watson, ch. 12) -------------------------
@pytest.fixture(scope="module")
def sw():
    return data.cross_sections(), data.long_differences()


def test_iv_1995_matches_stock_watson(sw):
    cs, _ = sw
    c = cs[cs.year == 1995]
    f = tsls(c.ln_packs, c[["ln_price"]], c[[]], c[["sales_tax"]])
    assert f.coef["ln_price"] == pytest.approx(-1.08, abs=0.005)
    assert f.se["ln_price"] == pytest.approx(0.32, abs=0.005)


@pytest.mark.parametrize("ins,beta,se", [(["d_sales_tax"], -0.94, 0.21),
                                         (["d_cig_tax"], -1.34, 0.23),
                                         (["d_sales_tax", "d_cig_tax"], -1.20, 0.20)])
def test_long_difference_iv_matches_stock_watson(sw, ins, beta, se):
    _, ld = sw
    f = tsls(ld.d_ln_packs, ld[["d_ln_price"]], ld[["d_ln_income"]], ld[ins])
    assert f.coef["d_ln_price"] == pytest.approx(beta, abs=0.005)
    assert f.se["d_ln_price"] == pytest.approx(se, abs=0.005)
    assert f.first_stage_F > 10  # instruments are strong


# --- 2. The estimator recovers a known truth where OLS fails -----------------------------------
def test_2sls_fixes_simultaneity_bias():
    rng = np.random.default_rng(7)
    n = 20_000
    tax = rng.normal(size=n)
    demand_shock = rng.normal(size=n)
    price = 0.8 * tax + 0.6 * demand_shock + rng.normal(size=n)  # price responds to demand
    quantity = -1.0 * price + demand_shock
    df = pd.DataFrame({"q": quantity, "p": price, "z": tax})
    biased = ols(df.q, df[["p"]]).coef["p"]
    iv = tsls(df.q, df[["p"]], df[[]], df[["z"]])
    assert biased > -0.85                               # OLS is pulled towards zero
    assert iv.coef["p"] == pytest.approx(-1.0, abs=0.03)
    lo, hi = iv.ci("p")
    assert lo < -1.0 < hi


# --- 3. Data construction and fixed effects -----------------------------------------------------
def test_panel_is_balanced_46_states_30_years():
    p = data.panel()
    assert p.state.nunique() == 46 and p.year.min() == 1963 and p.year.max() == 1992
    assert len(p) == 46 * 30


def test_twoway_demeaning_removes_state_and_year_means():
    p = data.panel()
    X = demean_twoway(p, ["ln_sales", "ln_price"], "state", "year")
    assert np.abs(X.groupby(p.state).mean().to_numpy()).max() < 1e-9
    assert np.abs(X.groupby(p.year).mean().to_numpy()).max() < 1e-9


def test_clustered_se_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    p = data.panel()
    f = ols(p.ln_sales, p[["ln_price", "ln_income"]], groups=p.state)
    ref = sm.OLS(p.ln_sales, sm.add_constant(p[["ln_price", "ln_income"]])).fit(
        cov_type="cluster", cov_kwds={"groups": p.state})
    assert np.allclose(f.se.to_numpy(), ref.bse.to_numpy(), atol=1e-8)
