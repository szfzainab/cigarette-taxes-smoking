<div align="center">

# Do Cigarette Taxes Reduce Smoking?

**Estimating the price elasticity of cigarette demand with tax instruments and 30 years of US state data**

![tests](https://github.com/szfzainab/cigarette-taxes-smoking/actions/workflows/ci.yml/badge.svg)
![field](https://img.shields.io/badge/field-health%20economics-0F766E)
![method](https://img.shields.io/badge/method-IV%20%7C%20panel%20FE-D97706)
![license](https://img.shields.io/badge/license-MIT-1F2937)

*Syeda Zainab Fatima · Lahore University of Management Sciences*

</div>

> ### 📌 Bottom line
> **A 10% rise in the real price of cigarettes cuts consumption by about 12%** (elasticity −1.20, s.e. 0.20).
> The answer is stable across seven designs (−0.94 to −1.41). Taxes are one of the few tools that change an addictive behaviour at population scale.

---

## 1 · The policy question

Smoking is a textbook case where the private choice imposes costs the smoker undervalues (addiction, future health) and others pay for (public health spending, second-hand smoke). Governments use **excise taxes** to correct this. Whether that works depends on a single number: **how strongly smokers respond to price**. If demand is inelastic, a tax mostly raises revenue; if it is elastic, it mostly reduces smoking.

## 2 · Why you can't just regress quantity on price

Price and quantity are set **jointly** by supply and demand. States where people smoke more may also see higher prices (demand pushes price up) or lower prices (tobacco-producing states). An ordinary regression mixes these channels, so it does not measure the demand response.

**Solution: instrumental variables.** Taxes shift the price consumers pay but are set by legislatures, not by this year's smoking. I use two tax instruments:

| Instrument | Why it is useful | Worry |
|---|---|---|
| **General sales tax** applied to cigarettes | Set for the whole budget, not for tobacco | Weaker link to price |
| **Cigarette-specific excise tax** | Large, strong first stage (F > 100) | Could respond to state anti-smoking sentiment |

Taking **10-year changes (1985 → 1995) within each state** removes everything permanent about a state (culture, tobacco farming, religion) before any instrument is used.

## 3 · Results

![Price and smoking over time](figures/fig1_price_and_smoking.png)

![Elasticities across designs](figures/fig2_elasticities.png)

| Design | Elasticity | s.e. | First-stage F |
|---|---:|---:|---:|
| OLS, 1995 cross-section | −1.41 | 0.26 | — |
| IV (sales tax), 1995 cross-section | −1.14 | 0.37 | 44.7 |
| OLS, 10-year change | −1.06 | 0.16 | — |
| IV (sales tax), 10-year change | −0.94 | 0.21 | 33.7 |
| IV (cigarette tax), 10-year change | −1.34 | 0.23 | 107.2 |
| **IV (both taxes), 10-year change** · *preferred* | **−1.20** | **0.20** | **88.6** |
| Two-way fixed-effects panel, 46 states × 30 years | −1.02 | 0.22 | — |

Panel standard errors are clustered by state; cross-section errors are heteroskedasticity-robust (HC1).

**Reading the table**
- Over a decade, demand is **close to unit elastic**: long-run responses are larger than the short-run figures (≈ −0.3 to −0.5) often quoted, because quitting and not starting take time.
- The two instruments give different answers (−0.94 vs −1.34). That gap is a useful warning: if both were perfectly valid they should agree, so the excise-tax estimate may partly pick up anti-smoking sentiment that drives both taxes and quitting.
- In the panel, the **cheapest neighbouring-state price** has a small, imprecise effect (−0.12, s.e. 0.08). I find no strong evidence of cross-border "bootlegging" once state and year effects are removed.

## 4 · Credibility checks built into the code

- ✅ **Replication:** every IV estimate reproduces the published values in Stock & Watson (*Introduction to Econometrics*, ch. 12) to two decimals, coefficients **and** standard errors. These are automated tests.
- ✅ **Known-truth simulation:** in simulated data where price responds to demand shocks, OLS is biased towards zero and my 2SLS recovers the true elasticity of −1.
- ✅ **Cross-checked standard errors:** clustered errors match `statsmodels` to 1e-8.
- ✅ Estimators are written in plain NumPy (`cigtax/estimators.py`), so every step of 2SLS is visible.

## 5 · Run it

```bash
git clone https://github.com/szfzainab/cigarette-taxes-smoking.git
cd cigarette-taxes-smoking
make install   # dependencies
make results   # downloads data, estimates everything, redraws both figures
make test      # 8 checks
```

## 6 · Data

| Dataset | Coverage | Source |
|---|---|---|
| State cigarette panel | 46 states, 1963–1992: price, sales per capita, income, cheapest neighbouring price | Baltagi & Levin (1992); Baltagi, *Econometric Analysis of Panel Data* |
| State cross-sections | 48 states, 1985 and 1995: packs, price, income, sales and excise taxes | Stock & Watson, *Introduction to Econometrics* |

Both are downloaded automatically from the open [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/) mirror. All money values are deflated by the CPI.

## 7 · Limits and next steps

- Data end in 1995. The obvious extension is to the **2009 federal tax increase** and to **e-cigarettes**, where substitution between products matters.
- Aggregate sales are not individual smoking: they miss cross-border and online purchases and cannot separate quitting from smoking less. Linking state taxes to survey data on individual smoking (e.g. BRFSS) would answer *who* responds, especially young and low-income smokers.

---

<sub>Structure: `cigtax/data.py` builds variables · `cigtax/estimators.py` OLS / 2SLS / fixed effects · `cigtax/analysis.py` runs everything · `tests/` replication and simulation checks · `brief/` one-page policy brief.</sub>
