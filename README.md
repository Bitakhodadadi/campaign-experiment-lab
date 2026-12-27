# 🧪 Campaign Experiment Lab

**A/B testing done right for marketing campaigns:** guardrails first, then the effect, with variance reduction, a Bayesian readout, segment analysis and a simulation that shows *why* you shouldn't peek.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-stats-8CAAE6?logo=scipy&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

Campaign results usually reach stakeholders as one number ("+10% conversion!"). This repo is the checklist I run before I believe that number. Each statistical method is a small, tested function (`numpy` + `scipy` only) that is easy to audit.

## The scenario

A learning platform messages learners who have been inactive for 14+ days (24,000 users, 50/50 split):

| Arm | Message |
|---|---|
| Control | Generic reminder: *"We miss you! Come back and keep learning."* |
| Treatment | Personalised nudge: *"Your next exercise: Decision Trees · 5 min"* |

**Primary metric:** returned within 7 days · **Secondary:** exercises completed · **Guardrail:** unsubscribes · **Covariate:** exercises in the 28 days *before* the test

## The readout, step by step

### 1 · Guardrail: is the split healthy? (Sample Ratio Mismatch)

A chi-square test on assignment counts runs **before** any metric is read. In scenario B, treatment messages to low-activity users silently failed to log:

| | Clean test | Broken logging |
|---|---|---|
| Users (control / treatment) | 11,839 / 12,161 | 11,839 / 11,247 |
| SRM p-value | 0.038 ✅ | **0.0001 ❌** |
| Observed lift | +5.7% | **+10.4%** (inflated) |
| Decision | SHIP | **STOP: fix logging first** |

The broken test looks *twice as good* and is wrong. The SRM check is what catches it.

### 2 · The effect, frequentist and Bayesian

![Readout](reports/figures/readout.png)

Return rate went from 30.8% to 32.5% (**+5.7% relative**, 95% CI of the difference [+0.6, +2.9] pp, p = 0.003). The Bayesian version answers the question stakeholders actually ask: **99.8% probability the treatment is better**, with negligible expected loss if we're wrong.

### 3 · CUPED: free statistical power from pre-test data

![CUPED](reports/figures/cuped.png)

Adjusting the secondary metric with each user's pre-experiment behaviour ([Deng et al., 2013](https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf)) removes **27% of the variance**. That is like adding ~37% more users at no cost, or finishing the test sooner.

### 4 · Who responds? (with multiple-testing correction)

![Segments](reports/figures/segments.png)

The lift comes from **established learners** (+3.2 pp), who have history to personalise from. New learners show no effect. The device split looks significant at p < 0.05 before correction, but **not after Holm correction**: a typical false lead when slicing results four ways.

➡️ **Recommendation:** ship the personalised nudge to established learners. For new learners, test a different message (e.g. onboarding content) rather than personalisation.

### 5 · Why you must not peek

![Peeking](reports/figures/peeking.png)

In 2,000 simulated A/A tests (no real effect), stopping at the first look with p < 0.05 gives **a 25% false-positive rate after 20 looks**, not 5%. An always-valid **mixture SPRT** ([Johari et al., 2017](https://arxiv.org/abs/1512.04922)) keeps it under 5% however often you check, so teams that want live dashboards can still trust them.

### 6 · Plan before launch

![Power](reports/figures/power_curves.png)

With a 15% baseline, detecting a 10% relative lift needs **9,257 users per arm**. The app turns that into a test duration from daily traffic.

## Run it

```bash
pip install -r requirements.txt
python run_analysis.py     # regenerates reports/ (figures + readout.md)
streamlit run app.py       # sample-size planner + readout for your own CSV
pytest -q                  # checks against scipy references and known values
```

## What's inside

```
src/explab/
├── stats.py      # SRM, z-test, Welch, CUPED, Beta-Binomial, sample size, Holm, mSPRT, peeking sim
├── report.py     # one call → decision + markdown readout
├── simulate.py   # synthetic campaign, with an optional logging bug
└── charts.py
app.py            # Streamlit: plan a test / read out a test (upload CSV)
run_analysis.py   # reproduces every figure and reports/readout.md
tests/            # verified against scipy (chi², Welch) and known reference values
```

The decision logic is deliberately conservative: **SRM → guardrails → primary metric**, in that order.

---
Built by **[Bita Khodadadi](https://github.com/Bitakhodadadi)** · Data Analyst & AI Program Lead · [LinkedIn](https://www.linkedin.com/in/bita-khodadadi-659b722b1/)
