# Campaign experiment readout

## Scenario A: clean experiment

**Decision:** SHIP: significant improvement on the primary metric with guardrails intact.

- SRM check: counts [11839, 12161], p = 0.038 → ✅ ok
- Primary (conversion): 30.75% → 32.51% (+5.7% relative), 95% CI of difference [+0.58%, +2.94%], p = 0.00339
- Bayesian: P(treatment better) = 99.8%, expected loss if wrong = 0.0003%
- Secondary (mean): +7.7%, p = 0.0031 raw → p = 0.00013 with CUPED (variance −27%)
- Guardrail: 0.91% → 0.89%, p = 0.843

### Segments

| segment              |     n |   control |   treatment |   abs_diff |   ci_low |   ci_high |   p_value |   p_holm |
|:---------------------|------:|----------:|------------:|-----------:|---------:|----------:|----------:|---------:|
| tenure = established | 13096 |    0.3275 |      0.3593 |     0.0318 |   0.0155 |    0.0481 |    0.0001 |   0.0005 |
| tenure = new (<60d)  | 10904 |    0.283  |      0.285  |     0.0019 |  -0.015  |    0.0189 |    0.8217 |   0.8217 |
| device = desktop     |  7189 |    0.3138 |      0.3379 |     0.0241 |   0.0024 |    0.0458 |    0.0293 |   0.088  |
| device = mobile      | 16811 |    0.3049 |      0.3197 |     0.0148 |   0.0008 |    0.0288 |    0.0389 |   0.088  |

## Scenario B: same test, broken treatment logging

**Decision:** STOP: sample ratio mismatch. Fix assignment/logging before reading any metric.

- SRM check: counts [11839, 11247], p = 9.8e-05 → ❌ mismatch
- Primary (conversion): 30.75% → 33.95% (+10.4% relative), 95% CI of difference [+1.99%, +4.40%], p = 2.17e-07
- Bayesian: P(treatment better) = 100.0%, expected loss if wrong = 0.0000%
- Secondary (mean): +15.3%, p = 1.17e-08 raw → p = 0.000866 with CUPED (variance −27%)
- Guardrail: 0.91% → 0.89%, p = 0.853

## Peeking simulation (A/A tests, 5,000 users per arm)

|   looks |   fixed |   peeking |   msprt |
|--------:|--------:|----------:|--------:|
|       1 |  0.04   |    0.04   |  0.0015 |
|       2 |  0.0495 |    0.079  |  0.0025 |
|       5 |  0.047  |    0.1345 |  0.004  |
|      10 |  0.0495 |    0.191  |  0.013  |
|      20 |  0.0505 |    0.255  |  0.0165 |
|      50 |  0.0445 |    0.297  |  0.019  |
