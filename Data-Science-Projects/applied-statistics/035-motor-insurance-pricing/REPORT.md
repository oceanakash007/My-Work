# Report · 035 Motor insurance pricing

Portfolio: 31,801 policy-years, 4,937 claims, frequency 0.155, severity $1,887, loss cost $293.

| Model | Gini (95% CI) | A/E |
|---|---|---|
| Freq × sev GLM | 0.082 (0.020–0.145) | 1.02 |
| Tweedie GLM | 0.081 (0.022–0.141) | 1.02 |
| Tweedie LightGBM | 0.070 (0.009–0.129) | 0.89 |
| LightGBM freq × GLM sev | 0.067 (0.003–0.122) | 1.02 |

Conclusion: coarse rating factors → weak signal; GLM as good and better calibrated.
