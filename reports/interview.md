# Interview preparation
1. Why Brier score? PD calibration matters for expected loss, not just ranking.
2. Why chronological partitions? Reduce look-ahead in feature evaluation; label maturity still matters.
3. What is leakage? Post-origination payments and recoveries are unavailable at application time.
4. Why optimize a threshold? Credit loss and pre-loss margin trade off against volume.
5. What is selection bias? Historical funded borrowers exclude rejected applicants.
6. What would production require? Independent validation, monitoring, security, fair lending,
   documented adverse-action reasons, calibrated horizon-specific PD and cash-flow models.

## Resume draft (after completing and understanding the project)
Developed an educational credit-risk pipeline with chronological validation, calibrated
default estimates, SQL portfolio analytics and a cost-sensitive loan policy simulator.
Add measured results only after running the historical dataset.
