-- SQLite: artifacts/creditguard.db
SELECT term, COUNT(*) AS loans, AVG(target) AS observed_default_rate,
       AVG(pd) AS mean_pd, SUM(loan_amnt) AS exposure,
       SUM(pd * loan_amnt * 0.45) AS expected_loss
FROM loans GROUP BY term;
SELECT CASE WHEN fico < 680 THEN 'Below 680'
            WHEN fico < 720 THEN '680-719' ELSE '720+' END AS fico_band,
       COUNT(*) AS loans, AVG(target) AS default_rate
FROM loans GROUP BY 1;
