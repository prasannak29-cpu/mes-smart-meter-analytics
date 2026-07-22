COM7020 PoC - MES Smart Meter Energy Analytics
==============================================
Dataset: "Smart Meters in London" (Kaggle: jeanmidev/smart-meters-in-london)
Files needed in ./data/ :
  - daily_dataset/ (folder of block_*.csv)
  - informations_households.csv
  - weather_daily_darksky.csv

Install:  pip install pandas numpy matplotlib seaborn scikit-learn
Run:      python mes_energy_poc.py
Outputs:  ./outputs/  (6 charts + processed_daily_summary.csv)

Results achieved:
  3,510,433 raw records ingested from 112 vendor block files
  Next-day demand forecast: MAE 0.26 kWh, MAPE 2.3%, R^2 0.83
