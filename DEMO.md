# 30-second demo

Say first: "This ranks map cells by past recorded activity. It is not earthquake prediction."

```bash
pip install -r requirements.txt        # once, before the demo
streamlit run app.py
```

1. (10 s) Pick a test month. Red shading is the forecast, blue dots are what was recorded later.
2. (10 s) Set "Cells flagged" to 22 (5% of cells) and compare "Captured in top 22" with
   "Expected from random choice". Switch Method to `persistence last month`.
3. (10 s) Scroll to the metrics table: gradient boosting beats the historical-rate baselines, by a
   small margin. Say why: earthquakes recur where they were recorded before.

Backup without a browser:

```bash
python demo.py --sample                              # synthetic, standard library only
python -m unittest test_pipeline -v                  # leakage and pipeline tests, offline
```
