# Wine Quality Prediction

Predicts red wine quality (3-8) from 11 chemical measurements using regression.

Author: Sandaru, COHNDDS252F-012

**Data:** UCI Wine Quality (red), 1,599 rows; 240 duplicates dropped, leaving 1,359.
Source: Cortez et al., 2009.

**Run:**
```
pip install -r requirements.txt
python main.py
pytest -q
```

**Results (80/20 split):**
| Model | MAE | R2 |
|---|---|---|
| Baseline (mean) | 0.7049 | -0.0063 |
| Linear regression | 0.5041 | 0.3915 |
| Random forest | 0.4674 | 0.4620 |

The random forest beats the baseline. Limitation: single random split on a small dataset.