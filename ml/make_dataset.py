"""Creates the SYNTHETIC training dataset  ->  dataset/study_priority_data.csv

IMPORTANT (be honest in your report/viva):
  * No real student data was available, so the data is synthetic.
  * The label ("High/Medium/Low") is produced from a documented scoring rule plus
    random noise. The ML model therefore learns to approximate that rule.
    Its accuracy shows the ML pipeline works; it is NOT proof of real-world accuracy.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(42)  # fixed seed -> reproducible
N = 3000

difficulty = rng.integers(1, 6, N)                              # 1 (easy) .. 5 (hard)
days_remaining = rng.integers(1, 31, N)                         # days until the exam
quiz_score = np.clip(rng.normal(60, 18, N), 0, 100).round(1)    # previous quiz %
completion = np.clip(rng.beta(2, 2.5, N) * 100, 0, 100).round(1)  # topic completion %
importance = rng.integers(1, 6, N)                              # 1 .. 5

# ---- Labelling rule (documented) ----
urgency = 1 - (days_remaining - 1) / 29                         # 1 = exam very soon, 0 = far away
score = (
    0.30 * urgency
    + 0.22 * (difficulty - 1) / 4
    + 0.20 * (1 - quiz_score / 100)
    + 0.18 * (1 - completion / 100)
    + 0.10 * (importance - 1) / 4
    + rng.normal(0, 0.06, N)                                    # noise: real life is not a perfect formula
)
priority = np.where(score >= 0.58, "High", np.where(score >= 0.40, "Medium", "Low"))

df = pd.DataFrame({
    "difficulty": difficulty, "days_remaining": days_remaining, "quiz_score": quiz_score,
    "completion": completion, "importance": importance, "priority": priority,
})

# Simulate missing values (2%) AFTER labelling, so the model pipeline must handle them
for col in ["quiz_score", "completion"]:
    df.loc[rng.random(N) < 0.02, col] = np.nan

out = ROOT / "dataset" / "study_priority_data.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"Saved {len(df)} rows to {out}")
print(df["priority"].value_counts())
