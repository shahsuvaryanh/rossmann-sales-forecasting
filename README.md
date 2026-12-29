# Rossmann sales forecasting

How much does data leakage affect a six-week sales forecast? I used a single
decision tree and changed one part of the setup at a time.

The forecast starts after closing on May 8, 2015. It covers May 9 through
June 19 for all 1,115 stores. The last six weeks of available sales are set
aside for a final test.

## Run locally

Download `train.csv` and `store.csv` from [Kaggle](https://www.kaggle.com/competitions/rossmann-store-sales/data)
and put them in `data/` at the root of the repo. I used Python 3.11.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python week1/week1.py
```

## Week 1 results

I measured mean absolute error (MAE) per store per day, including closed days.
The tree uses the opening and promotion schedules, which I assumed were known
on May 8.

| Decision tree setup | MAE | Change |
|---|---:|---:|
| Random split, customer count and rolling mean including the target day | 591.52 | — |
| Split by date | 622.33 | +30.82 |
| Drop the same-day customer count | 755.32 | +132.99 |
| Shift the rolling mean back 42 days | 889.32 | +134.00 |

The random split scores a different set of rows, so the first change is only
a rough comparison. Changes are calculated before rounding.

The tricky part was the rolling mean. Even a one-day shift would use June 18
sales to predict June 19. On May 8 those sales are still six weeks away.
A 42-day shift uses May 2–8 for that prediction.

| Baseline | MAE |
|---|---:|
| Repeat May 8 sales | 2,698.64 |
| Repeat the last week six times | 1,596.62 |
| Use each store's historical average for that weekday | 1,361.08 |

The weekday average was the strongest baseline. The tree reduced its error
by 34.7% on this window, with the advantage of knowing the schedules.
On open days, sales averaged 8,205 with a promotion and 5,907 without one.
