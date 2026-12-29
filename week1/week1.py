"""Forecast daily Rossmann sales for all stores, once at the end of May 8."""
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error as mae
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

DATA = Path(__file__).resolve().parents[1] / "data"
CUTOFF = pd.Timestamp("2015-05-08")
HORIZON = 42
END = CUTOFF + pd.Timedelta(days=HORIZON)


def tree_error(fit, test, features):
    tree = DecisionTreeRegressor(max_depth=12, min_samples_leaf=30, random_state=42)
    tree.fit(fit[features], fit.Sales)
    return mae(test.Sales, tree.predict(test[features]))


def main():
    # Reserve the last six weeks for the final test.
    columns = ["Store", "Date", "Sales", "Customers", "DayOfWeek", "Promo", "Open"]
    daily = pd.read_csv(DATA / "train.csv", usecols=columns, parse_dates=["Date"])
    daily = daily[daily.Date <= END].copy()
    stores = pd.read_csv(DATA / "store.csv")
    history = daily[daily.Date <= CUTOFF].merge(stores, on="Store", validate="many_to_one")
    assert not daily.duplicated(["Store", "Date"]).any()
    assert len(history) == (daily.Date <= CUTOFF).sum()

    print(f"Training through {CUTOFF.date()} | Forecast {(CUTOFF + pd.Timedelta(days=1)).date()} to {END.date()}")
    print(f"{len(history):,} training rows across {history.Store.nunique()} stores")
    print("Stores missing CompetitionDistance:", stores.CompetitionDistance.isna().sum())
    print(history.groupby("Open").Sales.agg(["size", "mean", "max"]).round(1))
    trading = history[history.Open == 1].copy()
    trading["Month"] = trading.Date.dt.month
    for field in ["DayOfWeek", "Month", "StoreType", "Promo"]:
        print("\nOpen days grouped by", field)
        print(trading.groupby(field).Sales.agg(["size", "mean"]).round(1))

    # Some stores have gaps. Shift by calendar days, not recorded sales rows.
    sales = daily.pivot(index="Date", columns="Store", values="Sales").asfreq("D")
    weekly = sales.rolling(7).mean()
    keys = pd.MultiIndex.from_frame(daily[["Date", "Store"]])
    # The first window ends on the target day. The second ends 42 days earlier.
    daily["IncludingToday"] = weekly.stack().reindex(keys).to_numpy()
    daily["WeekEnding42DaysAgo"] = weekly.shift(HORIZON).stack().reindex(keys).to_numpy()
    # -1 marks unavailable history, distinct from a real zero-sales day.
    for field in ["IncludingToday", "WeekEnding42DaysAgo"]:
        daily[field] = daily[field].fillna(-1)

    train = daily[daily.Date <= CUTOFF]
    valid = daily[daily.Date > CUTOFF]
    assert len(valid) == HORIZON * len(stores)
    random_train, random_valid = train_test_split(daily, test_size=len(valid), random_state=42)



    # Assume opening and promotion schedules are known when forecasting.
    base = ["Store", "DayOfWeek", "Open", "Promo"]
    leaky = base + ["Customers", "IncludingToday"]
    errors = {
        "Random split, all leaks": tree_error(random_train, random_valid, leaky),
        "Use chronological split": tree_error(train, valid, leaky),
        "Remove Customers": tree_error(train, valid, base + ["IncludingToday"]),
        "Shift weekly mean 42 days": tree_error(train, valid, base + ["WeekEnding42DaysAgo"]),
    }
    results = pd.Series(errors, name="MAE").to_frame()
    results["Change in MAE"] = results.MAE.diff()
    print("\nLower MAE is better. The random split scores different rows.")
    print(results.round(2).to_string(na_rep="-"))

    last = valid.Store.map(sales.loc[CUTOFF])
    # Repeat May 2–8 six times, matching the weekday within each store.
    last_week = train[train.Date > CUTOFF - pd.Timedelta(days=7)]
    weekday_keys = pd.MultiIndex.from_frame(valid[["Store", "DayOfWeek"]])
    seasonal = last_week.set_index(["Store", "DayOfWeek"]).Sales.reindex(weekday_keys)
    averages = train.groupby(["Store", "DayOfWeek"]).Sales.mean()
    weekday_mean = averages.reindex(weekday_keys)

    print("\nBaselines on the same 42 days (MAE)")
    print("Last value:", round(mae(valid.Sales, last), 2))
    print("Same weekday last week:", round(mae(valid.Sales, seasonal), 2))
    print("Store weekday mean:", round(mae(valid.Sales, weekday_mean), 2))


if __name__ == "__main__":
    main()
