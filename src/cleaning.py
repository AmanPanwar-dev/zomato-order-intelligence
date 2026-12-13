import pandas as pd


def count_row(df, name):
    """Count rows and empty cells, for the report."""
    cols = ["distance_km", "prep_time_min", "rider_load", "weather"]
    return (name, len(df), int(df[cols].isna().sum().sum()))


def clean_orders(df, log=None):
    log = [] if log is None else log
    log.append(count_row(df, "raw"))

    # 1. remove exact duplicate rows
    df = df.drop_duplicates(keep="first").copy()
    log.append(count_row(df, "step 1: duplicates"))

    # 2. tidy up text
    city = df["city"].str.strip().str.title()
    df["city"] = city.replace("Bangalore", "Bengaluru")
    df["weather"] = df["weather"].str.strip().mask(df["weather"].str.strip() == "NA")
    log.append(count_row(df, "step 2: text"))

    # 3. fix data types
    value = df["order_value_inr"].astype(str)
    value = value.str.replace("INR", "").str.replace(",", "").str.strip()
    df["order_value_inr"] = value.astype(float)
    year_first = pd.to_datetime(df["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce")
    day_first = pd.to_datetime(df["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce")
    df["order_ts"] = year_first.fillna(day_first)
    log.append(count_row(df, "step 3: types"))

    # 4. remove impossible rows (empty distances are kept)
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df[~bad].copy()
    log.append(count_row(df, "step 4: impossible"))
    return df

def flag_outliers(train, test):
    """Mark unusual order values using limits learned from train only."""
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    train, test = train.copy(), test.copy()
    for part in (train, test):
        outside = (part["order_value_inr"] < low) | (part["order_value_inr"] > high)
        part["is_value_outlier"] = outside.astype(int)
    return train, test


def impute_train_test(train, test):
    """Fill blanks using values learned from train only."""
    fill = train[["distance_km", "prep_time_min", "rider_load"]].median().to_dict()
    fill["weather"] = train["weather"].mode()[0]
    train, test = train.fillna(fill), test.fillna(fill)
    assert train.isna().sum().sum() == 0
    assert test.isna().sum().sum() == 0
    return train, test