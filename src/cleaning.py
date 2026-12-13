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