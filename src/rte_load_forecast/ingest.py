from pathlib import Path

import pandas as pd
import requests

RAW_PATH = Path("data/raw/eco2mix_meteo_snapshot.csv")


def fetch_rte_eco2mix(max_records: int = 4500) -> pd.DataFrame:
    """Fetch recent RTE éCO2mix national real-time records using pagination."""
    url = (
        "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
        "eco2mix-national-tr/records"
    )
    all_records = []
    batch_size = 100
    for offset in range(0, max_records, batch_size):
        params = {
            "select": "date_heure,consommation,prevision_j1,prevision_j",
            "where": "consommation IS NOT NULL",
            "order_by": "date_heure DESC",
            "limit": batch_size,
            "offset": offset,
        }
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        batch = resp.json().get("results", [])
        if not batch:
            break
        all_records.extend(batch)

    df = pd.DataFrame(all_records)
    df["date_heure"] = (
        pd.to_datetime(df["date_heure"], utc=True)
        .dt.tz_convert("Europe/Paris")
        .dt.floor("h")
    )
    hourly = (
        df.groupby("date_heure", as_index=False)[
            ["consommation", "prevision_j1", "prevision_j"]
        ]
        .mean()
        .sort_values("date_heure")
    )
    return hourly


def fetch_open_meteo(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch hourly weather data for France (Paris reference) from Open-Meteo."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": 48.8566,
        "longitude": 2.3522,
        "hourly": (
            "temperature_2m,wind_speed_100m,shortwave_radiation,"
            "cloud_cover,relative_humidity_2m"
        ),
        "timezone": "Europe/Paris",
        "start_date": start_date,
        "end_date": end_date,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    df = pd.DataFrame(hourly).rename(columns={"time": "date_heure"})
    df["date_heure"] = pd.to_datetime(df["date_heure"]).dt.tz_localize(
        "Europe/Paris", ambiguous="NaT", nonexistent="shift_forward"
    )
    return df.dropna(subset=["date_heure"])


def fetch_french_holidays(year: int) -> set[str]:
    """Fetch official French public holidays for a given year."""
    url = f"https://calendrier.api.gouv.fr/jours-feries/metropole/{year}.json"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    return set(resp.json().keys())


def build_snapshot(output_path: Path = RAW_PATH, max_records: int = 4500) -> Path:
    rte_df = fetch_rte_eco2mix(max_records=max_records)
    start_date = rte_df["date_heure"].min().strftime("%Y-%m-%d")
    end_date = rte_df["date_heure"].max().strftime("%Y-%m-%d")

    meteo_df = fetch_open_meteo(start_date=start_date, end_date=end_date)
    years = rte_df["date_heure"].dt.year.unique()
    holidays = set()
    for y in years:
        holidays.update(fetch_french_holidays(int(y)))

    merged = pd.merge(rte_df, meteo_df, on="date_heure", how="inner")
    merged["is_holiday"] = (
        merged["date_heure"]
        .dt.strftime("%Y-%m-%d")
        .isin(holidays)
        .astype(int)
        .astype(str)
    )
    merged["day_of_week"] = merged["date_heure"].dt.day_of_week.astype(str)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    print(f"Saved {len(merged)} hourly rows to {output_path}")
    return output_path


if __name__ == "__main__":
    build_snapshot()
