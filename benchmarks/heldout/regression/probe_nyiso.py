"""Verify the two January 2025 NYISO archives. No fitting or parameter search."""
import csv
from datetime import datetime, timedelta
import hashlib
import io
import json
from urllib.request import urlopen
from zipfile import ZipFile


def read_archive(product):
    url = f"https://mis.nyiso.com/public/csv/{product}/20250101{product}_csv.zip"
    with urlopen(url, timeout=30) as response:
        raw = response.read()
    records = {}
    with ZipFile(io.BytesIO(raw)) as archive:
        for entry in archive.infolist():
            day = datetime.strptime(entry.filename, f"%Y%m%d{product}.csv")
            with archive.open(entry) as stream:
                rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
            records[day] = datetime(*entry.date_time), rows
    return records, hashlib.sha256(raw).hexdigest()


def probe():
    forecasts, f_hash = read_archive("isolf")
    actuals, a_hash = read_archive("palIntegrated")
    if forecasts.keys() != actuals.keys() or len(forecasts) != 31:
        raise ValueError("Expected 31 matched daily archives")
    late = []
    errors = []
    for day, (issued, f_rows) in sorted(forecasts.items()):
        modified, a_rows = actuals[day]
        if issued >= day - timedelta(hours=14):
            raise ValueError(f"Forecast missing at 10 AM on the previous day for {day}")
        if modified > day + timedelta(days=2):
            late.append(day.date().isoformat())
        # Restrict each vintage to its first delivery day. January uses EST throughout.
        pred = {}
        for row in f_rows:
            stamp = datetime.strptime(row["Time Stamp"], "%m/%d/%Y %H:%M")
            if stamp.date() == day.date():
                for key, value in row.items():
                    if key not in {"Time Stamp", "NYISO"}:
                        pred[stamp, key.upper()] = float(value)
        obs = {(datetime.strptime(row["Time Stamp"], "%m/%d/%Y %H:%M:%S"), row["Name"]):
               float(row["Integrated Load"]) for row in a_rows if row["Time Zone"] == "EST"}
        if pred.keys() != obs.keys() or len(obs) != 24 * 11 or len(a_rows) != len(obs):
            raise ValueError(f"Unmatched hour or zone on {day}")
        errors.extend(abs(pred[k] - obs[k]) for k in pred)
    return dict(zone_hours=len(errors), operator_mae_mw=sum(errors) / len(errors),
                modified_after_following_day=late, forecast_sha256=f_hash, actual_sha256=a_hash)


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
