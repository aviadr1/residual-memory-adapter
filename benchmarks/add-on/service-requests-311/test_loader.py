"""Offline checks for the 311 filing loader."""
import gzip
import hashlib
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest

import civic


def _frame(stream, rows):
    columns = civic.STREAMS[stream][2]
    return pd.DataFrame(rows).reindex(columns=columns, fill_value="")


def test_nyc_filings():
    stream = "nyc_hpd"
    day = "2022-01-03"
    created = f"{day} 09:00:00"
    frame = _frame(stream, [
        dict(unique_key="10", created_date=f"{created}.45", closed_date=f"{day} 10:00",
             incident_address=" 9\t Main   st ", incident_zip=" 10001 ", borough="Queens"),
        dict(unique_key="2", created_date=f"{created}.10", closed_date=f"{day} 09:30",
             incident_address="9 main st", incident_zip="10001", borough=" bronx "),
        dict(unique_key="3", created_date=created, closed_date=f"{day} 09:00",
             incident_address="9 MAIN ST", incident_zip="10002", borough="brooklyn"),
        dict(unique_key="4", created_date=created, closed_date=f"{day} 10:00",
             incident_address=" ", borough="MANHATTAN"),
        dict(unique_key="5", created_date=created, closed_date=f"{day} 10:00",
             incident_address=np.nan, borough="Queens"),
        dict(unique_key="6", created_date=f"{day} 09:00:01", closed_date="",
             incident_address="9 main st", incident_zip="10001", borough="Staten Island"),
        dict(unique_key="7", created_date=created, closed_date="2022-02-03",
             incident_address="elsewhere", borough="unassigned"),
    ])
    grouped = civic.group_filings(frame, stream)
    assert grouped["key"].tolist() == ["2", "3", "4", "5", "7", "6"]
    assert grouped["n_rows"].tolist() == [2, 1, 1, 1, 1, 1]
    assert grouped["region"].tolist() == [0, 1, 2, 3, 5, 4]
    assert grouped.loc[0, "created"] == pd.Timestamp(created)
    assert grouped.loc[0, "created_date"] == f"{created}.10"
    assert grouped.loc[0, "receipt"] == pd.Timestamp(f"{day} 10:00")
    assert grouped["y"].tolist() == pytest.approx([1 / 24, 0, 1 / 24, 1 / 24, 30, 30])
    assert grouped["created"].dtype == grouped["receipt"].dtype == np.dtype("datetime64[ns]")


@pytest.mark.parametrize("invalid_close", ["", None, "2022-01-02 23:59:59"])
def test_chicago_open_member_and_duplicate_rows(invalid_close):
    stream = "chicago_sanitation"
    created = "2022-01-03 00:00:00"
    frame = _frame(stream, [
        dict(sr_number="SR-2", street_address="6 W Main", created_date=created,
             closed_date=invalid_close, ward="1", duplicate="true", parent_sr_number="SR-10"),
        dict(sr_number="SR-10", street_address="6  w main", created_date=created,
             closed_date="2022-01-04", ward="50", sr_type="lead"),
        dict(sr_number="SR-1", street_address="7 W Main", created_date=created,
             closed_date="2022-01-03", ward="51", duplicate="true", parent_sr_number="SR-10"),
        dict(sr_number="SR-3", created_date=created, ward="bad"),
        dict(sr_number="SR-4", created_date=created, ward="2.5"),
        dict(sr_number="SR-5", created_date=created, ward="1"),
    ])
    grouped = civic.group_filings(frame, stream)
    assert grouped["key"].tolist() == ["SR-1", "SR-10", "SR-3", "SR-4", "SR-5"]
    assert grouped["n_rows"].tolist() == [1, 2, 1, 1, 1]
    assert grouped["region"].tolist() == [0, 50, 0, 0, 1]
    assert grouped.loc[1, "sr_type"] == "lead"
    assert grouped.loc[1, "receipt"] == pd.Timestamp(created) + pd.Timedelta(days=30)
    assert grouped["y"].tolist() == [0, 30, 30, 30, 30]


def test_nyc_features_and_date_bounds():
    stream = "nyc_dep"
    earliest = dict(unique_key="3", created_date="2021-01-01", complaint_type=" water ",
                    descriptor=" second ", location_type=" roof ", incident_zip="01234",
                    borough="queens", community_board=" Q1", open_data_channel_type=" WEB",
                    latitude="40.1", longitude="bad")
    later = dict(unique_key="2", created_date="2022-01-03 15:00", complaint_type="air",
                 descriptor=None, location_type="ROOF", incident_zip="x", borough="Bronx",
                 open_data_channel_type=" Phone ", latitude="", longitude="-73.2")
    last = dict(unique_key="1", created_date="2025-12-31 23:59:59.999", complaint_type="WATER",
                descriptor="FIRST", incident_zip="12345", borough="QUEENS", community_board="Q1",
                open_data_channel_type="web")
    ignored = [dict(unique_key="0", created_date=date, complaint_type="never") for date in
               ("2020-12-31 23:59:59.999", "2026-01-01", "bad", "")]
    result = civic.prepare(_frame(stream, [last, later, *ignored, earliest]), stream)
    x, bought, receipt, y, quote = result.data
    assert result.feature_names == (
        "complaint_type", "descriptor", "n_rows", "location_type", "incident_zip", "borough",
        "community_board", "open_data_channel_type", "latitude", "longitude", "hour", "weekday", "month",
    )
    assert x.shape == (3, 13)
    assert x.dtype == y.dtype == quote.dtype == np.float64
    np.testing.assert_array_equal(x, [
        [0, 0, 1, 0, 1234, 0, 0, 0, 40.1, -1, 0, 4, 1],
        [1, -1, 1, 0, -1, 1, -1, 1, -1, -73.2, 15, 0, 1],
        [0, 1, 1, -1, 12345, 0, 0, 0, -1, -1, 23, 2, 12],
    ])
    prefix = civic.prepare(_frame(stream, [later, earliest]), stream)
    np.testing.assert_array_equal(prefix.data[0], x[:2])
    assert bought[0] == civic.FIRST and bought[-1] == civic.STOP - pd.Timedelta(seconds=1)
    assert bought.tz is None and bought.is_monotonic_increasing
    assert (receipt - bought == pd.Timedelta(days=30)).all()
    assert np.isnan(quote).all()
    assert result.n_rows == 3 and result.n_regions == 6
    assert result.regions.dtype == np.int64


def test_chicago_features():
    stream = "chicago_sanitation"
    row = dict(sr_number="SR-1", created_date="2022-03-07 19:00", closed_date="2022-03-08",
               sr_type=" Tree debris ", origin="phone", zip_code="60001", ward="1",
               community_area="bad", latitude="41.6", longitude="-87.9", duplicate="true",
               parent_sr_number="SR-0")
    next_row = dict(row, sr_number="SR-2", created_date="2022-03-08", sr_type="TREE DEBRIS",
                    origin=" ", zip_code="", ward="bad", community_area="3", longitude=None)
    result = civic.prepare(_frame(stream, [next_row, row]), stream)
    assert result.feature_names == ("sr_type", "n_rows", "origin", "zip_code", "ward",
                                    "community_area", "latitude", "longitude", "hour", "weekday", "month")
    assert result.data[0].shape == (2, 11)
    np.testing.assert_array_equal(result.data[0], [
        [0, 1, 0, 60001, 1, -1, 41.6, -87.9, 19, 0, 3],
        [0, 1, -1, -1, -1, 3, 41.6, -1, 0, 1, 3],
    ])
    assert result.regions.tolist() == [1, 0]
    assert result.n_rows == 2 and result.n_regions == 51


def test_load_raw_checks_all_months_and_hashes(tmp_path):
    stream = "nyc_hpd"
    folder = tmp_path / stream
    folder.mkdir()
    columns = civic.STREAMS[stream][2]
    raw = (",".join(columns) + "\n" + ",".join(["007", "2021-01-01", "", "NA"] + [""] * 9)
           + "\n").encode()
    month_path = folder / "2021-01.csv.gz"
    manifest_path = folder / "manifest.json"
    manifest_path.write_text(json.dumps({"months": {}}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="2021-01"):
        civic.load_raw(stream, tmp_path)
    entry = {"rows": 1, "sha256": hashlib.sha256(raw).hexdigest()}
    manifest_path.write_text(json.dumps({"months": {"2021-01": entry}}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="2021-01"):
        civic.load_raw(stream, tmp_path)
    month_path.write_bytes(gzip.compress(raw + b"\n"))
    with pytest.raises(ValueError, match="2021-01.*hash mismatch"):
        civic.load_raw(stream, tmp_path)
    months = {month: entry for month, _, _ in civic._windows()}
    for month in months:
        (folder / f"{month}.csv.gz").write_bytes(gzip.compress(raw))
    manifest_path.write_text(json.dumps({"months": months}), encoding="utf-8")
    loaded = civic.load_raw(stream, tmp_path)
    assert loaded.shape == (60, len(columns))
    assert loaded.loc[0, list(columns[:4])].tolist() == ["007", "2021-01-01", "", "NA"]


def test_month_download_retries_row_count_mismatch(monkeypatch):
    stream = "nyc_hpd"
    header = ",".join(civic.STREAMS[stream][2]).encode() + b"\n"
    raw = header + b'1,2025-12-01,,,"line one\nline two",,,,,,,,\n'
    replies = iter([b"count\n1\n", header, b"count\n1\n", raw])
    backoffs = []

    def query(url, sql):
        assert url == civic.NYC_URL
        assert "agency='HPD'" in sql and "created_date < '2026-01-01T00:00:00'" in sql
        if "count(*)" not in sql:
            assert "select unique_key, created_date, closed_date" in sql and sql.endswith("limit 2")
        return next(replies)

    monkeypatch.setattr(civic, "_query", query)
    monkeypatch.setattr(civic.time, "sleep", backoffs.append)
    assert civic._download_month(stream, *list(civic._windows())[-1]) == (raw, 1)
    assert backoffs == [2]


def test_synthetic_delegates_to_arms(monkeypatch):
    options = dict(days=8, per_day=3, n_regions=2, seed=17, first="2020-05-06")
    data = (np.zeros((24, 4)),)
    regions = np.arange(24) % 2

    def synthetic(**kwargs):
        assert kwargs == options
        return data, regions, 2

    monkeypatch.setitem(sys.modules, "arms", types.SimpleNamespace(synthetic=synthetic))
    result = civic.synthetic(**options)
    assert result.name == "synthetic"
    assert result.data is data and result.regions is regions
    assert result.n_regions == 2 and result.n_rows == 24
    assert len(result.feature_names) == 4


def test_synthetic_with_real_arms():
    arms = pytest.importorskip("arms")
    options = dict(seed=2, first="2021-02-01")
    expected_data, expected_regions, expected_n_regions = arms.synthetic(**options)
    result = civic.synthetic(**options)
    assert result.name == "synthetic" and result.n_rows == len(expected_regions)
    assert result.n_regions == expected_n_regions and len(result.feature_names) == 4
    np.testing.assert_array_equal(result.regions, expected_regions)
    for actual, expected in zip(result.data, expected_data):
        np.testing.assert_array_equal(actual, expected)
