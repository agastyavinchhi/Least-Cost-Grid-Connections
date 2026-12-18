import pytest

from src.prepare import parse_voltage


@pytest.mark.parametrize("raw,expected", [
    ("230000;115000", 230000.0),
    ("115000", 115000.0),
    (" 69000 ; 345000 ", 345000.0),
    ("115 kV", 115000.0),
])
def test_parse_voltage_takes_max(raw, expected):
    assert parse_voltage(raw) == expected


@pytest.mark.parametrize("raw", [None, "", "medium", float("nan"), ";"])
def test_missing_voltage_is_none(raw):
    assert parse_voltage(raw) is None


def test_missing_voltage_excluded_by_threshold():
    import pandas as pd
    df = pd.DataFrame({"voltage_raw": ["230000;115000", None, "69000"]})
    df["max_kv"] = df.voltage_raw.map(parse_voltage) / 1000
    kept = df[df.max_kv >= 115]
    assert list(kept.index) == [0]
    assert df.max_kv.isna().sum() == 1
