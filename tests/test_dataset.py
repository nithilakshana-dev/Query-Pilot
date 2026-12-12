from io import BytesIO, StringIO
from pathlib import Path

import pytest

from dataset import CSVValidationError, load_dataset


def test_sample_path():
    df = load_dataset(Path(__file__).resolve().parents[1] / "data" / "sales.csv")
    assert df.shape == (10, 7)
    assert df["Revenue"].sum() == 325900


def test_valid_text_stream():
    df = load_dataset(StringIO("a,b\n1,2\n3,4"))
    assert df.to_dict("list") == {"a": [1, 3], "b": [2, 4]}
    assert df.index.tolist() == [0, 1]


@pytest.mark.parametrize("value", ["one,two", "one\ntwo", 'one "two"'])
def test_quoted_fields_and_bom(value):
    escaped = value.replace('"', '""')
    data = f'name,id\r\n"{escaped}",1\r\n'.encode("utf-8-sig")
    df = load_dataset(BytesIO(data))
    assert df.to_dict("records") == [{"name": value, "id": 1}]


def test_missing_fields_with_delimiters():
    df = load_dataset(BytesIO(b"a,b\n1,\n\n,2\n,\n"))
    assert df.isna().values.tolist() == [[False, True], [True, False], [True, True]]


@pytest.mark.parametrize("data, reason", [
    (b"", "header"),
    (b"\n\r\n", "header"),
    (b"a,b\n", "header"),
    (b"a,b\n1,2,3", "fields"),
    (b"a,b\n1,2,3\n4,5,6", "fields"),
    (b"a,b\n1,2\n3", "fields"),
    (b"a,b\n1,2\n3,4,5", "fields"),
    (b'a,b\n"1,2', "quoting"),
    (b'a,b\n"1"x,2', "quoting"),
    (b"a,b\n1,\x00bad", "NUL"),
    (b"a,\x00b\n1,2", "NUL"),
    (b"a,b\n1,\xff", "UTF-8"),
])
def test_invalid_csv(data, reason):
    with pytest.raises(CSVValidationError, match=reason):
        load_dataset(BytesIO(data))
