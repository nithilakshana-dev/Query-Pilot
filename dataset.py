
import csv
import io
from pathlib import Path

import pandas as pd


class CSVValidationError(ValueError):
    """A CSV error whose message is safe to display to the uploader."""


def _validate_rows(stream):
    reader = csv.reader(stream, strict=True)
    width = None
    records = 0
    try:
        for row in reader:
            if not row:  # Blank lines, unlike rows of empty fields, are ignored.
                continue
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise CSVValidationError(
                    f"CSV line {reader.line_num} has {len(row)} fields. "
                    f"Expected {width} fields to match the header."
                )
            else:
                records += 1
    except csv.Error:
        raise CSVValidationError(
            f"Cannot parse CSV near line {reader.line_num}. Check quoting and field size."
        ) from None

    if not records:
        raise CSVValidationError("The CSV needs a header and at least one data row.")
    return records, width


def load_dataset(source):
    """Read a local CSV path or an open binary or text stream without dropping fields."""
    content = source.read() if hasattr(source, "read") else Path(source).read_bytes()
    if isinstance(content, bytes):
        try:
            content = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise CSVValidationError("Save the CSV as UTF-8 and upload it again.") from None
    else:
        content = content.removeprefix("\ufeff")

    if "\x00" in content:
        raise CSVValidationError("The file contains NUL bytes. Upload a UTF-8 text CSV.")

    # Validate and parse the same snapshot, including non-seekable uploads.
    stream = io.StringIO(content, newline="")
    expected_shape = _validate_rows(stream)
    stream.seek(0)
    try:
        df = pd.read_csv(stream, index_col=False)
    except pd.errors.ParserError:
        raise CSVValidationError("Cannot parse the CSV. Check delimiters and quotes.") from None
    except pd.errors.EmptyDataError:
        raise CSVValidationError("The CSV needs a header and at least one data row.") from None

    if df.shape != expected_shape:
        raise CSVValidationError(
            "CSV dimensions changed during parsing. Check blank lines and fields."
        )

    return df


def inspect_dataset(df):
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "data_types": {
            col: str(dtype)
            for col, dtype in df.dtypes.items()
        },
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum())
    }
