"""Utilities for loading CSV, Excel, or SQL data into pandas DataFrames."""

from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine
from typing import Union


def load_file(file_path: Union[str, Path]) -> pd.DataFrame:
    """Load a local CSV or Excel file.

    Parameters
    ----------
    file_path: str or Path
        Path to the dataset file.

    Returns
    -------
    pandas.DataFrame
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(str(path))

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xls", ".xlsx"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file extension: {suffix}")


def load_sql(query: str, conn_str: str) -> pd.DataFrame:
    """Execute a SQL query and return a DataFrame.

    Parameters
    ----------
    query: str
        SQL statement (SELECT …).
    conn_str: str
        SQLAlchemy connection string.
    """
    engine = create_engine(conn_str)
    with engine.connect() as conn:
        return pd.read_sql(query, conn)

