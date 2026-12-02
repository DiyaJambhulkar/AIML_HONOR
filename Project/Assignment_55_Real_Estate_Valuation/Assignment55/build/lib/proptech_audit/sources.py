"""Abstract base class + factory for data sources (Unit I)."""
import json
import os
from abc import ABC, abstractmethod

import pandas as pd


class DataSource(ABC):
    """Abstract base class: every source must implement load()."""

    def __init__(self, path):
        self.path = path

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Return the source as a DataFrame."""

    def describe(self):
        df = self.load()
        return {"source": type(self).__name__, "rows": len(df), "columns": list(df.columns)}


class CsvSource(DataSource):
    def load(self):
        return pd.read_csv(self.path)


class JsonSource(DataSource):
    def load(self):
        with open(self.path, "r", encoding="utf-8") as fh:
            return pd.DataFrame(json.load(fh))


class ParquetSource(DataSource):
    def load(self):
        return pd.read_parquet(self.path)


_REGISTRY = {".csv": CsvSource, ".json": JsonSource, ".parquet": ParquetSource}


def source_factory(path) -> DataSource:
    """Factory: choose the right DataSource class from the file extension."""
    ext = os.path.splitext(str(path))[1].lower()
    if ext not in _REGISTRY:
        raise ValueError(f"unsupported file type: {ext!r} (use {sorted(_REGISTRY)})")
    return _REGISTRY[ext](path)
