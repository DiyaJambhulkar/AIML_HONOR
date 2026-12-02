"""proptech_audit - helper library for Assignment 55 (Multi-Modal Real Estate Valuation)."""
from .exceptions import GeocodeOutOfBoundsError, SchemaError
from .data import generate_dataset, haversine_km
from .sources import DataSource, CsvSource, JsonSource, ParquetSource, source_factory
from .harmonizer import PropertyListing, AmenityData, ListingHarmonizer, write_raw_sources

__version__ = "0.1.0"
__all__ = [
    "GeocodeOutOfBoundsError", "SchemaError", "generate_dataset", "haversine_km",
    "PropertyListing", "AmenityData", "ListingHarmonizer", "write_raw_sources", "DataSource", "CsvSource", "JsonSource",
    "ParquetSource", "source_factory", "__version__",
]
