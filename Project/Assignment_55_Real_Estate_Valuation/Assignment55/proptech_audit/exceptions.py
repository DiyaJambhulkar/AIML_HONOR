"""Custom exceptions (Unit I requirement)."""


class GeocodeOutOfBoundsError(ValueError):
    """Raised when a latitude/longitude is invalid or outside the service area."""

    def __init__(self, property_id, lat, lon, message="coordinate out of bounds"):
        self.property_id, self.lat, self.lon = property_id, lat, lon
        super().__init__(f"Property {property_id}: ({lat}, {lon}) -> {message}")


class SchemaError(KeyError):
    """Raised when a required column is missing from an input table."""
