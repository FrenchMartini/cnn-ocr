"""Table detection and structure extraction."""

from .detection import TableCell, DetectedTable, detect_tables_from_lines

__all__ = ["TableCell", "DetectedTable", "detect_tables_from_lines"]


