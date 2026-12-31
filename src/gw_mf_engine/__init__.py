"""Matched filtering and coincidences across a network of interferometers."""

from .bank import load_bank
from .search import SearchResult, search

__all__ = ["SearchResult", "load_bank", "search"]
