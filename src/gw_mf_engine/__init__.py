"""Matched filtering and coincidences across a network of interferometers."""

from .bank import load_bank
from .search import SearchResult, merge_shards, search
from .shards import ShardResult

__all__ = ["SearchResult", "ShardResult", "load_bank", "merge_shards", "search"]
