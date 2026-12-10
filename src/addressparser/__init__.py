"""Small multilingual address parser trained on OpenAddresses data."""

from .labels import LABELS
from .parser import AddressParser

__all__ = ["AddressParser", "LABELS"]
