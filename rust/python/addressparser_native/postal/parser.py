"""Drop-in for pypostal's `postal.parser`.

    # before: from postal.parser import parse_address
    from addressparser_native.postal.parser import parse_address

    parse_address("781 Franklin Ave Crown Heights Brooklyn NY 11216")
    # [('781', 'house_number'), ('franklin ave', 'road'), ...]

Returns (value, label) tuples like libpostal: values lowercased with whitespace collapsed,
labels from libpostal's set (house, house_number, road, unit, suburb, city, state,
postcode, country). `language` and `country` are accepted for compatibility and ignored.
The model is loaded on first use from addressparser_native.default_model_path()
(set ADDRESSPARSER_MODEL, or call addressparser_native.download_model()).
"""

import threading

from .._native import Parser, _missing_model_message, _to_libpostal, default_model_path

__all__ = ["parse_address"]

_local = threading.local()  # Parser keeps per-instance scratch space, so one per thread
_path = None


def _parser():
    p = getattr(_local, "parser", None)
    if p is None:
        path = _path or default_model_path()
        try:
            p = Parser(path)
        except (ValueError, OSError) as e:
            raise RuntimeError(_missing_model_message(path, str(e))) from None
        _local.parser = p
    return p


def set_model_path(path):
    """Use this model file instead of the default location."""
    global _path
    _path = path
    _local.__dict__.clear()


def parse_address(address, language=None, country=None):
    """Parse an address into a list of (value, label) tuples, as pypostal does."""
    if not isinstance(address, str):
        raise TypeError("address must be a str")
    return _to_libpostal(_parser(), address)
