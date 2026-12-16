"""Fast multilingual address parser (Rust core).

    from addressparser_native import Parser
    parser = Parser("model.bin")
    parser.parse_dict("10 Downing Street, London SW1A 2AA")

For code written against pypostal, `addressparser_native.postal.parser.parse_address`
has the same signature and return format.
"""

import os
import urllib.request

from ._native import Parser, default_model_path, normalize

__all__ = ["Parser", "default_model_path", "download_model", "normalize", "MODEL_URL"]

MODEL_URL = "https://openaddresses.github.io/extracter/model.bin"


def download_model(path=None, url=MODEL_URL):
    """Download the model to `path` (default: default_model_path()) and return the path."""
    path = path or default_model_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(tmp, path)
    return path
