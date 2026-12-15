import hashlib
import inspect
import os
import sys


def require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(f"{name} is not set (see .env.example)")
    return value


def supports_keyword(fn, name: str) -> bool:
    """Check optional hooks without calling them or swallowing errors from their body."""
    if fn is None:
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def sha256_file(path, chunk=1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as src:
        while block := src.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def timing_stats(samples) -> dict:
    """Shared timing fields for the detector and each camera's post-inference queue."""
    import numpy as np

    if not samples:
        return dict(n=0, p50=None, p95=None, max=None)
    values = np.asarray(samples, dtype=float)
    p50, p95 = np.percentile(values, [50, 95])
    return dict(n=len(values), p50=float(p50), p95=float(p95), max=float(values.max()))
