"""OTTO two-stage recommender and ranking system."""

import os

# Opt-in thread cap only: OTTO_OMP_THREADS=<n> also sets OMP_NUM_THREADS (if unset). This must
# happen before numpy/lightgbm/faiss are imported. With no OTTO_OMP_THREADS nothing is changed.
_cap = os.environ.get("OTTO_OMP_THREADS")
if _cap:
    os.environ.setdefault("OMP_NUM_THREADS", _cap)

__version__ = "0.1.0"
