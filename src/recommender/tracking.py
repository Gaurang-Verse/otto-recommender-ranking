"""MLflow tracking-URI helpers.

MLflow 3.x refuses the legacy filesystem store (``file:./mlruns``) and requires a database
backend such as ``sqlite:///mlruns/mlflow.db`` (see DECISIONS.md / FAILURES.md). A SQLite URI
needs its parent directory to exist before the database can be created; this module creates it.
For any other URI it does nothing.
"""

from __future__ import annotations

from pathlib import Path

_SQLITE_PREFIX = "sqlite:///"


def ensure_tracking_backend(tracking_uri: str) -> None:
    """For a ``sqlite:///`` URI, create the parent directory of the database file. Else no-op.

    SQLAlchemy reads ``sqlite:///mlruns/mlflow.db`` as the cwd-relative path ``mlruns/mlflow.db``
    (and ``sqlite:////abs/path`` as absolute), so the database path is everything after the
    three-slash prefix.
    """
    if not tracking_uri.startswith(_SQLITE_PREFIX):
        return
    db_path = Path(tracking_uri[len(_SQLITE_PREFIX) :])
    db_path.parent.mkdir(parents=True, exist_ok=True)
