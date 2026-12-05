import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture()
def fresh_db(tmp_path, monkeypatch):
    """Every test gets its own empty database."""
    monkeypatch.setenv("SMARTSTUDY_DB", str(tmp_path / "test.db"))
    yield
