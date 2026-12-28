"""Streamlit Community Cloud entry point.

The real application lives in ``app/app.py``. This thin shim exists so the
deployment platform's default main-file path (``app.py`` at the repository
root) resolves correctly, and so ``streamlit run app.py`` works too.

``runpy.run_path`` executes the real script with ``__file__`` pointing at
``app/app.py``, which lets the project-root detection in the dashboard
resolve ``data/``, ``models/`` and ``reports/`` from either layout.
"""

from __future__ import annotations

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "app" / "app.py"),
               run_name="__main__")
