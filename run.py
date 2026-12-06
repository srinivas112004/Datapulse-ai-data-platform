"""Convenience launcher for DataPulse AI Streamlit application."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Launch the DataPulse AI Streamlit dashboard."""
    project_root = Path(__file__).resolve().parent
    app_entry = project_root / "app" / "streamlit_app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_entry)]
    raise SystemExit(subprocess.call(cmd, cwd=str(project_root)))


if __name__ == "__main__":
    main()
