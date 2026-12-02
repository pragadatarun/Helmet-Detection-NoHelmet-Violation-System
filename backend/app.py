"""
backend/app.py
CLI & Streamlit Launcher Entrypoint for the Helmet Detection & NoHelmet Violation System.
Launches the active frontend at ../frontend/app.py when executed under Streamlit or CLI.
"""

from pathlib import Path
import subprocess
import sys

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
FRONTEND_APP = PROJECT_ROOT / "frontend" / "app.py"


def main() -> int:
    if not FRONTEND_APP.exists():
        print(f"Frontend app not found at: {FRONTEND_APP}")
        return 1
    cmd = [sys.executable, "-m", "streamlit", "run", str(FRONTEND_APP)]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
