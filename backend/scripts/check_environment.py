"""
scripts/check_environment.py
Environment and Dependency Verification Script for the Helmet Detection System.
"""

from pathlib import Path
import os
import sys
import tempfile


def _ensure_ultralytics_cfg() -> None:
    if os.environ.get("YOLO_CONFIG_DIR"):
        return
    appdata = os.environ.get("APPDATA")
    target = Path(appdata) / "Ultralytics" if appdata else None
    try:
        if target is not None:
            target.mkdir(parents=True, exist_ok=True)
            p = target / ".write_check"
            p.write_text("ok", encoding="utf-8")
            p.unlink(missing_ok=True)
            return
    except Exception:
        pass
    fb = Path(tempfile.gettempdir()) / "ultralytics_cfg"
    fb.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(fb)


_ensure_ultralytics_cfg()

GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BLUE = "\033[94m"
RESET = "\033[0m"


def print_status(component: str, status: str, details: str = "") -> None:
    color = {"PASS": GREEN, "FAIL": RED, "MISSING": RED, "NOT TESTED": YELLOW, "INFO": BLUE}.get(status, RESET)
    print(f"[{color}{status:<10}{RESET}] {component:<32} {details}")


def run_checks() -> bool:
    print("=" * 75)
    print(" HELMET DETECTION & VIOLATION SYSTEM: ENVIRONMENT VERIFICATION")
    print("=" * 75)

    backend_dir = Path(__file__).resolve().parent.parent
    project_root = backend_dir.parent
    print_status("Project Root", "INFO", str(project_root))
    print_status("Backend Dir", "INFO", str(backend_dir))

    all_passed = True

    py_ver = sys.version_info
    ver_str = f"{py_ver.major}.{py_ver.minor}.{py_ver.micro}"
    if py_ver.major == 3 and py_ver.minor in (10, 11, 12, 13):
        print_status("Python Runtime", "PASS", f"v{ver_str}")
    else:
        print_status("Python Runtime", "FAIL", f"v{ver_str}")
        all_passed = False

    for mod_name, label in [
        ("cv2", "OpenCV"),
        ("torch", "PyTorch"),
        ("torchvision", "Torchvision"),
        ("ultralytics", "Ultralytics YOLO"),
        ("streamlit", "Streamlit Dashboard"),
        ("pandas", "Pandas"),
        ("numpy", "NumPy"),
        ("yaml", "PyYAML"),
        ("sqlite3", "SQLite3"),
        ("pytest", "Pytest"),
    ]:
        try:
            mod = __import__(mod_name)
            ver = getattr(mod, "__version__", getattr(mod, "sqlite_version", "ok"))
            print_status(label, "PASS", f"v{ver}")
        except ImportError as exc:
            print_status(label, "FAIL", str(exc))
            all_passed = False

    print("\n" + "-" * 75)
    print(" DIRECTORY & MODEL VERIFICATION")
    print("-" * 75)

    for rel in [
        "backend/detection",
        "backend/processing",
        "backend/evidence",
        "backend/database",
        "backend/reports",
        "backend/utils",
        "frontend",
        "models",
        "input_videos",
        "output_videos",
        "evidence",
        "reports",
        "tests",
    ]:
        if (project_root / rel).is_dir():
            print_status(f"Dir: {rel}", "PASS", "Exists")
        else:
            print_status(f"Dir: {rel}", "MISSING", "Directory not found")
            all_passed = False

    for rel, desc, required in [
        ("models/helmet_yolo11n.pt", "Active YOLO11n Helmet/NoHelmet", True),
        ("models/original_models/helmet_detector.pt", "Preserved Original Backup Model", False),
    ]:
        fp = project_root / rel
        if fp.is_file():
            print_status(rel, "PASS", f"{desc} [{fp.stat().st_size / (1024*1024):.2f} MB]")
        elif required:
            print_status(rel, "MISSING", desc)
            all_passed = False
        else:
            print_status(rel, "INFO", f"{desc} (optional missing)")

    print("=" * 75)
    return all_passed


if __name__ == "__main__":
    raise SystemExit(0 if run_checks() else 1)
