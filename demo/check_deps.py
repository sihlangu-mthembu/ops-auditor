"""Dependency + smoke check for the ops-auditor demo."""
import importlib
import sys

OK = True
for name in ["cv2", "numpy", "pandas", "pydantic", "streamlit", "google.genai", "dotenv"]:
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", "")
        print(f"OK   {name:14} {ver}")
    except Exception as exc:
        OK = False
        print(f"FAIL {name:14} {type(exc).__name__}: {exc}")

print("\npython", sys.version.split()[0])
sys.exit(0 if OK else 1)
