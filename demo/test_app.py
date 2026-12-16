"""Smoke-test the dashboard without a browser.

Streamlit's AppTest executes app.py the way the server does, so a missing
column, a bad tab name or a dataframe with the wrong width raises here.
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
at.run()

problems = [str(e.value) for e in at.exception]
if problems:
    print("EXCEPTIONS:")
    for problem in problems:
        print(" ", problem)
    sys.exit(1)

print(f"tabs={[t.label for t in at.tabs]}")
print(f"markdown blocks={len(at.markdown)}  captions={len(at.caption)}")
print(f"metrics={[m.label for m in at.metric]}")
print(f"videos={len(at.get('video'))}  dataframes={len(at.dataframe)}")
print(f"warnings={[w.value for w in at.warning]}")
print("dashboard smoke test ok")
