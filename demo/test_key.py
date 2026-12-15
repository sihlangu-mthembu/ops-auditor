"""Verify the API key works and find a usable model name."""
import os
import sys

from dotenv import load_dotenv
from google import genai

load_dotenv()
key = os.environ.get("GEMINI_API_KEY", "")
print("key prefix:", key[:6], "| length:", len(key))

client = genai.Client(api_key=key)

candidates = [
    os.environ.get("GEMINI_MODEL", ""),
    "gemini-3.5-flash-lite",
    "gemini-3-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]
seen = set()
ok = False

for model in [m for m in candidates if m and not (m in seen or seen.add(m))]:
    try:
        r = client.models.generate_content(
            model=model, contents="Reply with the single word: ok"
        )
        print(f"OK   {model:26} -> {r.text.strip()[:40]}")
        ok = True
        break
    except Exception as exc:
        print(f"FAIL {model:26} {type(exc).__name__}: {str(exc)[:160]}")

if not ok:
    print("\n-- listing available models --")
    try:
        for m in client.models.list():
            print("  ", m.name)
    except Exception as exc:
        print("could not list models:", type(exc).__name__, str(exc)[:200])

sys.exit(0 if ok else 1)
