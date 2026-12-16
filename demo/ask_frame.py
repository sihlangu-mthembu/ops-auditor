"""Ask the VLM about one saved frame, without running the whole pipeline."""
import argparse
import os
import sys
from pathlib import Path

import cv2
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from auditor import DEFAULT_MODEL, analyse  # noqa: E402

load_dotenv()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("frame")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        sys.exit("GEMINI_API_KEY is not set")

    from google import genai

    frame = cv2.imread(a.frame)
    if frame is None:
        sys.exit(f"could not read {a.frame}")

    client = genai.Client(api_key=key)
    result = analyse(client, a.model, frame)
    print(f"present={result.vehicle_present}  type={result.vehicle_type}")
    print(f"plate={result.plate_text!r}  readable={result.plate_readable}")
    print(f"confidence={result.confidence}  box={result.box_2d}")
    print(f"scene={result.scene}")


if __name__ == "__main__":
    main()
