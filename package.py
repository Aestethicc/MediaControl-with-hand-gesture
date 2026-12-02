"""Build a small distributable zip containing only the project source.

The virtual environment, caches, recorded datasets, and trained models are
excluded, so the archive stays a few megabytes instead of hundreds.

Usage:
    python package.py
"""

import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DIST_DIR = BASE_DIR / "dist"
OUTPUT = DIST_DIR / "uas-ai.zip"

INCLUDE_FILES = ["README.md", "requirements.txt", ".gitignore", "package.sh"]
INCLUDE_DIRS = ["models", "notebooks", "dataset"]

EXCLUDE_DIR_NAMES = {".venv", "venv", "__pycache__", "dist", ".git"}
EXCLUDE_SUFFIXES = {".pyc", ".csv", ".joblib"}
EXCLUDE_NAMES = {".DS_Store"}


def iter_files():
    for name in INCLUDE_FILES:
        path = BASE_DIR / name
        if path.exists():
            yield path

    for path in sorted(BASE_DIR.glob("*.py")):
        yield path

    for name in INCLUDE_DIRS:
        root = BASE_DIR / name
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_dir():
                continue
            if any(part in EXCLUDE_DIR_NAMES for part in path.parts):
                continue
            if path.suffix in EXCLUDE_SUFFIXES or path.name in EXCLUDE_NAMES:
                continue
            yield path


def main():
    DIST_DIR.mkdir(exist_ok=True)
    files = list(dict.fromkeys(iter_files()))

    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in files:
            zf.write(path, path.relative_to(BASE_DIR).as_posix())

    size_mb = OUTPUT.stat().st_size / 1e6
    print(f"Created {OUTPUT} ({size_mb:.2f} MB, {len(files)} files)")


if __name__ == "__main__":
    main()
