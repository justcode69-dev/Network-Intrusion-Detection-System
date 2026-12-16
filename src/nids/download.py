"""Download the CIC-IDS2017 flow CSVs (zip) and verify the SHA-256 checksum."""

import hashlib
import urllib.request
from pathlib import Path

from nids.config import data_dir, load_config

BLOCK = 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(BLOCK):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, dest: Path, expected_sha256: str) -> Path:
    """Fetch url to dest. Skips if dest is already valid; a bad file is never kept."""
    if dest.exists() and sha256(dest) == expected_sha256:
        print(f"Already downloaded and verified: {dest}")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as f:
        while block := response.read(BLOCK):
            f.write(block)

    actual = sha256(part)
    if actual != expected_sha256:
        part.unlink()
        raise ValueError(f"Checksum mismatch: expected {expected_sha256}, got {actual}")
    part.replace(dest)
    print(f"Saved and verified: {dest} ({dest.stat().st_size / 1e6:.0f} MB)")
    return dest


def main() -> None:
    cfg = load_config()["dataset"]
    download(cfg["url"], data_dir() / "raw" / cfg["filename"], cfg["sha256"])


if __name__ == "__main__":
    main()
