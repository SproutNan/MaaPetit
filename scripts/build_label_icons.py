"""Rebuild the three small offline item label atlases from verified local originals.

Pass one or more cache folders. Each original is named <sha256(URL)>.png
or retains the final filename from its BWIKI URL. No downloads are performed.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]


def read_icon(url: str, digest: str, folders: list[Path]) -> NDArray[np.uint8]:
    if not url.startswith("https://patchwiki.biligame.com/images/xbgd/"):
        raise ValueError(f"Unrecognized source: {url}")
    for name in (sha256(url.encode()).hexdigest() + ".png", Path(urlsplit(url).path).name):
        for folder in folders:
            path = folder / name
            if not path.is_file():
                continue
            source = path.read_bytes()
            if sha256(source).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {url}")
            image = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None or image.ndim != 3 or image.shape[2] != 4:
                raise ValueError(f"Expected a transparent PNG: {url}")
            return cv2.resize(image, (48, 48), interpolation=cv2.INTER_AREA).astype(np.uint8, copy=False)
    raise FileNotFoundError(url)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=ROOT / "resource/data")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "build/item-labels.lock.json").read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    for group in ("plants", "seeds", "crops"):
        names, urls, hashes = zip(*manifest[group], strict=True)
        icons = [read_icon(url, digest, args.folders) for url, digest in zip(urls, hashes, strict=True)]
        np.savez_compressed(
            args.output / f"label_{group}.npz", names=np.asarray(names), icons=np.stack(icons)
        )


if __name__ == "__main__":
    main()
