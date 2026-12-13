"""Sample videos per creator-origin group and download their thumbnails.

Inputs
    - raw JSON written by ``youtube_collect.py`` (used only to look up thumbnail URLs)
    - a candidates CSV exported from the notebook with columns: group, video_id

Outputs (inside ``out_dir``, default ``data/thumbnails``)
    manifest.csv                     group, video_id, url, size, path
    <size>/<group>/<video_id>.jpg    images, kept out of Git by default

Only videos with the requested size are eligible. The sample is reproducible for
the same inputs and seed. Manifest paths are relative to the manifest directory.

Usage (from the project root)
    python -m pip install requests Pillow
    python -m src.thumbnails --candidates data/thumbnail_candidates.csv --per-group 200
"""

import argparse
import csv
import json
import logging
import random
import re
import time
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict

import requests
from PIL import Image

DEFAULT_IN_DIR = Path("data/youtube")
DEFAULT_OUT_DIR = Path("data/thumbnails")
DEFAULT_CANDIDATES = Path("data/thumbnail_candidates.csv")
DEFAULT_SIZE = "medium"
THUMBNAIL_DIMENSIONS = {
    "default": (120, 90),
    "medium": (320, 180),
    "high": (480, 360),
    "standard": (640, 480),
    "maxres": (1280, 720),
}
RETRY_STATUSES = {408, 429, 500, 502, 503, 504}
PATH_COMPONENT = re.compile(r"[A-Za-z0-9_-]+")
WINDOWS_RESERVED_NAME = re.compile(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", re.IGNORECASE)

log = logging.getLogger(__name__)


class Thumbnail(TypedDict):
    group: str
    video_id: str
    url: str
    size: str


class DownloadedThumbnail(Thumbnail):
    path: str


def thumbnail_url(item: dict, size: str = DEFAULT_SIZE) -> tuple[str, str] | None:
    """Return the URL and size if the video has the requested thumbnail."""
    snippet = item.get("snippet") or {}
    thumbnails = snippet.get("thumbnails") or {}
    thumbnail = thumbnails.get(size) or {}
    url = thumbnail.get("url")
    if isinstance(url, str) and url.startswith("https://"):
        return url, size
    return None


def load_thumbnail_urls(in_dir: Path, size: str) -> dict[str, tuple[str, str]]:
    """Find one thumbnail URL and its size per video across all saved regions.

    A video can appear in several regions. Keep its first eligible URL in
    filename order so repeated entries give a consistent result.
    """
    urls: dict[str, tuple[str, str]] = {}
    paths = sorted(Path(in_dir).glob("*_mostpopular.json"))
    if not paths:
        raise ValueError(f"No region files matching *_mostpopular.json in {in_dir}.")
    for path in paths:
        try:
            with path.open(encoding="utf-8") as source:
                data = json.load(source)
            for item in data["items"]:
                found = thumbnail_url(item, size)
                if found:
                    urls.setdefault(item["id"], found)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid video metadata in {path}: {exc}") from exc
    return urls


def read_candidates(path: Path) -> dict[str, list[str]]:
    """Read the notebook export into {group: [video ids]}."""
    groups: dict[str, list[str]] = defaultdict(list)
    group_by_video: dict[str, str] = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source, strict=True)
        if not {"group", "video_id"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} must have group and video_id columns.")

        for row in reader:
            group = (row["group"] or "").strip()
            video_id = (row["video_id"] or "").strip()

            # These values become folder and file names, so check both for safe names.
            if not PATH_COMPONENT.fullmatch(group) or WINDOWS_RESERVED_NAME.fullmatch(group):
                raise ValueError(f"{path}, line {reader.line_num}: invalid group {group!r}.")
            if (
                not PATH_COMPONENT.fullmatch(video_id)
                or WINDOWS_RESERVED_NAME.fullmatch(video_id)
            ):
                raise ValueError(
                    f"{path}, line {reader.line_num}: invalid video_id {video_id!r}."
                )

            if group_by_video.setdefault(video_id, group) != group:
                raise ValueError(
                    f"{path}, line {reader.line_num}: {video_id} has multiple groups."
                )
            groups[group].append(video_id)

    if not groups:
        raise ValueError(f"No video candidates in {path}.")
    return groups


def sample_videos(
    candidates_csv: Path, in_dir: Path, per_group: int, seed: int, size: str
) -> list[Thumbnail]:
    """Sample up to ``per_group`` distinct videos with the requested size.

    Sort groups and eligible IDs so the same seed gives the same sample even
    when the candidate CSV rows are reordered.
    """
    if per_group < 1:
        raise ValueError("--per-group must be at least 1.")
    if size not in THUMBNAIL_DIMENSIONS:
        raise ValueError(f"Unsupported thumbnail size {size!r}.")

    groups = read_candidates(candidates_csv)
    urls = load_thumbnail_urls(in_dir, size)
    rng = random.Random(seed)
    rows: list[Thumbnail] = []

    for group, ids in sorted(groups.items()):
        candidates = set(ids)
        pool = sorted(candidates.intersection(urls))
        chosen = rng.sample(pool, min(per_group, len(pool)))

        log.info(
            "%s: sampled %d of %d eligible videos (%d candidates without a %s URL)",
            group,
            len(chosen),
            len(pool),
            len(candidates) - len(pool),
            size,
        )
        for video_id in chosen:
            url, used = urls[video_id]
            rows.append({"group": group, "video_id": video_id, "url": url, "size": used})

    if not rows:
        raise ValueError(f"No candidate videos have a {size} thumbnail in {in_dir}.")
    return rows


@contextmanager
def _temporary_output(path: Path) -> Iterator[Path]:
    """Publish the finished file with a single rename in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _valid_jpeg(source: Path | BytesIO, dimensions: tuple[int, int]) -> bool:
    try:
        with Image.open(source) as image:
            if image.format != "JPEG" or image.size != dimensions:
                return False
            # Decode the pixels too. A damaged file can still have a valid header.
            image.load()
    except (OSError, ValueError, Image.DecompressionBombError):
        return False
    return True


def _download(
    row: Thumbnail, out_dir: Path, session: requests.Session, max_attempts: int = 3
) -> DownloadedThumbnail | None:
    """Reuse a valid local image or download and validate it before saving."""
    relative_path = Path(row["size"], row["group"], f"{row['video_id']}.jpg")
    path = out_dir / relative_path
    dimensions = THUMBNAIL_DIMENSIONS[row["size"]]
    result: DownloadedThumbnail = {**row, "path": relative_path.as_posix()}

    if path.is_file() and _valid_jpeg(path, dimensions):
        return result

    for attempt in range(max_attempts):
        try:
            with session.get(row["url"], timeout=20) as response:
                if response.status_code == 200:
                    if not _valid_jpeg(BytesIO(response.content), dimensions):
                        log.warning(
                            "%s: expected a %s × %s JPEG", row["video_id"], *dimensions
                        )
                        return None

                    with _temporary_output(path) as temporary:
                        temporary.write_bytes(response.content)
                    return result

                failure = f"HTTP {response.status_code}"
                retryable = response.status_code in RETRY_STATUSES
        except requests.RequestException as exc:
            failure = type(exc).__name__
            retryable = isinstance(
                exc,
                (
                    requests.ConnectionError,
                    requests.Timeout,
                    requests.exceptions.ChunkedEncodingError,
                ),
            )

        if not retryable or attempt == max_attempts - 1:
            log.warning("%s: download failed (%s)", row["video_id"], failure)
            break
        time.sleep(2 ** attempt)
    return None


def download_all(
    rows: list[Thumbnail], out_dir: Path, workers: int = 8
) -> list[DownloadedThumbnail]:
    """Download images and return successful rows in sample order."""
    if workers < 1:
        raise ValueError("--workers must be at least 1.")
    if not rows:
        return []

    # Case-insensitive filesystems can map these names to the same output file.
    destinations = {
        (row["size"], row["group"].casefold(), row["video_id"].casefold()) for row in rows
    }
    if len(destinations) != len(rows):
        raise ValueError("Sample contains thumbnail paths that differ only by case or repeat.")

    out_dir = Path(out_dir)

    def download_batch(batch: list[Thumbnail]) -> list[DownloadedThumbnail]:
        downloaded = []
        # Give each batch its own session so it can reuse connections safely.
        with requests.Session() as session:
            for row in batch:
                result = _download(row, out_dir, session)
                if result is not None:
                    downloaded.append(result)
        return downloaded

    batch_size = (len(rows) + workers - 1) // workers
    batches = (rows[start : start + batch_size] for start in range(0, len(rows), batch_size))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        ok = [row for batch in pool.map(download_batch, batches) for row in batch]

    log.info("Available thumbnails (downloaded or cached): %d/%d", len(ok), len(rows))
    return ok


def write_manifest(rows: list[DownloadedThumbnail], out_dir: Path) -> Path:
    """List available thumbnails for scoring, with paths relative to this CSV."""
    path = Path(out_dir) / "manifest.csv"
    with _temporary_output(path) as temporary:
        with temporary.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(
                output, fieldnames=["group", "video_id", "url", "size", "path"]
            )
            writer.writeheader()
            writer.writerows(rows)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--per-group", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", default=DEFAULT_SIZE, choices=THUMBNAIL_DIMENSIONS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    try:
        rows = sample_videos(
            args.candidates, args.in_dir, args.per_group, args.seed, args.size
        )
        ok = download_all(rows, args.out_dir, args.workers)
        if not ok:
            log.error("No thumbnails were available. The manifest was not updated.")
            return 1
        manifest = write_manifest(ok, args.out_dir)
    except (OSError, ValueError, csv.Error) as exc:
        log.error("Thumbnail collection failed: %s", exc)
        return 1

    log.info("Saved manifest to %s", manifest)
    # Keep the usable manifest and report a failed run if the sample is incomplete.
    if len(ok) < len(rows):
        log.error(
            "%d selected thumbnails are missing. Re-run to retry those downloads.",
            len(rows) - len(ok),
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
