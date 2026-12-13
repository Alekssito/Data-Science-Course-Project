"""Score downloaded thumbnails with an AI-image detector and cache the results.

Reads   <thumbnails_dir>/manifest.csv   from thumbnails.py
Writes  <thumbnails_dir>/scores.csv     scores and their model and image metadata

Re-running reuses scores for matching images, model revision, and crop count.
The score file contains results for the current manifest and scoring settings.
Progress is saved after every chunk.

Smaug returns a score from 0 to 1 for the whole image. Treat it as detector
evidence. Calibration on representative thumbnails is needed to interpret it
as a probability for this dataset.

Usage (from the project root)
    python -m pip install --upgrade "sentence-transformers[image]" pillow huggingface_hub
    python -m src.detect --limit 20          # quick test first
    python -m src.detect                     # everything
    python -m src.detect --crops 1           # everything faster but lower accuracy
"""

import argparse
import csv
import logging
from collections.abc import Callable, Iterable, Sequence
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

DEFAULT_DIR = Path("data/thumbnails")
MODEL_ID = "abacusai/Smaug-AI-Image-Detector"
MODEL_REVISION = "c7c95951e04a87b884a4ad479401b1128c3903bd"
DEFAULT_CROPS = 3
SCORE_COLUMNS = ("video_id", "group", "score", "model")
FIELDS = (*SCORE_COLUMNS, "model_revision", "crops", "image_sha256")

log = logging.getLogger(__name__)

Detector = Callable[..., Sequence[float]]


class ManifestImage(NamedTuple):
    video_id: str
    group: str
    path: Path


def load_detector(model_id: str = MODEL_ID) -> Detector:
    """Load the model and its companion module from one Hugging Face snapshot."""

    from huggingface_hub import snapshot_download

    # Pin the default revision so reruns use the same code and model weights.
    revision = MODEL_REVISION if model_id == MODEL_ID else None
    path = Path(snapshot_download(model_id, revision=revision))

    spec = spec_from_file_location("smaug_image_detect", path / "smaug_image_detect.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Smaug's Python module from {path}.")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SmaugImageDetect.from_pretrained(str(path))


def read_manifest(manifest: Path) -> list[ManifestImage]:
    """Read one row per video and resolve relative paths from the manifest directory.

    Duplicate rows are allowed when they point to the same image and group.
    """
    manifest = Path(manifest)
    base = manifest.parent.resolve()
    images: dict[str, ManifestImage] = {}

    with manifest.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source, strict=True)
        if not {"video_id", "group", "path"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{manifest} must have video_id, group, and path columns.")

        for row in reader:
            video_id, group, path = (
                (row[key] or "").strip() for key in ("video_id", "group", "path")
            )
            if not all((video_id, group, path)):
                raise ValueError(
                    f"{manifest}, line {reader.line_num}: missing video_id, group or path."
                )

            image = ManifestImage(video_id, group, (base / path).resolve())
            if images.setdefault(video_id, image) != image:
                raise ValueError(
                    f"{manifest}, line {reader.line_num}: conflicting rows for {video_id}."
                )
    return list(images.values())


def _checked_score(value: float | str) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid detector score {value!r}.") from exc
    if not 0 <= score <= 1:
        raise ValueError(f"Detector score {score} is outside [0, 1].")
    return score


def read_scores(scores: Path) -> dict[str, dict[str, str]]:
    """Read the last saved row for each video.

    Older CSVs may lack the image hash or model settings. Return empty values
    for missing fields so the cache check can decide whether to reuse the row.
    """
    cached: dict[str, dict[str, str]] = {}
    try:
        source = Path(scores).open(newline="", encoding="utf-8-sig")
    except FileNotFoundError:
        return cached

    with source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames is None:
            return cached
        if not set(SCORE_COLUMNS).issubset(reader.fieldnames):
            raise ValueError(f"{scores} must have video_id, group, score, and model columns.")

        for row in reader:
            if not all(row[column] for column in SCORE_COLUMNS):
                raise ValueError(f"{scores}, line {reader.line_num}: incomplete score row.")
            try:
                _checked_score(row["score"])
            except ValueError as exc:
                raise ValueError(f"{scores}, line {reader.line_num}: {exc}") from exc
            cached[row["video_id"]] = {field: row.get(field) or "" for field in FIELDS}
    return cached


def _write_scores(scores: Path, rows: Iterable[dict[str, str]]) -> None:
    """Replace the checkpoint only after the complete CSV has been written."""
    scores.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=scores.parent, suffix=".tmp", delete=False
    )
    temporary = Path(temp.name)
    try:
        with temp:
            writer = csv.DictWriter(temp, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(scores)
    finally:
        temporary.unlink(missing_ok=True)


def score_manifest(
    manifest: Path,
    scores: Path,
    detector: Detector | None = None,
    model_name: str = MODEL_ID,
    chunk_size: int = 64,
    batch_size: int = 16,
    limit: int | None = None,
    *,
    crops: int = DEFAULT_CROPS,
) -> int:
    """Score images missing from the current cache and return the new score count.

    ``limit`` caps new scores. Save progress after each ``chunk_size`` group
    of images. The detector processes up to ``batch_size`` images at a time.
    """
    if chunk_size < 1 or batch_size < 1:
        raise ValueError("Chunk size and batch size must be at least 1.")
    if crops not in (1, 3):
        raise ValueError("Smaug accepts either 1 or 3 crops.")
    if limit is not None and limit < 0:
        raise ValueError("--limit must be zero or greater.")
    if limit == 0:
        return 0

    scores = Path(scores)
    if Path(manifest).resolve() == scores.resolve():
        raise ValueError("The manifest and score file must be different files.")
    images = read_manifest(manifest)
    previous = read_scores(scores)

    settings = {
        "model": model_name,
        "model_revision": MODEL_REVISION if model_name == MODEL_ID else "",
        "crops": str(crops),
    }

    current: dict[str, dict[str, str]] = {}
    todo: list[tuple[ManifestImage, str]] = []
    for image in images:
        # A video ID can stay the same when its thumbnail changes. Check the file bytes.
        with image.path.open("rb") as source:
            digest = file_digest(source, "sha256").hexdigest()

        cached = previous.get(image.video_id)
        if (
            cached is not None
            and cached["image_sha256"] == digest
            and all(cached[key] == value for key, value in settings.items())
        ):
            current[image.video_id] = {**cached, "group": image.group}
        else:
            todo.append((image, digest))

    todo = todo[:limit]
    log.info("%d matching scores cached, %d images to score", len(current), len(todo))
    if not todo:
        # The manifest may have removed videos or changed their groups.
        if current != previous:
            _write_scores(scores, current.values())
        return 0

    if detector is None:
        log.info("Loading %s", model_name)
        detector = load_detector(model_name)

    processed = 0
    for start in range(0, len(todo), chunk_size):
        chunk = todo[start : start + chunk_size]
        paths = [str(image.path) for image, _ in chunk]
        values = detector(paths, batch_size=batch_size, crops=crops)
        if len(values) != len(chunk):
            raise RuntimeError("Detector returned a different number of scores than images.")

        for (image, digest), value in zip(chunk, values):
            current[image.video_id] = {
                "video_id": image.video_id,
                "group": image.group,
                "score": str(_checked_score(value)),
                "image_sha256": digest,
                **settings,
            }

        _write_scores(scores, current.values())
        processed += len(chunk)
        log.info("Scored %d/%d new images", processed, len(todo))
    return processed


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="maximum number of new scores to compute")
    parser.add_argument("--crops", type=int, choices=(1, 3), default=DEFAULT_CROPS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    try:
        score_manifest(
            args.dir / "manifest.csv",
            args.dir / "scores.csv",
            batch_size=args.batch_size,
            limit=args.limit,
            crops=args.crops,
        )
    except ImportError as exc:
        log.error("Could not load Smaug. Check the dependencies listed in --help. %s", exc)
        return 1
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        log.error("Scoring failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
