"""Collect blind manual labels for a sample of scored thumbnails.

The sample draws from three detector score bands (low, mid, high). During
labeling, the notebook shows only the image and progress to avoid influencing
the reviewer. Each label records how many scored thumbnails are in its band
so each band can contribute to the overall estimate in proportion to its size.

Each label or undo is saved to ``labels.csv`` so the next session can pick up
where the previous one ended.

Answer keys (press Enter after a key)
    a = AI (any element)   n = not AI   u = unsure
    z = undo               q = quit

Typical notebook use
    from src.labeling import build_sample, label_loop
    sample = build_sample("data/thumbnails/scores.csv", "data/thumbnails/manifest.csv")
    label_loop(sample, "data/labels/labels.csv")
"""

import csv
import random
import warnings
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import pandas as pd

from .detect import read_manifest

# Each band includes its lower bound. Scores of 0.2 and 0.5 start new bands.
STRATA = (("low", 0.0, 0.2), ("mid", 0.2, 0.5), ("high", 0.5, float("inf")))
ANSWERS = {"a": "ai", "n": "not_ai", "u": "unsure"}
LABEL_COLUMNS = ("video_id", "label", "stratum", "stratum_size", "labelled_at")
FIELDS = (*LABEL_COLUMNS, "image_sha256")
SAMPLE_COLUMNS = ("video_id", "abs_path", "stratum", "stratum_size")
PROMPT = "a = AI (any element) | n = not AI | u = unsure | z = undo | q = quit: "


class SampleImage(NamedTuple):
    video_id: str
    abs_path: str
    stratum: str
    stratum_size: int
    image_sha256: str


def _image_digest(path: str) -> str:
    with Path(path).open("rb") as image:
        return file_digest(image, "sha256").hexdigest()


def build_sample(
    scores_csv: str | Path, manifest_csv: str | Path, per_stratum: int = 100, seed: int = 42
) -> pd.DataFrame:
    """Draw up to ``per_stratum`` thumbnails from each score band and mix them.

    Keep the full count of scored images in each band for later weighting.
    Sorting the IDs before sampling gives the same sample if CSV rows are reordered.
    """
    if per_stratum < 1:
        raise ValueError("per_stratum must be at least 1.")

    scores = pd.read_csv(
        scores_csv,
        dtype={"video_id": str, "image_sha256": str},
        keep_default_na=False,
    )
    if not {"video_id", "score"}.issubset(scores.columns):
        raise ValueError(f"{scores_csv} must have video_id and score columns.")
    if scores.empty:
        raise ValueError(f"No thumbnail scores in {scores_csv}.")

    scores["video_id"] = scores["video_id"].str.strip()
    if scores["video_id"].eq("").any() or scores["video_id"].duplicated().any():
        raise ValueError(f"{scores_csv} must have one score per nonempty video ID.")

    scores["score"] = pd.to_numeric(scores["score"], errors="coerce")
    if not scores["score"].between(0, 1).all():
        raise ValueError(
            f"{scores_csv} contains a missing or invalid score. Expected [0, 1]."
        )

    # The score bands assume all scores were produced with the same settings.
    for column in ("model", "model_revision", "crops"):
        if column in scores and scores[column].nunique() > 1:
            raise ValueError(f"{scores_csv} contains multiple values for {column}.")

    manifest = pd.DataFrame(
        [(image.video_id, str(image.path)) for image in read_manifest(manifest_csv)],
        columns=["video_id", "abs_path"],
    )
    df = scores.merge(manifest, on="video_id", how="left", validate="one_to_one")
    if df["abs_path"].isna().any():
        raise ValueError(f"{scores_csv} contains videos absent from {manifest_csv}.")
    if len(df) < len(manifest):
        warnings.warn(
            f"Sampling from {len(df)} of {len(manifest)} manifest images with scores. "
            "Stratum sizes cover only the scored images.",
            stacklevel=2,
        )

    rng = random.Random(seed)
    sample_rows = []
    by_id = df.set_index("video_id")

    for name, low, high in STRATA:
        pool = sorted(
            df.loc[(df["score"] >= low) & (df["score"] < high), "video_id"]
        )
        for video_id in rng.sample(pool, min(per_stratum, len(pool))):
            match = by_id.loc[video_id]
            path = match["abs_path"]
            digest = _image_digest(path)

            # Use the saved hash, when present, to check that the detector scored this file.
            expected = match.get("image_sha256", "")
            if expected and expected != digest:
                raise ValueError(
                    f"Thumbnail for {video_id} changed since scoring. Re-score it first."
                )
            sample_rows.append(SampleImage(video_id, path, name, len(pool), digest))

    sample_rows.sort(key=lambda image: image.video_id)
    rng.shuffle(sample_rows)
    return pd.DataFrame(sample_rows, columns=[*SAMPLE_COLUMNS, "image_sha256"])


def read_labels(path: str | Path) -> list[dict[str, str]]:
    """Read saved labels, allowing older files with no image hash column."""
    try:
        source = Path(path).open(newline="", encoding="utf-8-sig")
    except FileNotFoundError:
        return []

    rows = []
    seen = set()
    with source:
        reader = csv.DictReader(source, strict=True)
        if not set(LABEL_COLUMNS).issubset(reader.fieldnames or []):
            raise ValueError(f"{path} is missing required label columns.")

        for row in reader:
            if not all(row[column] for column in LABEL_COLUMNS):
                raise ValueError(f"{path}, line {reader.line_num}: incomplete label.")
            if row["label"] not in ANSWERS.values() or row["video_id"] in seen:
                raise ValueError(f"{path}, line {reader.line_num}: invalid or duplicate label.")
            seen.add(row["video_id"])
            rows.append({field: row.get(field) or "" for field in FIELDS})
    return rows


def _write_all(path: Path, rows: list[dict[str, str]]) -> None:
    """Save additions and undos by replacing the CSV after it is fully written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, suffix=".tmp", delete=False
    )
    temporary = Path(temp.name)
    try:
        with temp:
            writer = csv.DictWriter(temp, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _show_in_notebook(image_path: str, header: str, width: int = 640) -> None:
    from IPython.display import Image, clear_output, display

    image = Image(filename=image_path, width=width)
    clear_output(wait=True)
    print(header)
    display(image)


def label_loop(
    sample: pd.DataFrame,
    labels_path: str | Path,
    show: Callable[[str, str], None] = _show_in_notebook,
    ask: Callable[[str], str] | None = None,
) -> None:
    """Resume a labeling session and save each answer as it is entered.

    ``show`` and ``ask`` control how the image is displayed and how the
    reviewer enters an answer. The defaults use notebook display and ``input``.
    """
    if not set(SAMPLE_COLUMNS).issubset(sample.columns):
        raise ValueError(
            "Build the sample with build_sample() before starting the label loop."
        )

    items = {item.video_id: item for item in sample.itertuples(index=False)}
    if len(items) != len(sample):
        raise ValueError("The sample contains duplicate video IDs.")
    if not items:
        print("No thumbnails to label.")
        return

    labels_path = Path(labels_path)
    ask = input if ask is None else ask
    rows = read_labels(labels_path)
    done = set()

    # Reuse labels only after checking their score band, band size, and any saved hash.
    for row in rows:
        item = items.get(row["video_id"])
        if item is None:
            continue
        if row["stratum"] != item.stratum or row["stratum_size"] != str(item.stratum_size):
            raise ValueError(
                f"The saved sampling metadata for {item.video_id} differs. "
                "Use a separate labels CSV for this sample."
            )
        if row["image_sha256"] and row["image_sha256"] != _image_digest(item.abs_path):
            raise ValueError(
                f"The image for {item.video_id} changed after labeling. "
                "Use a separate labels CSV for the changed images."
            )
        done.add(item.video_id)

    total = len(items)
    displayed = None
    displayed_digest = ""

    while True:
        item = next(
            (candidate for key, candidate in items.items() if key not in done),
            None,
        )
        if item is None:
            prompt = f"All {total} images are labelled | z = undo | q = finish: "
        else:
            prompt = PROMPT
            if displayed != item.video_id:
                # Check that the file still matches the image chosen for the sample.
                displayed_digest = _image_digest(item.abs_path)
                if getattr(item, "image_sha256", displayed_digest) != displayed_digest:
                    raise ValueError(
                        f"Thumbnail for {item.video_id} changed. Build the sample again."
                    )
                show(item.abs_path, f"{len(done) + 1}/{total}")
                displayed = item.video_id

        try:
            answer = ask(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "q"

        if answer == "q":
            print(f"{len(done)}/{total} thumbnails labelled. Labels file is {labels_path}.")
            return

        if answer == "z":
            # Undo the most recent label in this sample, including from earlier sessions.
            for index in range(len(rows) - 1, -1, -1):
                if rows[index]["video_id"] in done:
                    removed = rows.pop(index)
                    _write_all(labels_path, rows)
                    done.remove(removed["video_id"])
                    displayed = None
                    break
            else:
                print("There are no labels to undo in this sample.")
            continue

        if item is None or answer not in ANSWERS:
            print("Enter one of the keys shown in the prompt.")
            continue

        rows.append(
            {
                "video_id": item.video_id,
                "label": ANSWERS[answer],
                "stratum": item.stratum,
                "stratum_size": str(item.stratum_size),
                "labelled_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "image_sha256": displayed_digest,
            }
        )
        _write_all(labels_path, rows)
        done.add(item.video_id)
