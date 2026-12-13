"""Collect YouTube's mostPopular charts per country as JSON.

Outputs, inside ``out_dir`` (default ``data/youtube``):
    <REGION>_mostpopular.json   {"meta": {...}, "items": [video resources]}
    categories.json             {REGION: {category_id: title}}
    channels.json               {channel_id: raw channel resource}

Video resources include local region and collection-time fields. The chart draws
from YouTube's Trending Music, Movies, and Gaming charts as of July 21, 2025.
Re-running skips regions with saved videos and categories (use --force to redo).
Each API request costs one quota unit, including additional pages and retries.

Usage (from the project root):
    python -m src.youtube_collect --regions BG        # test with one country
    python -m src.youtube_collect                     # all default countries
"""

import argparse
import json
import logging
import os
import time
from collections.abc import Iterator, Sequence
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import requests
from dotenv import load_dotenv

API_BASE = "https://www.googleapis.com/youtube/v3"
VIDEO_PARTS = "snippet,statistics,status"
DEFAULT_REGIONS = ("BG", "RO", "GR", "RS", "TR", "DE", "FR", "ES", "IT", "PL")
DEFAULT_OUT_DIR = Path("data/youtube")

QUOTA_REASONS = {"quotaExceeded", "dailyLimitExceeded"}
RETRY_STATUSES = {429, 500, 502, 503, 504}

log = logging.getLogger(__name__)


class ApiError(RuntimeError):
    """An unsuccessful or invalid response from the YouTube API."""

    def __init__(self, status: int, reason: str, message: str) -> None:
        super().__init__(f"HTTP {status} ({reason}): {message}")
        self.status = status
        self.reason = reason
        self.message = message


class QuotaExceededError(ApiError):
    """Daily quota is used up; the run should stop and be resumed later."""


class YouTubeClient:
    """Reuse an HTTP session for YouTube Data API requests.

    Wait longer after each temporary failure. Stop immediately when the daily
    quota runs out, since retrying before the quota resets would waste time.
    """

    def __init__(self, api_key: str, max_retries: int = 4, pause: float = 0.1) -> None:
        self.max_retries = max_retries
        self.pause = pause
        self.session = requests.Session()
        self.session.headers["X-Goog-Api-Key"] = api_key

    def close(self) -> None:
        self.session.close()

    def get(self, endpoint: str, **params: str | int) -> dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.get(
                    f"{API_BASE}/{endpoint}",
                    params=params,
                    timeout=30,
                    allow_redirects=False,
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt == self.max_retries:
                    raise
                wait = 2 ** attempt
                log.warning("%s: %s, retrying in %ss", endpoint, type(exc).__name__, wait)
                time.sleep(wait)
                continue

            if response.status_code == 200:
                try:
                    payload = response.json()
                except ValueError:
                    payload = None
                if not isinstance(payload, dict):
                    raise ApiError(
                        200, "invalidResponse", f"{endpoint} returned an invalid JSON object"
                    )
                time.sleep(self.pause)
                return payload

            status, reason, message = self._parse_error(response)
            if reason in QUOTA_REASONS:
                raise QuotaExceededError(status, reason, message)

            retryable = status in RETRY_STATUSES or (
                status == 403 and reason == "rateLimitExceeded"
            )
            if retryable and attempt < self.max_retries:
                wait = 2 ** attempt
                log.warning(
                    "%s: HTTP %s (%s), retrying in %ss", endpoint, status, reason, wait
                )
                time.sleep(wait)
                continue
            raise ApiError(status, reason, message)

        raise RuntimeError("unreachable")

    @staticmethod
    def _parse_error(response: requests.Response) -> tuple[int, str, str]:
        try:
            error = response.json()["error"]
            details = error.get("errors") or []
            reason = details[0].get("reason", "unknown") if details else "unknown"
            return response.status_code, str(reason), str(error.get("message", ""))
        except (ValueError, KeyError, TypeError, AttributeError):
            return response.status_code, "unknown", response.reason or "Unexpected response"


def fetch_categories(client: YouTubeClient, region: str) -> dict[str, str]:
    """Map assignable category IDs to English titles for this region."""
    data = client.get("videoCategories", part="snippet", regionCode=region, hl="en")
    return {
        item["id"]: item["snippet"]["title"]
        for item in data.get("items", [])
        if item["snippet"].get("assignable")
    }


def _fetch_chart(client: YouTubeClient, region: str, category_id: str | None) -> list[dict]:
    """Page through one 'most popular' chart (optionally for a single category)."""
    params: dict[str, str | int] = {
        "part": VIDEO_PARTS,
        "chart": "mostPopular",
        "regionCode": region,
        "maxResults": 50,
    }
    if category_id is not None:
        params["videoCategoryId"] = category_id

    items = []
    page_tokens: set[str] = set()
    while True:
        try:
            data = client.get("videos", **params)
        except ApiError as exc:
            # Some categories have no chart. Skip them on the first request only.
            # A later failure would leave the chart incomplete, so raise it.
            if category_id is not None and not page_tokens:
                if exc.reason == "videoChartNotFound":
                    log.debug("%s: no chart for category %s", region, category_id)
                    return []
                if exc.status == 404 and exc.reason == "notFound":
                    log.warning(
                        "%s: skipping category %s after HTTP 404", region, category_id
                    )
                    return []

            log.error(
                "%s: chart request failed for category %s", region, category_id or "ALL"
            )
            raise

        items.extend(data.get("items", []))
        token = data.get("nextPageToken")
        if not token:
            return items

        # A repeated token would send us back to a page we already requested.
        if token in page_tokens:
            raise ApiError(200, "invalidResponse", f"Repeated page token for {region} chart")
        page_tokens.add(token)
        params["pageToken"] = token


def collect_region(client: YouTubeClient, region: str, categories: dict[str, str]) -> list[dict]:
    """Keep the first copy of each video, starting with the overall chart.

    A video can appear in both the overall chart and a category chart. The
    ``_region`` field records where it appeared on the charts. The channel's
    country comes from a separate lookup and may be missing.
    """
    collected_at = datetime.now(UTC).isoformat(timespec="seconds")
    seen: dict[str, dict] = {}

    for category_id in [None, *categories]:
        for item in _fetch_chart(client, region, category_id):
            video_id = item["id"]
            if video_id not in seen:
                seen[video_id] = {**item, "_region": region, "_collected_at": collected_at}
        log.info(
            "%s: %d unique videos after category %s", region, len(seen), category_id or "ALL"
        )
    return list(seen.values())


def _fetch_channel_batches(
    client: YouTubeClient, channel_ids: list[str]
) -> Iterator[dict[str, dict]]:
    batch_size = 50
    for start in range(0, len(channel_ids), batch_size):
        batch = channel_ids[start : start + batch_size]
        data = client.get(
            "channels", part="snippet,statistics", id=",".join(batch), maxResults=batch_size
        )
        yield {item["id"]: item for item in data.get("items", [])}


def fetch_channels(client: YouTubeClient, channel_ids: list[str]) -> dict[str, dict]:
    """Fetch raw channel resources. Their country field may be absent."""
    channels = {}
    for batch in _fetch_channel_batches(client, channel_ids):
        channels.update(batch)
    return channels


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    """Replace the saved JSON only after writing the new file in full."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    )
    temp_path = Path(temp.name)
    try:
        with temp:
            json.dump(obj, temp, ensure_ascii=False, indent=1)
            temp.write("\n")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def _read_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    """Use the default for a missing file and report invalid saved data."""
    try:
        with path.open(encoding="utf-8") as source:
            data = json.load(source)
    except FileNotFoundError:
        return default
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return data


def collect_all(
    regions: Sequence[str] = DEFAULT_REGIONS,
    out_dir: Path = DEFAULT_OUT_DIR,
    force: bool = False,
    with_channels: bool = True,
    api_key: str | None = None,
) -> None:
    """Save each region as it finishes so a rerun can skip completed regions.

    ``force`` refreshes charts and categories for the requested regions.
    The optional channel step fills in missing entries across all saved regions.
    """
    region_codes = [region.strip() for region in regions]
    for region in region_codes:
        if len(region) != 2 or not (region.isascii() and region.isalpha()):
            raise ValueError(f"Invalid region code {region!r}. Expected two ASCII letters.")

    if not api_key:
        load_dotenv()
        api_key = os.environ.get("YOUTUBE_API_KEY")
    if not api_key:
        raise ValueError("YOUTUBE_API_KEY not found. Put it in .env (see .env.example).")

    out_dir = Path(out_dir)
    categories_path = out_dir / "categories.json"
    all_categories = _read_json(categories_path, {})

    with closing(YouTubeClient(api_key)) as client:
        for region in dict.fromkeys(code.upper() for code in region_codes):
            path = out_dir / f"{region}_mostpopular.json"
            if not force and path.exists() and region in all_categories:
                log.info("%s: already collected, skipping (use --force to redo)", region)
                continue

            log.info("%s: collecting charts", region)
            categories = fetch_categories(client, region)
            items = collect_region(client, region, categories)

            meta = {
                "region": region,
                "n_videos": len(items),
                "collected_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "parts": VIDEO_PARTS,
                "n_categories_tried": len(categories),
            }

            if all_categories.get(region) != categories:
                all_categories[region] = categories
                _write_json(categories_path, all_categories)
            _write_json(path, {"meta": meta, "items": items})
            log.info("%s: saved %d videos to %s", region, len(items), path)

        if with_channels:
            _collect_channels(client, out_dir)


def _collect_channels(client: YouTubeClient, out_dir: Path) -> None:
    channels_path = out_dir / "channels.json"
    channels = _read_json(channels_path, {})

    wanted = set()
    for path in out_dir.glob("*_mostpopular.json"):
        for item in _read_json(path, {"items": []})["items"]:
            wanted.add(item["snippet"]["channelId"])

    missing = sorted(wanted - channels.keys())
    log.info(
        "Channels: %d needed, %d already stored", len(wanted), len(wanted) - len(missing)
    )

    for batch in _fetch_channel_batches(client, missing):
        channels.update(batch)
        # Save each batch so a quota limit or interruption keeps earlier results.
        _write_json(channels_path, channels)
    if missing:
        log.info("Saved %d channels to %s", len(channels), channels_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--regions", nargs="+", default=DEFAULT_REGIONS, help="ISO 3166-1 alpha-2 codes"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--force", action="store_true", help="re-collect regions that already exist"
    )
    parser.add_argument("--skip-channels", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        collect_all(
            regions=args.regions,
            out_dir=args.out,
            force=args.force,
            with_channels=not args.skip_channels,
        )
    except QuotaExceededError as exc:
        log.error("Quota exhausted (%s). Re-run after the quota resets to resume.", exc)
        return 1
    except requests.RequestException as exc:
        log.error("YouTube request failed (%s).", type(exc).__name__)
        return 1
    except (ApiError, OSError, ValueError) as exc:
        log.error("Collection failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
