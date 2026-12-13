# Is AI in Bulgarian businesses skewed toward media generation?

This data science project asks whether Bulgarian businesses that use AI are especially likely to use it to generate images, video, or audio. The [notebook](project.ipynb) compares Eurostat's 2025 enterprise survey with Bulgaria's 2026 NSI figures. It also examines AI mentions and thumbnails in a separate sample of popular YouTube videos from Bulgarian and other creators.

## Project files

| File | What it does |
| --- | --- |
| [`project.ipynb`](project.ipynb) | Cleans and joins the data, charts the results, calibrates the thumbnail detector against manual labels, and tests the hypotheses. |
| [`src/youtube_collect.py`](src/youtube_collect.py) | Collects regional `mostPopular` charts, video categories, and channel metadata through the YouTube Data API v3. |
| [`src/thumbnails.py`](src/thumbnails.py) | Samples videos by creator-origin group with a fixed seed, downloads their thumbnails, and writes an image manifest. |
| [`src/detect.py`](src/detect.py) | Scores downloaded images using a pinned revision of the [Smaug AI Image Detector](https://huggingface.co/abacusai/Smaug-AI-Image-Detector) and caches the results in `scores.csv`. |
| [`src/labeling.py`](src/labeling.py) | Samples images across detector score bands and saves manual labels from an interactive notebook session. |
| [`src/__init__.py`](src/__init__.py) | Marks `src` as a Python package. |

The repository already includes the **December 9, 2026 YouTube snapshot** in [`data/youtube/`](data/youtube/) for ten chart regions. It also includes the [thumbnail candidates](data/thumbnail_candidates.csv), [image manifest and 2,200 detector scores](data/thumbnails/), and [388 manual labels](data/labels/labels.csv). The enterprise inputs are the [Eurostat exports](data/eurostat/) and [Bulgarian NSI figures](data/nsi/).

## Setup

Install 64-bit Python 3.14.7 and Git LFS. Git LFS downloads the full Eurostat economic-activity CSV. Run these commands from the project root after cloning. [Git LFS installation guide](https://git-lfs.com/)

```bash
git lfs install
git lfs pull
```

Create and activate a virtual environment.

**Windows PowerShell**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS (Apple Silicon) or Linux**

```bash
python3.14 -m venv .venv
source .venv/bin/activate
```

Install the Python dependencies.

```bash
python -m pip install -r requirements.txt
```

## Run the notebook with the included data

You can read the saved results directly in [`project.ipynb`](project.ipynb). To rerun the analysis, open the notebook in JupyterLab, select the kernel from `.venv`, and run the cells in order. Keep `RUN_LABELING = False` to use the saved manual labels. Use the API key and model setup below when collecting and scoring a fresh sample.

```bash
python -m jupyterlab project.ipynb
```

The individual JPEGs are stored locally under `data/thumbnails/medium/` and are excluded from Git. To regenerate Figure 7, download the thumbnails before running the notebook. If an example thumbnail is unavailable, skip the cell that displays Figure 7. The remaining analysis uses the bundled tables.

```bash
python -m src.thumbnails --size medium --per-group 200 --seed 42
```

## Collect a new YouTube snapshot

### Create an API key

1. Create or select a Google Cloud project, open **APIs & Services → Library**, and enable **YouTube Data API v3**. [Google's YouTube API setup guide](https://developers.google.com/youtube/data/guides/authentication)
2. Open **APIs & Services → Credentials → Create credentials → API key**. Create a standard key and restrict it to **YouTube Data API v3**. The collector reads public metadata using the key. [Google Cloud API key guide](https://docs.cloud.google.com/docs/authentication/api-keys)
3. If you have no `.env` file yet, copy [`.env.example`](.env.example) to `.env` in the project root. Set `YOUTUBE_API_KEY` to your own key. Keep `.env` private. Git already ignores it.

### Run the collector

Start with Bulgaria, then run all ten default regions using the same output folder. `--out` keeps the new data separate from the bundled snapshot.

```bash
python -m src.youtube_collect --regions BG --out data/youtube-fresh
python -m src.youtube_collect --out data/youtube-fresh
```

The default regions are `BG`, `RO`, `GR`, `RS`, `TR`, `DE`, `FR`, `ES`, `IT`, and `PL`. The command saves `<REGION>_mostpopular.json` for each region, `categories.json` for category names, and `channels.json` for channel metadata. The charts draw from YouTube's current trending music, movies, and gaming selections, so a new run captures a new snapshot. [YouTube chart documentation](https://developers.google.com/youtube/data/guides/implementation/videos)

Rerun the same command after an interruption or quota reset. The collector skips saved regions and fills in missing channels. Use `--force` to refresh saved charts and categories, or `--skip-channels` for chart and category data only. Keep the channel lookup enabled for the notebook's creator-origin analysis. [YouTube API quota guide](https://developers.google.com/youtube/data/determine_quota_cost)

### Score and label thumbnails from the new snapshot

1. In a copy of the notebook, set `YOUTUBE_DIR` to `Path("data/youtube-fresh")` and run through the creator-origin calculations in **Data & Cleaning → YouTube**. Export fresh candidates before the cell that checks `thumbnail_candidates.csv`.

   ```python
   candidates = youtube_videos[["origin_broad", "video_id"]].rename(columns={"origin_broad": "group"})
   candidates.to_csv(YOUTUBE_DIR / "thumbnail_candidates.csv", index=False)
   ```

2. Download thumbnails and run the detector. The first scoring run downloads the pinned Smaug model from Hugging Face.

   ```bash
   python -m src.thumbnails --in-dir data/youtube-fresh --candidates data/youtube-fresh/thumbnail_candidates.csv --out-dir data/youtube-fresh/thumbnails
   python -m src.detect --dir data/youtube-fresh/thumbnails
   ```

3. In the notebook copy, point `CANDIDATES_PATH`, `THUMB_DIR`, and `LABELS_PATH` at the new files, using a fresh path for the labels. Set `RUN_LABELING = True` to label the new sample. Enter `a` for AI, `n` for no visible AI, `u` for unsure, `z` to undo, or `q` to quit. The loop saves each answer so you can resume. Set `RUN_LABELING = False` when you return to analysis.
