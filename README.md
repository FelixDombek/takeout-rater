# 🌅 takeout-rater

Local-first photo library explorer, aesthetics scorer, and smart organizer for image folders (such as Google Photos Takeout exports).

Point it at your photo directory (e.g. `Takeout/Google Photos`) and it automatically stores its SQLite library database, thumbnail cache, and exports under `~/.takeout_rater/`. Your original photo folder stays untouched unless you explicitly queue photos for safe removal to the OS Trash.

---

## Screenshots

| 🌅 Browse & Search | 🖼️ Detail & Score Tree |
|:------------------:|:----------------------:|
| [![Browse & Search](docs/screenshots/browse.png)](docs/screenshots/browse.png) | [![Detail & Score Tree](docs/screenshots/detail.png)](docs/screenshots/detail.png) |
| **✨ Smart Albums** | **🌍 Map** |
| [![Smart Albums](docs/screenshots/smart-albums.png)](docs/screenshots/smart-albums.png) | [![Map](docs/screenshots/map.png)](docs/screenshots/map.png) |
| **✈️ Trips & Events** | **🎭 Moods** |
| [![Trips & Events](docs/screenshots/trips.png)](docs/screenshots/trips.png) | [![Moods](docs/screenshots/moods.png)](docs/screenshots/moods.png) |
| **🫧 Clustering** | **⭐ Scoring** |
| [![Clustering](docs/screenshots/clusters.png)](docs/screenshots/clusters.png) | [![Scoring](docs/screenshots/scoring.png)](docs/screenshots/scoring.png) |

---

## Features

- **🌅 Unified Browse & Search** — Virtual-scrolling photo grid and filesystem tree with composable filters (favorites, places, excluded folders, filename regex, multi-metric score sorting, presets) and an integrated lightbox/detail viewer with a collapsible **Score Tree** and "More like this" visual similarity.
- **🔍 Semantic, Text & Caption Search** — Multilingual visual search with **SigLIP 2** or **CLIP ViT-L/14**, in-photo text search via **RapidOCR** + SQLite FTS5, and **Florence-2** auto-captioning.
- **⭐ 15 Pluggable Scorers** — Aesthetic & AI preference models (LAION v2, Aesthetic Predictor V2.5, NIMA, PickScore, HPS v2.1, ImageReward), technical quality (Simple sharpness/brightness/contrast/noise, BRISQUE, CLIP-IQA, MUSIQ/TOPIQ/NIQE via PyIQA), safety (NSFW), style (CafeAI), face quality, personal taste, and semantic outliers — with optional **TensorRT / CUDA** acceleration and automatic idle GPU memory release.
- **📚 Albums & ✨ Smart Albums** — Browse existing folder albums or let SigLIP 2 / CLIP embeddings group visually similar photos into automatically named Smart Albums you can keep, rename, or dismiss.
- **🌍 Map & Offline Place Names** — Interactive world map with a time scrubber (online OpenStreetMap tiles or built-in offline world outline) plus offline reverse geocoding (GeoNames) for country, region, and city filtering.
- **✈️ Trips & Events** — Automatically detects trips away from home and photo bursts from timestamps and GPS, with cover photos, place labels, and a scene-splitting Story view.
- **🎭 Mood Timeline** — Charts how the mood of your library (*happy*, *peaceful*, *cozy*, or your own words) shifts over time from image embeddings, with the most typical photos per mood and period.
- **🫧 Clustering & Best-Of Export** — Group near-duplicate bursts (pHash) or visually similar shots (CLIP) and export the highest-scoring pick from each cluster, optionally organized into folders by category, trip, or place.
- **🙂 Faces & People** — Detect and cluster faces locally (InsightFace + DBSCAN) or import named people from an Immich server.
- **🧠 Semantics** — Explore your library in a 3D UMAP embedding map, manage custom tag terms, and configure 4-mode tag clouds (including WD-EVA02 tagging).
- **⚙️ Background Jobs & Safe Deletion** — Run indexing, rescanning, geocoding, OCR, and captioning in the background, and review queued deletions before sending files to the OS Recycle Bin / Trash.
- **Immich Integration** — Push scores to the companion [Immich add-on](immich-addon/README.md) to filter and sort by quality directly inside Immich.

---

## Quickstart

```bash
git clone https://github.com/FelixDombek/takeout-rater.git
cd takeout-rater

./run          # Linux / macOS (or double-click run.command on macOS)
```

On Windows, run `run.bat` (or `.\run.ps1`).

The launcher creates a local `.venv/`, installs dependencies on first run, starts the local web server, and opens your browser automatically.

**First run:** the browser opens **📁 Setup** (`http://127.0.0.1:8765/setup`). Select your **photos folder** and click **Save & continue** to index your library (databases are stored automatically under `~/.takeout_rater/`). You can return to **📁 Setup** anytime to switch between known libraries, tune GPU/batch performance settings, or quit the server cleanly.

---

## CLI

Install the package locally (`pip install -e .`) to use the `takeout-rater` CLI directly. Commands that operate on a library take `--db-root DIR` for the `takeout-rater/` state directory separately from `PHOTOS_ROOT`:

```bash
# Launch the web UI using saved config (opens Setup if not yet configured)
takeout-rater serve [--host 127.0.0.1] [--port 8765]

# Index a photos directory (builds DB + 512 px thumbnail cache)
takeout-rater index --db-root /path/to/state /path/to/photos

# Launch the web UI directly for a specific library
takeout-rater browse --db-root /path/to/state /path/to/photos [--host 127.0.0.1] [--port 8765]

# Run scorers (or compute perceptual hashes with --phash)
takeout-rater score --db-root /path/to/state /path/to/photos [--scorer aesthetic_v25] [--phash] [--rerun] [--batch-size 256]

# Group near-duplicate photos by perceptual hash
takeout-rater cluster --db-root /path/to/state /path/to/photos [--threshold 10] [--window 200] [--min-size 2]

# Export best-of-cluster photos to a folder
takeout-rater export --db-root /path/to/state /path/to/photos \
    [--scorer aesthetic_v25 --metric aesthetic] [--out ./export] \
    [--folders flat|category|trip|place]
```

Run `takeout-rater --help` or `python -m takeout_rater <command> --help` for full options.

---

## Development

**Requirements:** Python 3.12+

```bash
git clone https://github.com/FelixDombek/takeout-rater.git
cd takeout-rater
pip install -e ".[dev]"
```

Lint, typecheck, and test:

```bash
ruff format --check src/ tests/
ruff check src/ tests/
pyright
pytest
pytest tests/slow
```

---

## Documentation & Contributing

- **Architecture:** [`docs/design.md`](docs/design.md)
- **Helper tools:** [`docs/tools/README.md`](docs/tools/README.md)
- **Immich add-on:** [`immich-addon/README.md`](immich-addon/README.md)
- **Contributing & agent guides:** [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/agents/`](docs/agents/)

---

## License

GPL-3.0-only — see [`LICENSE`](LICENSE).
