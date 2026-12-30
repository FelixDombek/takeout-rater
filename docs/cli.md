# CLI Reference

Install the package locally (`pip install -e .`) to use the `takeout-rater` CLI directly (or invoke it via `python -m takeout_rater`).

Commands that operate on a library take `--db-root DIR` for the `takeout-rater/` state directory (SQLite database, thumbnail cache, exports) separately from `PHOTOS_ROOT`.

```bash
# Launch the web UI using saved config (opens Setup if not yet configured)
takeout-rater serve [--host 127.0.0.1] [--port 8765]

# Index a photos directory (builds DB + 512 px thumbnail cache)
takeout-rater index --db-root /path/to/state /path/to/photos

# Launch the web UI directly for a specific library
takeout-rater browse --db-root /path/to/state /path/to/photos [--host 127.0.0.1] [--port 8765]

# Run scorers (or compute perceptual hashes with --phash)
takeout-rater score --db-root /path/to/state /path/to/photos \
    [--scorer aesthetic_v25] [--phash] [--rerun] [--batch-size 256]

# Group near-duplicate photos by perceptual hash
takeout-rater cluster --db-root /path/to/state /path/to/photos \
    [--threshold 10] [--window 200] [--min-size 2]

# Export best-of-cluster photos to a folder
takeout-rater export --db-root /path/to/state /path/to/photos \
    [--scorer aesthetic_v25 --metric aesthetic] [--out ./export] \
    [--folders flat|category|trip|place]
```

Run `takeout-rater --help` or `takeout-rater <command> --help` for full options.
