"""CLI entry-point for takeout-rater.

Run ``python -m takeout_rater --help`` or ``takeout-rater --help``
(after installing the package) to see available commands.

Sub-commands:
- ``index``   – scan a Takeout directory and build the library DB + thumbnail cache
- ``score``   – run scorer(s) over indexed assets
- ``browse``  – launch the local web UI
- ``export``  – copy selected assets to an export folder  *(Iteration 3)*
"""

from __future__ import annotations

import argparse
import contextlib
import os
import socket
import sys
from pathlib import Path
from typing import Any

# Exit code returned by `serve` when the on-disk database was built by an
# incompatible schema version.  The launcher script checks this code and
# offers to delete the stale database before restarting.
# NOTE: keep in sync with _EXIT_SCHEMA_MISMATCH in scripts/launcher.py.
_EXIT_SCHEMA_MISMATCH: int = 3


def _find_free_port(host: str, start_port: int, max_tries: int = 16) -> int:
    """Return the first free TCP port starting from *start_port*.

    Tries up to *max_tries* consecutive ports and raises :exc:`OSError` if
    none are available.
    """
    for offset in range(max_tries):
        port = start_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise OSError(
        f"Could not find a free port in the range "
        f"{start_port}–{start_port + max_tries - 1} on {host!r}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="takeout-rater",
        description=(
            "Aesthetics scoring orchestrator for photo folders.\n\n"
            "Point it at the directory that directly contains your album sub-folders\n"
            "(e.g. the 'Google Photos' directory from a Takeout export, or any\n"
            "arbitrary folder of albums) and it will build a 'takeout-rater/' state\n"
            "directory with the library DB, thumbnail cache, and exports.\n\n"
            "Pass --db-root to choose where that state directory is stored."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 0.1.0",
    )

    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    def _add_db_root(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--db-root",
            metavar="DIR",
            required=True,
            help=(
                "Directory where the takeout-rater/ state folder (DB, thumbnails) is stored. "
                "This is separate from PHOTOS_ROOT."
            ),
        )

    # index
    index_parser = sub.add_parser("index", help="Index a photos directory")
    index_parser.add_argument(
        "photos_root",
        metavar="PHOTOS_ROOT",
        help=(
            "Directory that directly contains the album sub-folders. "
            "All library state is written to a 'takeout-rater/' sub-directory "
            "under --db-root."
        ),
    )
    _add_db_root(index_parser)

    # browse
    browse_parser = sub.add_parser("browse", help="Launch the local web UI")
    browse_parser.add_argument(
        "photos_root",
        metavar="PHOTOS_ROOT",
        help="Directory that directly contains the album sub-folders (same as used with 'index').",
    )
    _add_db_root(browse_parser)
    browse_parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="TCP port to listen on (default: 8765).",
    )
    browse_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host/IP to bind to (default: 127.0.0.1).",
    )

    # score
    score_parser = sub.add_parser("score", help="Run scorer(s) over indexed assets")
    score_parser.add_argument(
        "photos_root",
        metavar="PHOTOS_ROOT",
        help="Directory that directly contains the album sub-folders (same as used with 'index').",
    )
    _add_db_root(score_parser)
    score_parser.add_argument(
        "--scorer",
        metavar="SCORER_ID",
        default=None,
        help=(
            "ID of the scorer to run (e.g. 'simple').  "
            "If not specified, all available scorers are run."
        ),
    )
    score_parser.add_argument(
        "--phash",
        action="store_true",
        default=False,
        help="Compute perceptual hashes (dhash) for all assets and store in the phash table.",
    )
    score_parser.add_argument(
        "--rerun",
        action="store_true",
        default=False,
        help="Re-score even if scores already exist (overwrites previous scores).",
    )
    score_parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        metavar="N",
        help="Number of images per scoring call and progress/commit step (default: 256).",
    )

    # cluster
    cluster_parser = sub.add_parser(
        "cluster", help="Group near-duplicate photos by perceptual hash"
    )
    cluster_parser.add_argument(
        "photos_root",
        metavar="PHOTOS_ROOT",
        help="Directory that directly contains the album sub-folders (same as used with 'index').",
    )
    _add_db_root(cluster_parser)
    cluster_parser.add_argument(
        "--threshold",
        type=int,
        default=10,
        metavar="T",
        help=(
            "Maximum Hamming distance (out of 64 bits) to consider two images near-duplicates"
            " (default: 10)."
        ),
    )
    cluster_parser.add_argument(
        "--window",
        type=int,
        default=200,
        metavar="W",
        help=(
            "Sliding-window size over sorted hashes; larger values find more pairs at higher"
            " CPU cost (default: 200)."
        ),
    )
    cluster_parser.add_argument(
        "--min-size",
        type=int,
        default=2,
        metavar="N",
        help="Minimum cluster size to store (default: 2; singletons are discarded).",
    )

    # export
    export_parser = sub.add_parser("export", help="Copy best-of-cluster photos to an export folder")
    export_parser.add_argument(
        "photos_root",
        metavar="PHOTOS_ROOT",
        help="Directory that directly contains the album sub-folders.",
    )
    _add_db_root(export_parser)
    export_parser.add_argument(
        "--scorer",
        metavar="SCORER_ID",
        default=None,
        help=(
            "Scorer ID to rank cluster members by (e.g. 'simple').  "
            "The representative with the highest score is exported."
            "  If omitted, the cluster representative (lowest asset ID) is used."
        ),
    )
    export_parser.add_argument(
        "--metric",
        metavar="METRIC_KEY",
        default=None,
        help="Metric key to use for ranking (required when --scorer is given).",
    )
    export_parser.add_argument(
        "--out",
        metavar="DIR",
        default=None,
        help=(
            "Destination directory for exported files.  "
            "Defaults to <db-root>/takeout-rater/exports/."
        ),
    )
    export_parser.add_argument(
        "--folders",
        choices=["flat", "category", "trip", "place"],
        default="flat",
        help=(
            "Sort exported photos into sub-folders: 'category' (zero-shot CLIP labels such "
            "as Nature/Beach), 'trip' (detected trips and events) or 'place' "
            "(Country/City).  Default: 'flat'."
        ),
    )

    # serve – launcher-friendly variant of browse that reads config for the path
    serve_parser = sub.add_parser(
        "serve",
        help=(
            "Launch the web UI (reads photos path from config; "
            "shows setup page when not yet configured)"
        ),
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="TCP port to listen on (default: 8765).",
    )
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host/IP to bind to (default: 127.0.0.1).",
    )

    return parser


def _cmd_index(args: argparse.Namespace) -> int:
    """Execute the ``index`` sub-command."""
    from takeout_rater.db.connection import library_state_dir, open_library_db
    from takeout_rater.indexing.run import IndexProgress, run_index

    photos_root = Path(args.photos_root).resolve()
    if not photos_root.exists():
        print(f"error: photos root does not exist: {photos_root}", file=sys.stderr)
        return 1

    db_root = Path(args.db_root).resolve()

    last_phase: list[str] = ["scanning"]

    def _on_progress(p: IndexProgress) -> None:
        if p.phase != last_phase[0]:
            last_phase[0] = p.phase
            print()  # newline before each new phase
        if p.phase == "scanning" and p.total_dirs > 0:
            print(
                f"\rScanning… {p.dirs_scanned}/{p.total_dirs} dirs",
                end="",
                flush=True,
            )
        elif p.phase == "processing" and p.found > 0:
            print(
                f"\rProcessing… {p.indexed}/{p.found} assets",
                end="",
                flush=True,
            )

    conn = open_library_db(db_root)
    try:
        result = run_index(photos_root, conn, db_root=db_root, on_progress=_on_progress)
    finally:
        conn.close()

    print()  # newline after final progress line

    if result.error:
        print(f"error: {result.error}", file=sys.stderr)
        return 1

    print(f"Indexed {result.indexed} photo(s).")
    if result.pruned:
        print(f"Removed {result.pruned} photo(s) that are no longer on disk.")
    elif result.prune_skipped_reason:
        print(f"Skipped removing missing photos: {result.prune_skipped_reason}.")
    print(f"Library: {library_state_dir(db_root)}")
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    """Execute the ``score`` sub-command."""
    from takeout_rater.db.connection import (
        library_db_path,
        library_state_dir,
        open_library_db,
    )
    from takeout_rater.scoring.scorers.registry import list_scorers

    db_root = Path(args.db_root).resolve()
    db_path = library_db_path(db_root)

    if not db_path.exists():
        print(
            f"error: no library database found at {db_path}\n"
            "       Run 'takeout-rater index --db-root <db_root> <photos_root>' first.",
            file=sys.stderr,
        )
        return 1

    conn = open_library_db(db_root)
    thumbs_dir = library_state_dir(db_root) / "thumbs"

    exit_code = 0

    # -- pHash computation ---------------------------------------------------
    if args.phash:
        from takeout_rater.clustering.phash import compute_phash_all

        print("Computing perceptual hashes (dhash) …")

        def _phash_progress(done: int, total: int) -> None:
            print(f"  phash: {done}/{total}", end="\r", flush=True)

        count = compute_phash_all(conn, thumbs_dir, on_progress=_phash_progress)
        print(f"\nStored {count} perceptual hash(es).")

    # -- Scorer runs ---------------------------------------------------------
    scorer_id: str | None = args.scorer

    if scorer_id is not None:
        # Run the named scorer only
        scorer_classes = [cls for cls in list_scorers() if cls.spec().scorer_id == scorer_id]
        if not scorer_classes:
            print(f"error: unknown scorer id '{scorer_id}'.", file=sys.stderr)
            print(
                "       Available scorers: "
                + ", ".join(cls.spec().scorer_id for cls in list_scorers()),
                file=sys.stderr,
            )
            conn.close()
            return 1
        scorer_classes_to_run = scorer_classes
    else:
        # Run all available scorers (skip unavailable ones with a warning)
        scorer_classes_to_run = list_scorers(available_only=True)
        if not scorer_classes_to_run:
            print("No available scorers found.  Nothing to do.")
            conn.close()
            return 0

    for cls in scorer_classes_to_run:
        spec = cls.spec()
        if not cls.is_available():
            print(
                f"  skipping {spec.scorer_id!r}: not available "
                f"(install extras: {', '.join(spec.requires_extras) or 'none'})"
            )
            exit_code = 1
            continue

        scorer = cls.create()
        print(f"Running scorer '{spec.display_name}' ({spec.scorer_id}) …")

        from takeout_rater.scoring.pipeline import run_scorer

        scorer_id_label = spec.scorer_id  # bind to avoid B023 (loop variable in closure)

        def _score_progress(done: int, total: int, _label: str = scorer_id_label) -> None:
            print(f"  {_label}: {done}/{total}", end="\r", flush=True)

        num_scored = run_scorer(
            conn,
            scorer,
            thumbs_dir,
            batch_size=args.batch_size,
            skip_existing=not args.rerun,
            on_progress=_score_progress,
        )
        print(f"\n  Done ({num_scored} assets scored).")

    conn.close()
    return exit_code


def _run_server(app: Any, *, host: str, port: int, log_level: str) -> None:
    """Serve *app* until Ctrl+C or the Quit button on the Setup page."""
    import uvicorn

    server = uvicorn.Server(
        uvicorn.Config(app, host=host, port=port, log_level=log_level, timeout_graceful_shutdown=5)
    )
    app.state.request_shutdown = lambda: setattr(server, "should_exit", True)
    # Like uvicorn.run(), exit quietly on Ctrl+C.
    with contextlib.suppress(KeyboardInterrupt):
        server.run()


def _cmd_browse(args: argparse.Namespace) -> int:
    """Execute the ``browse`` sub-command."""
    try:
        import uvicorn  # noqa: F401 - fail early with a clear message
    except ImportError:
        print(
            "error: uvicorn is required for the browse command.\n"
            "       Install it with: pip install uvicorn",
            file=sys.stderr,
        )
        return 1

    photos_root = Path(args.photos_root).resolve()
    db_root = Path(args.db_root).resolve()
    from takeout_rater.db.connection import library_db_path, open_library_db

    db_path = library_db_path(db_root)

    if not db_path.exists():
        print(
            f"error: no library database found at {db_path}\n"
            "       Run 'takeout-rater index --db-root <db_root> <photos_root>' first.",
            file=sys.stderr,
        )
        return 1

    from takeout_rater.ui.app import create_app

    conn = open_library_db(db_root)
    app = create_app(photos_root, conn, db_root=db_root)

    try:
        port = _find_free_port(args.host, args.port)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if port != args.port:
        print(f"note: port {args.port} is in use, using port {port} instead.", file=sys.stderr)
    url = f"http://{args.host}:{port}/assets"
    print(f"Starting takeout-rater UI at {url}")
    print("Press Ctrl+C to stop.")

    _run_server(app, host=args.host, port=port, log_level="warning")
    conn.close()
    return 0


def _cmd_cluster(args: argparse.Namespace) -> int:
    """Execute the ``cluster`` sub-command."""
    from takeout_rater.clustering.builder import build_clusters
    from takeout_rater.db.connection import library_db_path, open_library_db

    db_root = Path(args.db_root).resolve()
    db_path = library_db_path(db_root)

    if not db_path.exists():
        print(
            f"error: no library database found at {db_path}\n"
            "       Run 'takeout-rater index --db-root <db_root> <photos_root>' first.",
            file=sys.stderr,
        )
        return 1

    conn = open_library_db(db_root)

    print(f"Building clusters (threshold={args.threshold} bits, window={args.window}) …")

    def _progress(done: int, total: int) -> None:
        print(f"  {done}/{total}", end="\r", flush=True)

    n_clusters, n_skipped = build_clusters(
        conn,
        threshold=args.threshold,
        window=args.window,
        min_cluster_size=args.min_size,
        on_progress=_progress,
    )
    skipped_info = f", {n_skipped} skipped" if n_skipped else ""
    print(f"\nFound {n_clusters} cluster(s){skipped_info}.")
    conn.close()
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    """Execute the ``export`` sub-command.

    Copies the best representative from each cluster to the export directory,
    optionally sorted into sub-folders (``--folders``).
    When no scorer is specified, uses the cluster representative (lowest asset ID).
    """
    from takeout_rater.db.connection import (
        library_db_path,
        library_state_dir,
        open_library_db,
    )
    from takeout_rater.db.queries import count_clusters
    from takeout_rater.export.run import export_picks, select_best_assets

    photos_root = Path(args.photos_root).resolve()
    db_root = Path(args.db_root).resolve()
    db_path = library_db_path(db_root)

    if not db_path.exists():
        print(
            f"error: no library database found at {db_path}\n"
            "       Run 'takeout-rater index --db-root <db_root> <photos_root>' first.",
            file=sys.stderr,
        )
        return 1

    if args.scorer and not args.metric:
        print(
            "error: --metric is required when --scorer is specified.",
            file=sys.stderr,
        )
        return 1

    conn = open_library_db(db_root)
    state_dir = library_state_dir(db_root)

    export_dir = Path(args.out).resolve() if args.out else state_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    if count_clusters(conn) == 0:
        print("No clusters found.  Run 'takeout-rater cluster <photos_root>' first.")
        conn.close()
        return 0

    picks = select_best_assets(conn, args.scorer, args.metric)
    result = export_picks(
        conn,
        picks,
        photos_root,
        export_dir,
        folder_mode=getattr(args, "folders", "flat"),
    )
    conn.close()
    print(f"Exported {result.copied} file(s) to {export_dir}")
    if len(result.folders) > 1 or "" not in result.folders:
        for folder, n in sorted(result.folders.items()):
            print(f"  {folder or '.'}: {n}")
    if result.skipped:
        print(f"  ({result.skipped} file(s) skipped — originals not found)")
    if result.removed:
        print(f"  (removed {result.removed} file(s) from the previous export first)")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    """Execute the ``serve`` sub-command.

    Unlike ``browse``, this command reads the photos path from the
    local config file and starts the server even when no library has been
    configured yet.  In that case the UI shows a setup page that lets the user
    select the folder from their browser.
    """

    def _serve_log(msg: str, *, end: str = "\n") -> None:
        print(f"[serve] {msg}", end=end, flush=True)

    def _serve_done(msg: str = "done.") -> None:
        print(f" {msg}", flush=True)

    _serve_log(f"Server CLI started (host={args.host}, port={args.port}, pid={os.getpid()}).")
    _serve_log("Importing server framework (uvicorn) ...", end="")
    try:
        import uvicorn  # noqa: F401 - fail early with a clear message
    except ImportError:
        _serve_done("failed.")
        print(
            "error: uvicorn is required for the serve command.\n"
            "       Install it with: pip install 'takeout-rater[web]'",
            file=sys.stderr,
            flush=True,
        )
        return 1
    _serve_done()

    _serve_log("Loading configuration module ...", end="")
    from takeout_rater.config import get_db_root, get_photos_root

    _serve_done()

    _serve_log("Loading web application modules (FastAPI and routers) ...", end="")
    from takeout_rater.ui.app import create_app

    _serve_done()

    _serve_log("Reading library configuration ...", end="")
    photos_root = get_photos_root()
    db_root = get_db_root()
    _serve_done(f"photos_root={photos_root}, db_root={db_root}.")
    conn = None

    if photos_root is not None and db_root is not None:
        from takeout_rater.db.connection import library_db_path, open_library_db
        from takeout_rater.db.schema import SchemaMismatchError

        db_path = library_db_path(db_root)
        _serve_log(f"Checking library database at {db_path} ...", end="")
        if db_path.exists():
            _serve_done("found.")
            _serve_log("Opening library database and applying migrations ...", end="")
            try:
                conn = open_library_db(db_root)
            except SchemaMismatchError as exc:
                _serve_done("schema mismatch.")
                print(
                    f"error: {exc}\n       Database path: {db_path}",
                    file=sys.stderr,
                    flush=True,
                )
                return _EXIT_SCHEMA_MISMATCH
            _serve_done()
        else:
            _serve_done("not found (setup mode).")
            print(
                f"note: library database not found at {db_path}\n"
                "      Run 'takeout-rater index --db-root <db_root> <photos_root>' "
                "to index your photos folder.\n"
                "      The UI will remind you.",
                flush=True,
            )
    else:
        _serve_log("No library configured yet -- starting in setup mode.")

    _serve_log("Building FastAPI application (templates, static files, routers) ...", end="")
    app = create_app(photos_root, conn, db_root=db_root)
    _serve_done()

    _serve_log(f"Checking port availability on {args.host}:{args.port} ...", end="")
    try:
        port = _find_free_port(args.host, args.port)
    except OSError as exc:
        _serve_done("failed.")
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 1
    _serve_done(f"using {args.host}:{port}.")
    if port != args.port:
        print(
            f"note: port {args.port} is in use, using port {port} instead.",
            file=sys.stderr,
            flush=True,
        )

    if conn is not None:
        print(f"Starting takeout-rater UI at http://{args.host}:{port}/assets", flush=True)
    else:
        print(f"Starting takeout-rater UI at http://{args.host}:{port}/setup", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    _serve_log("Handing off to uvicorn ...")
    _run_server(app, host=args.host, port=port, log_level="info")
    if conn is not None:
        _serve_log("Closing library database connection ...", end="")
        conn.close()
        _serve_done()
    _serve_log("Server shutdown complete.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "index":
        return _cmd_index(args)

    if args.command == "score":
        return _cmd_score(args)

    if args.command == "browse":
        return _cmd_browse(args)

    if args.command == "cluster":
        return _cmd_cluster(args)

    if args.command == "export":
        return _cmd_export(args)

    if args.command == "serve":
        return _cmd_serve(args)

    print(f"Command '{args.command}' is not yet implemented (see roadmap in README).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
