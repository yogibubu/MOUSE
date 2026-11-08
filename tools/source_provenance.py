#!/usr/bin/env python3
"""Hash bundled sources and review selective backports; never copy or build code.

Standard library only. SOURCE_RECORD.json remains the historical export record.
The current working-tree baseline is SELECTIVE_SOURCE_RECORD.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

SCHEMA = "mouse.selective-source.v1"
SKIP_DIRS = {".git", "__pycache__", "build", "dist", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".so", ".pyd", ".dylib", ".o", ".a", ".whl", ".zip", ".gz"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tree_digest(files):
    return digest(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())


def components(root):
    names = sorted(p.parent.name for p in (root / "packages").glob("*/pyproject.toml"))
    if not names or any(not re.fullmatch(r"matrix-[a-z0-9-]+", n) for n in names):
        raise ValueError("Expected bundled matrix-* package metadata")
    return names


def inventory(root, names):
    """Include package code, metadata, tests and runtime data, including untracked files.

    Ignore only generated build/cache/native binary/archive artifacts. Reject
    symlinks rather than accidentally hashing files outside the portable tree.
    """
    files = {}
    for name in names:
        base = root / "packages" / name
        if not (base / "pyproject.toml").is_file() or base.is_symlink():
            raise ValueError(f"Missing or linked package: {name}")
        for parent, dirs, leaves in os.walk(base, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS
                             and not d.endswith(".egg-info") and not d.startswith(".venv"))
            for leaf in dirs + sorted(leaves):
                path = Path(parent) / leaf
                rel = path.relative_to(root).as_posix()
                if path.is_symlink():
                    raise ValueError(f"Symlink not permitted in source inventory: {rel}")
                if path.is_dir() or path.suffix in SKIP_SUFFIXES or leaf == ".DS_Store" or leaf.startswith("._"):
                    continue
                files[rel] = digest(path.read_bytes())
    return dict(sorted(files.items()))


def git_metadata(root, names):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    # Never persist remote URLs, hostnames, private paths or repository-wide dirty data.
    return {"head": git("rev-parse", "HEAD"),
            "packages_dirty": bool(git("status", "--porcelain", "--untracked-files=all", "--",
                                       *[f"packages/{n}" for n in names]))}


def snapshot(root, reference):
    names = components(root)
    local = inventory(root, names)
    upstream = inventory(reference, names)
    return {"schema": SCHEMA, "components": names,
            "scope": "Selected package working trees only; excludes generated build/cache/native binaries and archives. No parity or release qualification implied.",
            "historical_source_record_sha256": digest((root / "SOURCE_RECORD.json").read_bytes()),
            "local": {"git": git_metadata(root, names), "tree_sha256": tree_digest(local), "files": local},
            "reference": {"git": git_metadata(reference, names), "tree_sha256": tree_digest(upstream), "files": upstream}}


def changes(expected, actual):
    return {"added": sorted(actual.keys() - expected.keys()),
            "removed": sorted(expected.keys() - actual.keys()),
            "modified": sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])}


def comparison(local, reference, selected=()):
    paths = sorted(local.keys() | reference.keys())
    if selected:
        unknown = set(selected) - set(paths)
        if unknown:
            raise ValueError("Unknown source selection: " + ", ".join(sorted(unknown)))
        paths = sorted(set(selected))
    rows = {}
    for path in paths:
        left, right = local.get(path), reference.get(path)
        relation = ("reference_only" if left is None else "local_only" if right is None
                    else "identical" if left == right else "diverged")
        rows[path] = {"local_sha256": left, "reference_sha256": right, "relation": relation}
    return rows


def load_record(path):
    record = json.loads(path.read_text())
    if record["schema"] != SCHEMA:
        raise ValueError("Unsupported source manifest schema")
    names = record["components"]
    if not names or names != sorted(set(names)) or any(not re.fullmatch(r"matrix-[a-z0-9-]+", n) for n in names):
        raise ValueError("Invalid component list")
    for side in ("local", "reference"):
        files = record[side]["files"]
        for path, sha in files.items():
            parts = Path(path).parts
            if (len(parts) < 3 or parts[0] != "packages" or parts[1] not in names
                    or ".." in parts or Path(path).as_posix() != path
                    or not re.fullmatch(r"[0-9a-f]{64}", sha)):
                raise ValueError("Invalid source entry")
        if tree_digest(files) != record[side]["tree_sha256"]:
            raise ValueError(f"Corrupt {side} inventory digest")
    return record


def check_distribution(root):
    """Check the conservative point-5 status, never certify a software release."""
    record = json.loads((root / "DISTRIBUTION_STATUS.json").read_text())
    if record["schema"] != "selective-distribution-status.v1":
        raise ValueError("Unsupported distribution status schema")
    kind = record["kind"]
    if kind not in {"source_bundle", "staging_specification", "manuscript_project"}:
        raise ValueError("Unknown distribution kind")
    has_source = ((root / "pyproject.toml").is_file() and (root / "install.py").is_file()
                  and bool(list((root / "packages").glob("*/pyproject.toml"))))
    if record["standalone_source_present"] is not has_source:
        raise ValueError("Standalone source claim disagrees with package/install layout")
    if (kind == "source_bundle") != has_source:
        raise ValueError("Distribution kind disagrees with package/install layout")
    if record["current_source_freeze_qualified"] is not False:
        raise ValueError("Point-5 provenance does not qualify a source freeze")
    if not record["remaining_requirements"]:
        raise ValueError("Remaining qualification requirements must be explicit")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("capture", "check", "compare", "status"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--reference", type=Path, help="Explicit reference checkout; no private path default")
    parser.add_argument("--record", type=Path, help="Defaults to ROOT/SELECTIVE_SOURCE_RECORD.json")
    parser.add_argument("--select", action="append", default=[], help="Exact relative package path for backport review; repeatable, compare only")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    record_path = args.record or root / "SELECTIVE_SOURCE_RECORD.json"
    try:
        if args.select and args.command != "compare":
            raise ValueError("--select is only supported by compare")
        if args.command == "status":
            print(json.dumps(check_distribution(root), indent=2, sort_keys=True))
            return 0
        if args.command == "capture":
            if not args.reference:
                raise ValueError("capture requires --reference")
            record = snapshot(root, args.reference.resolve())
            # Exclusive creation: refreshing a reviewed baseline requires a new filename.
            with record_path.open("x") as stream:
                stream.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
            print(json.dumps({"captured": record_path.name, "packages": len(record["components"])}))
            return 0
        record = load_record(record_path)
        names = components(root)
        local = inventory(root, names)
        if args.command == "check":
            report = {"components_changed": names != record["components"],
                      "historical_record_changed": digest((root / "SOURCE_RECORD.json").read_bytes()) != record["historical_source_record_sha256"],
                      "local": changes(record["local"]["files"], local)}
            if args.reference:
                report["reference"] = changes(record["reference"]["files"], inventory(args.reference.resolve(), record["components"]))
            failed = report["components_changed"] or report["historical_record_changed"] or any(
                any(report[side].values()) for side in ("local", "reference") if side in report)
            print(json.dumps({"matches_snapshot": not failed, **report}, indent=2))
            return int(failed)
        upstream = (inventory(args.reference.resolve(), record["components"]) if args.reference
                    else record["reference"]["files"])
        rows = comparison(local, upstream, args.select)
        print(json.dumps({"reference_basis": "current_working_tree" if args.reference else "recorded_snapshot",
                          "reference_git": git_metadata(args.reference.resolve(), record["components"]) if args.reference else record["reference"]["git"],
                          "local_git": git_metadata(root, names),
                          "compatibility": "unqualified; review dependencies, API and scientific regressions before any selective copy",
                          "counts": {kind: sum(row["relation"] == kind for row in rows.values())
                                     for kind in ("identical", "diverged", "local_only", "reference_only")},
                          "files": rows}, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        print(f"Source provenance error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
