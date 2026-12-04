#!/usr/bin/env python3
"""One-off: bring the mount's stored state forward after the rename of the
leaf network to the value network and of the leave inference model to the
rack inference model.

What it rewrites, under --mount-root:
- the workloads' tag directories: tags/deep_bot_leaf_eval -> tags/value_net,
  tags/leave_inference -> tags/rack_inference, tags/leaf_eval_hasty_rollouts
  -> tags/value_net_hasty_rollouts;
- in every tag: the JSON files' param names, metric keys, workload names,
  flags and file names (task.json, params/, records/, train_state.json and
  its snapshots, matches/, stats/, prefilter/, the positions' analyses, the
  release manifests, whose `rows_trained` and file entries are keyed by
  model kind); file and directory names (leaf.onnx -> value.onnx,
  leave.onnx -> rack.onnx, seeds/leaf.pt -> seeds/value.pt,
  data/leaf_positions -> data/value_positions); every ONNX export's metadata
  keys and graph name; every checkpoint's kind keys (state-dict prefixes,
  optimizer and unit configs) and param names; and dashboard.db's metric and
  loss names, its move_value tables and its stored args;
- control.db: the workload names of its tags, slots, assignments, record
  keys and operation targets.

It skips what holds no names: the generations' chunks and sidecars, staging,
the kept prefilter misses, holdouts, and logs.

Refuses to run while the dashboard or any tag's worker is alive: pause the
workers and stop the dashboard first, then restart it afterwards and click
Redeploy on any task with ssh workers, whose pinned bundle predates the
rename. Exports with rewritten metadata hash differently, so TensorRT
rebuilds their plans on first use.

Usage:
    ./py/scripts/migrate_nn_names.py [--mount-root /workspace/mount] [--dry-run]
"""

import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

import onnx
import torch
from scribblez.paths import add_mount_root_argument
from util.argparse_ext import ArgumentDefaultsHelpFormatter

WORKLOADS = {
    "deep_bot_leaf_eval": "value_net",
    "leave_inference": "rack_inference",
    "leaf_eval_hasty_rollouts": "value_net_hasty_rollouts",
}
KINDS = {"leaf": "value", "leave": "rack"}
# Ordered: specific before general.
RULES = [
    (r"leaf_eval_hasty_rollouts", "value_net_hasty_rollouts"),
    (r"deep_bot_leaf_eval", "value_net"),
    (r"leaf_eval_format_version", "value_net_format_version"),
    (r"leaf_eval_", "value_eval_"),
    (r"leaf_activation_peak", "value_activation_peak"),
    (r"\bleaf_positions\b", "value_positions"),
    (r"\bleaf_value_analysis\b", "move_value_analysis"),
    (r"\bleaf_value\b", "move_value"),
    (r"\bseed_leaf_tag\b", "seed_value_tag"),
    (r"\bleaf_(window|turns_per_game|belief_fraction|lr|rows|train_s)\b", r"value_\1"),
    (r"\bloss_leaf\b", "loss_value"),
    (r"--leaf-(model|precision|rows)\b", r"--value-\1"),
    (r"\bleaf\.(onnx|pt)\b", r"value.\1"),
    (r"leave_inference", "rack_inference"),
    (r"leave_eval_", "rack_eval_"),
    (r"\bseed_leave_tag\b", "seed_rack_tag"),
    (r"\bleave_(window|turns_per_game|lr|rows|train_s)\b", r"rack_\1"),
    (r"\bloss_leave\b", "loss_rack"),
    (r"--leave-inference\b", "--rack-inference"),
    (r"\bleave\.(onnx|pt)\b", r"rack.\1"),
]
COMPILED = [(re.compile(p), r) for p, r in RULES]
# Directories of a tag that hold no names: chunks, sidecars, logs.
SKIP_DIRS = {"generations", "staging", "prefilter_misses", "holdout", "logs", "work"}
SUMMARY: dict[str, int] = {}


def rename(text: str) -> str:
    for pat, rep in COMPILED:
        text = pat.sub(rep, text)
    return text


def note(what: str):
    SUMMARY[what] = SUMMARY.get(what, 0) + 1


def _pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def alive_processes(mount: Path) -> list[str]:
    """The tags' worker processes still alive, by the control store's task
    records, and the dashboard serving `mount`."""
    alive = []
    con = sqlite3.connect(f"file:{mount / 'control.db'}?mode=ro", uri=True)
    for key, body in con.execute("SELECT key, body FROM record WHERE kind = 'task'"):
        for w in json.loads(body).get("workers", []):
            if _pid_alive(w.get("pid")):
                alive.append(f"{key} {w['worker_id']} (pid {w['pid']})")
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit():
            try:
                cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
            except OSError:
                continue
            if "scribblez.dashboard.api" in cmd and str(mount) in cmd:
                alive.append(f"dashboard (pid {proc.name})")
    return alive


def _tag_files(tag: Path):
    """Every file of `tag` outside the directories that hold no names, but no
    symlink: a measure slot's inbox links to the tag's own files, which are
    migrated where they live."""
    for dirpath, dirnames, filenames in os.walk(tag):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for f in filenames:
            if not (Path(dirpath) / f).is_symlink():
                yield Path(dirpath) / f


def repoint(link: Path, dry_run: bool):
    """Point symlink `link` at its target's new name, which may also lie under
    a renamed workload's directory."""
    target = os.readlink(link)
    new = rename(target)
    if new != target:
        if not dry_run:
            tmp = link.with_name(link.name + ".migrating")
            os.symlink(new, tmp)
            os.replace(tmp, link)
        note("symlink")


def _write_atomic(path: Path, data: bytes, dry_run: bool):
    if dry_run:
        return
    tmp = path.with_name(path.name + ".migrating")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def migrate_manifest(obj: dict) -> dict:
    """A release manifest: its per-kind entries keyed by the new kinds."""
    for key in ("models", "rows_trained"):
        if isinstance(obj.get(key), dict):
            obj[key] = {KINDS.get(k, k): v for k, v in obj[key].items()}
    return obj


def migrate_json(path: Path, dry_run: bool):
    text = path.read_text()
    new = rename(text)
    if path.name == "manifest.json" and path.parent.name.startswith("release_"):
        obj = migrate_manifest(json.loads(new))
        new = json.dumps(obj, indent=2) + "\n"
    if new != text:
        _write_atomic(path, new.encode(), dry_run)
        note("json")


def migrate_onnx(path: Path, dry_run: bool):
    model = onnx.load(str(path))
    changed = False
    for prop in model.metadata_props:
        key, value = rename(prop.key), rename(prop.value)
        if (key, value) != (prop.key, prop.value):
            prop.key, prop.value = key, value
            changed = True
    graph = rename(model.graph.name)
    if graph != model.graph.name:
        model.graph.name = graph
        changed = True
    if changed:
        _write_atomic(path, model.SerializeToString(), dry_run)
        note("onnx")


def _rekey(key):
    """A checkpoint key: a kind, a kind-prefixed state-dict entry, or a name."""
    if not isinstance(key, str):
        return key
    if key in KINDS:
        return KINDS[key]
    head, dot, rest = key.partition(".")
    if dot and head in KINDS:
        return f"{KINDS[head]}.{rest}"
    return rename(key)


def _changes(obj) -> bool:
    """Whether _migrate_obj would change `obj`."""
    if isinstance(obj, dict):
        return any(_rekey(k) != k or _changes(v) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_changes(v) for v in obj)
    return isinstance(obj, str) and rename(obj) != obj


def _migrate_obj(obj):
    if isinstance(obj, dict):
        out = type(obj)((_rekey(k), _migrate_obj(v)) for k, v in obj.items())
        # A state dict's per-module versions, which load_state_dict reads.
        if hasattr(obj, "_metadata"):
            out._metadata = type(obj._metadata)((_rekey(k), v) for k, v in obj._metadata.items())
        return out
    if isinstance(obj, list):
        return [_migrate_obj(v) for v in obj]
    if isinstance(obj, str):
        return rename(obj)
    return obj


def migrate_checkpoint(path: Path, dry_run: bool):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not _changes(ckpt):
        return
    new = _migrate_obj(ckpt)
    if not dry_run:
        tmp = path.with_name(path.name + ".migrating")
        torch.save(new, tmp)
        os.replace(tmp, path)
    note("checkpoint")


def migrate_dashboard_db(path: Path, dry_run: bool):
    con = sqlite3.connect(path)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for old, new in (("leaf_value", "move_value"), ("leaf_value_analysis", "move_value_analysis")):
        if old in tables:
            if new in tables:
                con.execute(f"DROP TABLE {new}")
            con.execute(f"ALTER TABLE {old} RENAME TO {new}")
    for table, column in (("metrics", "name"), ("loss_weights", "name"), ("meta", "args_json")):
        if table not in tables:
            continue
        rows = con.execute(f"SELECT rowid, {column} FROM {table}").fetchall()
        for rowid, value in rows:
            if isinstance(value, str) and rename(value) != value:
                con.execute(
                    f"UPDATE {table} SET {column} = ? WHERE rowid = ?", (rename(value), rowid)
                )
    if dry_run:
        con.rollback()
    else:
        con.commit()
    con.close()
    note("dashboard.db")


def rename_paths(tag: Path, dry_run: bool):
    """Rename the tag's files and directories whose names carry a kind,
    deepest first."""
    for dirpath, dirnames, filenames in os.walk(tag, topdown=False):
        if set(Path(dirpath).relative_to(tag).parts) & SKIP_DIRS:
            continue
        for name in [*filenames, *dirnames]:
            if (Path(dirpath) / name).is_symlink():
                repoint(Path(dirpath) / name, dry_run)
            new = rename(name)
            if new != name:
                if not dry_run:
                    os.replace(Path(dirpath) / name, Path(dirpath) / new)
                note("path")


def migrate_tag(tag: Path, dry_run: bool):
    rename_paths(tag, dry_run)
    for f in _tag_files(tag):
        if f.suffix == ".json":
            migrate_json(f, dry_run)
        elif f.suffix == ".onnx":
            migrate_onnx(f, dry_run)
        elif f.suffix == ".pt":
            migrate_checkpoint(f, dry_run)
        elif f.name == "dashboard.db":
            migrate_dashboard_db(f, dry_run)


def migrate_control_db(path: Path, dry_run: bool):
    con = sqlite3.connect(path)
    for old, new in WORKLOADS.items():
        for table in ("tag", "slot", "assignment"):
            con.execute(f"UPDATE {table} SET workload = ? WHERE workload = ?", (new, old))
        con.execute(
            "UPDATE record SET key = ? || substr(key, ?) WHERE key LIKE ?",
            (new, len(old) + 1, f"{old}/%"),
        )
        con.execute(
            "UPDATE operation SET target = replace(target, ?, ?) WHERE target LIKE ?",
            (f"{old}/", f"{new}/", f"%{old}/%"),
        )
    if dry_run:
        con.rollback()
    else:
        con.commit()
    con.close()
    note("control.db")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    add_mount_root_argument(ap)
    ap.add_argument("--dry-run", action="store_true", help="report, write nothing")
    args = ap.parse_args()
    mount = Path(args.mount_root)
    alive = alive_processes(mount)
    if alive and not args.dry_run:
        print("error: stop these first:\n  " + "\n  ".join(alive), file=sys.stderr)
        return 1
    tags_root = mount / "tags"
    for old, new in WORKLOADS.items():
        if (tags_root / old).exists():
            if (tags_root / new).exists():
                print(f"error: both tags/{old} and tags/{new} exist", file=sys.stderr)
                return 1
            if not args.dry_run:
                os.replace(tags_root / old, tags_root / new)
            note("workload dir")
    for workload in sorted(p for p in tags_root.iterdir() if p.is_dir()):
        # A dry run reads the workloads under their old names.
        for tag in sorted(p for p in workload.iterdir() if p.is_dir()):
            migrate_tag(tag, args.dry_run)
    migrate_control_db(mount / "control.db", args.dry_run)
    verb = "would rewrite" if args.dry_run else "rewrote"
    for what, n in sorted(SUMMARY.items()):
        print(f"{verb} {n} {what}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
