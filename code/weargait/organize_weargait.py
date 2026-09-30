"""
Sort the WearGait-PD files in data/WearGait-PD/ into a layout that mirrors the Synapse project
(downloads from several Synapse folders arrive flat, which makes them hard to tell apart):

  clinical/                        PD / CONTROLS demographic + clinical tables
  walkway_metrics/                 PKMAS walkway gait metrics
  maps/                            FreeWalk route maps
  v1/<PD|control>/<csv|mat>/       <ID>_<Task>.csv, <ID>.mat  (Version 1, cross-sectional)
  v2/PD/<csv|mat>/                 <ID>s<n>_<Task>.csv, <ID>s<n>.mat  (Version 2, longitudinal)
  real_world/freewalk/<PD|control>/     *_FreeWalk.csv|.mat
  real_world/doorframe/<PD|control>/    *_SelfPace_doorpat.csv|.mat
  unsorted/                        anything that can't be classified (reported)

Group (PD / control) comes from the clinical tables, not from the ID prefix. Files already in
the right place are left alone, so it can be re-run after adding new downloads anywhere below
data/WearGait-PD/.

Usage (from the project root):
    .venv\\Scripts\\python code\\weargait\\organize_weargait.py            # dry run: show planned moves
    .venv\\Scripts\\python code\\weargait\\organize_weargait.py --apply    # move, log to organize_log.csv
    .venv\\Scripts\\python code\\weargait\\organize_weargait.py --undo     # move back using the log
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_weargait import CLINICAL_FILES, DATA_DIR, WALKWAY_METRICS_FILE, parse_filename, participant_groups  # noqa: E402

LOG_FILE = DATA_DIR / "organize_log.csv"
KEEP_AT_ROOT = {"manifest.csv", LOG_FILE.name}


def destination(path: Path, groups: dict[str, str]) -> Path:
    name = path.name
    if name in CLINICAL_FILES.values():
        return DATA_DIR / "clinical" / name
    if name == WALKWAY_METRICS_FILE:
        return DATA_DIR / "walkway_metrics" / name
    if name.endswith(".png") and "FreeWalk" in name:
        return DATA_DIR / "maps" / name

    info = parse_filename(name)
    if info is None:
        return DATA_DIR / "unsorted" / name
    longitudinal = re.search(r"s\d+$", info["participant"]) is not None
    base_id = re.sub(r"s\d+$", "", info["participant"])
    group = groups.get(base_id, "control" if info["marked_control"] else None)
    if group is None:
        return DATA_DIR / "unsorted" / name

    if info["task"] == "FreeWalk":
        return DATA_DIR / "real_world" / "freewalk" / group / name
    if info["task"] == "SelfPace_doorpat":
        return DATA_DIR / "real_world" / "doorframe" / group / name
    return DATA_DIR / ("v2" if longitudinal else "v1") / group / info["ext"] / name


def planned_moves() -> pd.DataFrame:
    groups = participant_groups()
    rows = []
    for path in sorted(p for p in DATA_DIR.rglob("*") if p.is_file()):
        if path.name in KEEP_AT_ROOT:  # Synapse download manifests and our log stay where they are
            continue
        target = destination(path, groups)
        if target != path:
            rows.append({"source": path, "target": target})
    return pd.DataFrame(rows, columns=["source", "target"])


def show(moves: pd.DataFrame) -> None:
    if moves.empty:
        print("Nothing to move - every file is already in place.")
        return
    folders = moves["target"].map(lambda p: p.parent.relative_to(DATA_DIR).as_posix())
    print(f"{len(moves)} files to move:")
    print(folders.value_counts().sort_index().to_string())
    unsorted = moves[folders.str.startswith("unsorted")]
    if not unsorted.empty:
        print("\nCould not classify (-> unsorted/):", ", ".join(p.name for p in unsorted["source"]))


def apply(moves: pd.DataFrame) -> None:
    clashes = [t for t in moves["target"] if t.exists()]
    if clashes:
        raise SystemExit(f"Target already exists, nothing moved: {clashes[:5]}")
    for src, dst in zip(moves["source"], moves["target"]):
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
    log = moves.assign(source=moves["source"].map(lambda p: p.relative_to(DATA_DIR).as_posix()),
                       target=moves["target"].map(lambda p: p.relative_to(DATA_DIR).as_posix()))
    log.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)
    print(f"Moved {len(moves)} files; logged in {LOG_FILE.name}")


def undo() -> None:
    if not LOG_FILE.exists():
        raise SystemExit("No organize_log.csv - nothing to undo.")
    log = pd.read_csv(LOG_FILE)
    restored = 0
    for src, dst in zip(log["source"][::-1], log["target"][::-1]):  # newest moves first
        if (DATA_DIR / dst).exists() and not (DATA_DIR / src).exists():
            (DATA_DIR / src).parent.mkdir(parents=True, exist_ok=True)
            (DATA_DIR / dst).rename(DATA_DIR / src)
            restored += 1
    LOG_FILE.unlink()
    for folder in sorted((p for p in DATA_DIR.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if not any(folder.iterdir()):
            folder.rmdir()
    print(f"Moved {restored} files back and removed empty folders.")


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="move the files (default is a dry run)")
    mode.add_argument("--undo", action="store_true", help="move files back using organize_log.csv")
    args = parser.parse_args()

    if args.undo:
        undo()
        return
    moves = planned_moves()
    show(moves)
    if args.apply and not moves.empty:
        apply(moves)
    elif not moves.empty:
        print("\nDry run - re-run with --apply to move the files.")


if __name__ == "__main__":
    main()
