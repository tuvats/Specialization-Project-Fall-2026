"""
Download WearGait-PD recordings from Synapse (syn52540892) into data/WearGait-PD/.

Needs your own Synapse account (it must have accepted the WearGait-PD terms) and a personal access
token (Synapse -> Account Settings -> Personal Access Tokens, scope "view" + "download"). The token
is read from the SYNAPSE_AUTH_TOKEN environment variable or typed in hidden at the prompt - it is
never stored by this script. Never commit a token.

Usage (from the project root):
    .venv\\Scripts\\python code\\weargait\\download_weargait.py           # Version 1 task CSVs, PD + controls (~10 GB)
    .venv\\Scripts\\python code\\weargait\\download_weargait.py --only PD # just one group
    .venv\\Scripts\\python code\\weargait\\download_weargait.py --cart    # whatever is in your Synapse download cart
    .venv\\Scripts\\python code\\weargait\\download_weargait.py --fix-names  # only restore file names (no login)

Synapse stores many files under lowercase names (nls002_hurriedpace.csv) although they are listed
as NLS002_HurriedPace.csv; after downloading, names are restored to the listed ones so that the
loader recognizes participant IDs and tasks.

Default mode downloads straight into the organized layout (v1/<group>/csv/) and skips files that
are already there. --cart downloads into data/WearGait-PD/_download/; run organize_weargait.py
--apply afterwards to sort those files.
"""

import argparse
import getpass
import json
import os
import urllib.request
from pathlib import Path

import synapseclient
import synapseutils

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "WearGait-PD"

# Synapse folder IDs of the Version 1 (cross-sectional) task CSVs
CSV_FOLDERS = {
    "PD": "syn61370558",
    "control": "syn61370552",
}


def synapse_file_names(folder_id: str) -> list[str]:
    """File names as listed in a public Synapse folder (REST API, no login needed)."""
    names, token = [], None
    while True:
        body = {"parentId": folder_id, "includeTypes": ["file"]}
        if token:
            body["nextPageToken"] = token
        request = urllib.request.Request("https://repo-prod.prod.sagebase.org/repo/v1/entity/children",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        page = json.load(urllib.request.urlopen(request))
        names += [entry["name"] for entry in page.get("page", [])]
        token = page.get("nextPageToken")
        if not token:
            return names


def restore_names(group: str) -> None:
    folder = DATA_DIR / "v1" / group / "csv"
    listed = {name.lower(): name for name in synapse_file_names(CSV_FOLDERS[group])}
    renamed = 0
    for path in folder.iterdir():
        target = listed.get(path.name.lower())
        if target and target != path.name:
            # two steps: Windows file names are case-insensitive, so a direct case-only rename can be a no-op
            tmp = path.with_name(path.name + ".renaming")
            path.rename(tmp)
            tmp.rename(folder / target)
            renamed += 1
    missing = sorted(set(listed.values()) - {p.name for p in folder.iterdir()})
    print(f"{group}: restored {renamed} file names; {len(missing)} listed files missing locally"
          + (f" (e.g. {missing[:3]})" if missing else ""))


def login() -> synapseclient.Synapse:
    token = os.environ.get("SYNAPSE_AUTH_TOKEN") or getpass.getpass("Synapse personal access token (hidden): ")
    syn = synapseclient.Synapse(skip_checks=True)
    syn.login(authToken=token, silent=True)
    print(f"Logged in as {syn.getUserProfile()['userName']}")
    return syn


def download_csv_folders(syn: synapseclient.Synapse, groups: list[str]) -> None:
    for group in groups:
        target = DATA_DIR / "v1" / group / "csv"
        target.mkdir(parents=True, exist_ok=True)
        before = len(list(target.glob("*.csv")))
        print(f"\n{group}: syncing {CSV_FOLDERS[group]} -> {target.relative_to(DATA_DIR.parents[1])} ({before} files already there)")
        # keep.local: files already present locally are not downloaded again
        synapseutils.syncFromSynapse(syn, CSV_FOLDERS[group], path=str(target), ifcollision="keep.local", manifest="suppress")
        after = len(list(target.glob("*.csv")))
        print(f"{group}: {after} CSV files ({after - before} new)")
        restore_names(group)


def download_cart(syn: synapseclient.Synapse) -> None:
    target = DATA_DIR / "_download"
    target.mkdir(parents=True, exist_ok=True)
    manifest = syn.get_download_list(downloadLocation=str(target))
    print(f"\nDownloaded the download-cart contents to {target}\nManifest: {manifest}")
    print("Now sort them with:  .venv\\Scripts\\python code\\weargait\\organize_weargait.py --apply")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=list(CSV_FOLDERS), help="download only this group's CSVs")
    parser.add_argument("--cart", action="store_true", help="download your Synapse download cart instead")
    parser.add_argument("--fix-names", action="store_true", help="only restore Synapse file names in v1/*/csv (no login)")
    args = parser.parse_args()

    if args.fix_names:
        for group in [args.only] if args.only else list(CSV_FOLDERS):
            restore_names(group)
        return
    syn = login()
    if args.cart:
        download_cart(syn)
    else:
        download_csv_folders(syn, [args.only] if args.only else list(CSV_FOLDERS))


if __name__ == "__main__":
    main()
