"""Fetch training recordings from a speaker, through its own web server (no second server needed).

    python training/sync.py 192.168.1.120
    python training/sync.py 192.168.1.120 --kinds wakes false_positives
    python training/sync.py raspberrypi.mynet --port 8000

Copies each of the speaker's recording folders (positives, false_positives, wakes) into the same
folder under training/training_data/recordings/ here. Files already here are skipped, so running it
again only fetches what is new.
"""
import argparse
import os

import requests

LOCAL_ROOT = "training/training_data/recordings"


def fetch(host: str, port: int, kinds: list[str] | None):
    base_url = f"http://{host}:{port}"
    listing = requests.get(f"{base_url}/recordings", timeout=30)
    listing.raise_for_status()
    for kind, folder in listing.json().items():
        if kinds and kind not in kinds:
            continue
        dest_dir = os.path.join(LOCAL_ROOT, kind)
        os.makedirs(dest_dir, exist_ok=True)
        fetched = 0
        for clip in folder["clips"]:
            dest = os.path.join(dest_dir, clip["name"])
            if os.path.exists(dest):
                continue
            resp = requests.get(f"{base_url}/recordings/{kind}/{clip['name']}", timeout=30)
            resp.raise_for_status()
            with open(dest, "wb") as fh:
                fh.write(resp.content)
            fetched += 1
            print(f"fetched {dest}")
        print(f"{kind}: {folder['total']} on the speaker, {fetched} new")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("host", help="the speaker's ip address or hostname")
    parser.add_argument("--port", type=int, default=8000, help="the speaker's web server port")
    parser.add_argument("--kinds", nargs="+", help="only these folders: positives, false_positives, wakes")
    args = parser.parse_args()
    fetch(args.host, args.port, args.kinds)
