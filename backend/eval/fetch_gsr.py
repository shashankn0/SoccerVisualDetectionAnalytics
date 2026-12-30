"""Fetch chosen SN-GSR clips by HTTP range: full split zips are 9-11 GB
GPL-3.0; python eval/fetch_gsr.py --split test --list shows clips
Download: add --sequences SNGS-116 --stride 5
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import requests

BASE = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/main/{split}.zip"
OUT = Path(__file__).resolve().parent.parent / "datasets" / "sn-gsr"
MAX_MEMBER_BYTES = 200 * 1024 * 1024


class HttpFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP range requests"""

    def __init__(self, url):
        self.session = requests.Session()
        head = self.session.head(url, allow_redirects=True, timeout=60)
        head.raise_for_status()
        self.url, self.size, self.pos = head.url, int(head.headers["Content-Length"]), 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        r = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=120)
        r.raise_for_status()
        data = r.content
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def write_member(zf, member, target):
    if member.file_size > MAX_MEMBER_BYTES:
        raise ValueError(f"zip member exceeds {MAX_MEMBER_BYTES} bytes: {member.filename} ({member.file_size})")
    if target.exists() and target.stat().st_size == member.file_size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(zf.read(member))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--sequences", nargs="*", default=[])
    ap.add_argument("--stride", type=int, default=1, help="keep every Nth frame")
    args = ap.parse_args()

    # Buffer reads to reduce the number of HTTP range requests
    zf = zipfile.ZipFile(io.BufferedReader(HttpFile(BASE.format(split=args.split)), buffer_size=4 * 2**20))
    members = zf.infolist()
    seqs = sorted({m.filename.split("/")[0] for m in members if m.filename.startswith("SNGS-")})
    if args.list:
        print(f"{args.split}: {len(seqs)} sequences:", " ".join(seqs))
        return
    for seq in args.sequences:
        if seq not in seqs:
            raise SystemExit(f"{seq} not in {args.split}")
        for m in members:
            parts = m.filename.split("/")
            if parts[0] != seq or m.is_dir():
                continue
            if m.filename.endswith(".jpg") and (int(Path(m.filename).stem) - 1) % args.stride:
                continue
            target = (OUT / args.split / Path(*parts)).resolve()
            if not target.is_relative_to((OUT / args.split).resolve()):
                continue  # Block ../ and drive letters: the archive is downloaded
            write_member(zf, m, target)
        print("fetched", seq)


if __name__ == "__main__":
    main()
