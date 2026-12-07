"""Download the original VOC2007 archives and verify their published MD5 hashes."""

import argparse
import hashlib
import json
import shutil
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ARCHIVES = {
    "VOCtrainval_06-Nov-2007.tar": (460032000, "c52e279531787c972589f7e41ab4ae64"),
    "VOCtest_06-Nov-2007.tar": (451020800, "b6e924de25625d8de591ea690078ad9f"),
}
OFFICIAL = "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/"
MIRROR = "https://data.pjreddie.com/files/"


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(root, filename, size, checksum, workers):
    archive = root / "archives" / filename
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists() and md5(archive) == checksum:
        return archive
    parts = archive.parent / (filename + ".parts")
    parts.mkdir(exist_ok=True)
    chunk = 8 * 1024 * 1024
    bounds = [(start, min(start + chunk, size) - 1) for start in range(0, size, chunk)]

    def fetch(index):
        start, end = bounds[index]
        part = parts / f"{index:04d}"
        if part.exists() and part.stat().st_size == end - start + 1:
            return
        temporary = part.with_suffix(".tmp")
        attempt = 0
        while True:
            offset = temporary.stat().st_size if temporary.exists() else 0
            if offset == end - start + 1:
                break
            request = Request(MIRROR + filename,
                              headers={"Range": f"bytes={start + offset}-{end}",
                                       "User-Agent": "curl/8.5.0"})
            try:
                with urlopen(request) as response:
                    expected = f"bytes {start + offset}-{end}/{size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise RuntimeError(f"Invalid Range response for {filename} part {index}")
                    with temporary.open("ab") as stream:
                        while block := response.read(1024 * 1024):
                            stream.write(block)
            except (HTTPError, URLError, IncompleteRead, ConnectionError) as error:
                if isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                    raise
                print(f"Retrying {filename} part {index}", flush=True)
                attempt += 1
                time.sleep(min(30, 2 ** min(attempt, 5)))
        temporary.replace(part)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, i) for i in range(len(bounds))]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            print(f"{filename}: {done}/{len(bounds)} parts", flush=True)
    temporary = archive.with_suffix(".tar.partial")
    with temporary.open("wb") as stream:
        for i in range(len(bounds)):
            with (parts / f"{i:04d}").open("rb") as part:
                shutil.copyfileobj(part, stream)
    actual = md5(temporary)
    if actual != checksum:
        raise RuntimeError(f"MD5 mismatch: {filename}: {actual} != {checksum}")
    temporary.replace(archive)
    shutil.rmtree(parts)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--split", choices=("trainval", "test", "all"), default="all")
    args = parser.parse_args()
    selected = ARCHIVES.items()
    if args.split != "all":
        prefix = "VOCtrainval" if args.split == "trainval" else "VOCtest"
        selected = [(name, value) for name, value in selected if name.startswith(prefix)]
    for filename, (size, checksum) in selected:
        archive = download(args.root, filename, size, checksum, args.workers)
        print(f"Verified {filename}: MD5 {checksum}", flush=True)
        with tarfile.open(archive) as tar:
            tar.extractall(args.root, filter="data")
        print(f"Extracted {filename}", flush=True)
    dataset = args.root / "VOCdevkit" / "VOC2007"
    splits = {}
    for split in ("train", "val", "trainval", "test"):
        path = dataset / "ImageSets" / "Main" / f"{split}.txt"
        if path.exists():
            ids = path.read_text().split()
            for image_id in ids:
                for folder, extension in (("JPEGImages", ".jpg"), ("Annotations", ".xml")):
                    if not (dataset / folder / (image_id + extension)).is_file():
                        raise FileNotFoundError(f"Missing {image_id} in {folder}")
            splits[split] = len(ids)
    manifest = {"dataset": "PASCAL VOC 2007", "root": str(dataset.resolve()), "splits": splits,
                "archives": [{"filename": name, "bytes": size, "md5": checksum,
                              "official_url": OFFICIAL + name, "download_url": MIRROR + name}
                             for name, (size, checksum) in ARCHIVES.items()
                             if (args.root / "archives" / name).exists()]}
    (args.root / "voc2007_sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
