"""Fetch the author's original R-CNN archives and verify their published checksums."""

import argparse
import hashlib
import json
import os
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ARCHIVES = {
    "models": (
        "https://dl.dropboxusercontent.com/s/og7ghmiken2olzh/r-cnn-release1-data.tgz",
        "758aff9fa51d830be3281f91a8b03126",
    ),
    "proposals": (
        "https://dl.dropboxusercontent.com/s/uf2i1y2oee7c6n1/r-cnn-release1-selective-search.tgz",
        "6cf6df219c1e514f64482f11d00bd0b4",
    ),
}
PREPROCESS_FILES = (
    (
        "https://raw.githubusercontent.com/BVLC/caffe/master/python/caffe/imagenet/ilsvrc_2012_mean.npy",
        "mean/ilsvrc_2012_mean.npy",
        "97eefba7e046ee097121ad18564329636d2f9c153b748c7313653cae8594a149",
    ),
    (
        "https://raw.githubusercontent.com/BVLC/caffe/master/models/bvlc_reference_caffenet/deploy.prototxt",
        "caffenet_deploy.prototxt",
        "922248a4d2f6aac1cc8e7e5dbd996cc2ecd3356480d67c198f6cf96b12311a04",
    ),
)


def checksum(path, algorithm="md5"):
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_preprocessing(root):
    files = []
    for url, relative_path, expected_sha256 in PREPROCESS_FILES:
        path = root / relative_path
        if not path.exists() or checksum(path, "sha256") != expected_sha256:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            with urlopen(url) as response, temporary.open("wb") as output:
                while block := response.read(1024 * 1024):
                    output.write(block)
            actual = checksum(temporary, "sha256")
            if actual != expected_sha256:
                raise RuntimeError(f"SHA256 mismatch for {path}: {actual} != {expected_sha256}")
            os.replace(temporary, path)
        files.append({"url": url, "path": str(path), "sha256": expected_sha256})
        print(f"Verified {path}: SHA256 {expected_sha256}", flush=True)
    (root / "preprocess_manifest.json").write_text(json.dumps({"files": files}, indent=2) + "\n")


def fetch_archive(url, expected_md5, directory, workers=32):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / url.rsplit("/", 1)[1]
    if path.exists() and checksum(path) == expected_md5:
        return path
    with urlopen(Request(url, method="HEAD")) as response:
        size = int(response.headers["Content-Length"])
    chunk_size = 8 * 1024 * 1024
    parts = directory / (path.name + ".parts")
    parts.mkdir(exist_ok=True)

    def fetch(index):
        start = index * chunk_size
        end = min(size, start + chunk_size) - 1
        part = parts / f"{index:05d}"
        if part.exists() and part.stat().st_size == end - start + 1:
            return part
        temporary = part.with_suffix(".tmp")
        attempts = 0
        while True:
            downloaded = temporary.stat().st_size if temporary.exists() else 0
            if downloaded == end - start + 1:
                break
            request = Request(url, headers={"Range": f"bytes={start + downloaded}-{end}"})
            try:
                with urlopen(request) as response:
                    expected_range = f"bytes {start + downloaded}-{end}/{size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                        raise RuntimeError(f"Invalid Content-Range for {expected_range}: "
                                           f"{response.headers.get('Content-Range')}")
                    with temporary.open("ab") as output:
                        for block in iter(lambda: response.read(1024 * 1024), b""):
                            output.write(block)
                if temporary.stat().st_size == end - start + 1:
                    break
                print(f"Resume range {index} after truncated HTTP body", flush=True)
            except (HTTPError, URLError, IncompleteRead, ConnectionError) as error:
                if isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                    raise
                attempts += 1
                delay = min(30, 2 ** min(attempts, 5))
                print(f"Retry range {index} after {type(error).__name__} in {delay}s", flush=True)
                time.sleep(delay)
        if temporary.stat().st_size != end - start + 1:
            raise RuntimeError(f"Incomplete range {start}-{end}")
        os.replace(temporary, part)
        return part

    count = (size + chunk_size - 1) // chunk_size
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for completed, future in enumerate(as_completed(pool.submit(fetch, i) for i in range(count)), 1):
            try:
                future.result()
            except Exception as error:
                print(f"Range failed: {type(error).__name__}: {error}", flush=True)
                raise
            if completed % 8 == 0 or completed == count:
                print(f"{path.name}: {completed}/{count} parts", flush=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as output:
        for index in range(count):
            with (parts / f"{index:05d}").open("rb") as part:
                for block in iter(lambda: part.read(1024 * 1024), b""):
                    output.write(block)
    actual = checksum(temporary)
    if actual != expected_md5:
        raise RuntimeError(f"MD5 mismatch for {path.name}: {actual} != {expected_md5}")
    os.replace(temporary, path)
    for part in parts.iterdir():
        part.unlink()
    parts.rmdir()
    print(f"Verified {path.name}: MD5 {actual}", flush=True)
    return path


def extract_required(path, root, kind):
    wanted = {"ilsvrc_2012_train_iter_310k"} if kind == "models" else {
        "voc_2007_train.mat", "voc_2007_val.mat", "voc_2007_trainval.mat", "voc_2007_test.mat",
    }
    results = []
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            basename = Path(member.name).name
            if not member.isfile() or basename not in wanted:
                continue
            destination = root / ("caffe_nets" if kind == "models" else "selective_search_boxes") / basename
            destination.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            with source, destination.open("wb") as output:
                while block := source.read(1024 * 1024):
                    output.write(block)
            results.append({"path": str(destination), "archive_member": member.name,
                            "size": destination.stat().st_size,
                            "sha256": checksum(destination, "sha256")})
            print(f"Extracted {destination}", flush=True)
    found = {Path(item["path"]).name for item in results}
    if found != wanted:
        raise RuntimeError(f"Missing archive members: {wanted - found}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=(*ARCHIVES, "mean"))
    parser.add_argument("--root", type=Path, default=Path("data/rcnn"))
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.kind == "mean":
        fetch_preprocessing(args.root)
        return
    url, md5 = ARCHIVES[args.kind]
    path = fetch_archive(url, md5, args.root / "archives", args.workers)
    files = extract_required(path, args.root, args.kind)
    manifest = {"url": url, "archive_md5": md5, "files": files}
    (args.root / f"{args.kind}_manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
