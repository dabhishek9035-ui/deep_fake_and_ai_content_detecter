"""Fetch the pinned Qwen files via resumable HTTPS ranges, without Xet or a login."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from http.client import HTTPException
from pathlib import Path
import random
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .data import MODEL, REVISION

DEST = Path(__file__).resolve().parents[2] / "runs" / "humanizer" / "qwen-base"
# SHA-256 for LFS objects, Git blob ID for regular files at REVISION.
FILES = {
    "LICENSE": (11343, "6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
    "config.json": (727, "6988f134db143052042f2bd6e0c897bc6a605189"),
    "generation_config.json": (238, "432531a002c181a19de338313d2375e9d7494d7e"),
    "merges.txt": (1671839, "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0"),
    "model.safetensors.index.json": (32819, "4747b0297d3109f14db49886972e3369c9a00b2a"),
    "tokenizer.json": (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "tokenizer_config.json": (9377, "51c1be0d9192e7f6e6596de71d0f07d58fbc32ac"),
    "vocab.json": (2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
    "model-00003-of-00003.safetensors": (99630640, "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d"),
    "model-00001-of-00003.safetensors": (3957900840, "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6"),
    "model-00002-of-00003.safetensors": (3987450520, "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1"),
}
BLOCK = 10 * 1024**2
RETRIES = 12


def valid(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    h = hashlib.sha256() if len(expected) == 64 else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        while chunk := f.read(2**20):
            h.update(chunk)
    return h.hexdigest() == expected


def fetch_piece(name, size, offset, partial):
    """Retry from the next unwritten byte. Only a complete piece gets a receipt."""
    end = min(size, offset + BLOCK)
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
    for attempt in range(RETRIES):
        try:
            headers = {"Accept-Encoding": "identity", "User-Agent": "Verity-local-model-setup/2"}
            if size > BLOCK:
                headers["Range"] = f"bytes={offset}-{end - 1}"
            with urlopen(Request(url, headers=headers), timeout=65) as response:
                if not response.geturl().startswith("https://"):
                    raise ValueError("Insecure redirect")
                if size > BLOCK:
                    expected = f"bytes {offset}-{end - 1}/{size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise OSError("Server did not return the requested range")
                with partial.open("r+b") as out:
                    out.seek(offset)
                    while offset < end:
                        data = response.read(min(256 * 1024, end - offset))
                        if not data:
                            raise OSError("Interrupted download")
                        out.write(data)
                        offset += len(data)
            return
        except (OSError, EOFError, HTTPException) as error:
            if isinstance(error, HTTPError) and error.code in (401, 404):
                raise RuntimeError(f"Cannot access {name} (HTTP {error.code})") from error
            if attempt + 1 == RETRIES:
                raise RuntimeError(f"Retry setup to resume {name} at byte {offset}") from error
            if size <= BLOCK:
                offset = 0
            print(f"Retry {attempt + 1} at byte {offset} ({type(error).__name__})", flush=True)
            time.sleep(min(30, 2**attempt) + random.random())


def seed_partial(tmp, log, cache, size, expected):
    """Reuse whole blocks left behind by an interrupted Hugging Face transfer."""
    with tmp.open("xb") as out, log.open("w") as journal:
        for previous in cache.glob(f"*.{expected}.*.incomplete"):
            blocks = min(size, previous.stat().st_size) // BLOCK
            if blocks:
                with previous.open("rb") as source:
                    for i in range(blocks):
                        data = source.read(BLOCK)
                        if len(data) < BLOCK:
                            break
                        out.write(data)
                        print(i * BLOCK, file=journal)
                break


def fill_missing(name, size, tmp, log, workers):
    done = set()
    if log.exists():
        done = {int(line) for line in log.read_text().splitlines() if line.isdigit()}
    length = tmp.stat().st_size
    missing = [off for off in range(0, size, BLOCK)
               if off not in done or length < min(size, off + BLOCK)]
    initial = size - sum(min(size - off, BLOCK) for off in missing)
    total = initial
    start = time.monotonic()
    print(f"Resuming {name} at {initial/1e6:.1f} MB of {size/1e6:.1f} MB", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool, log.open("a") as journal:
        pending = {pool.submit(fetch_piece, name, size, off, tmp): off for off in missing}
        try:
            for count, future in enumerate(as_completed(pending), 1):
                future.result()
                off = pending[future]
                total += min(size - off, BLOCK)
                print(off, file=journal, flush=True)
                if count == 1 or count % 5 == 0 or total == size:
                    rate = (total - initial) / 1e6 / max(time.monotonic() - start, .01)
                    print(f"{name} {total/1e6:.1f}/{size/1e6:.1f} MB, {rate:.2f} MB/s", flush=True)
        finally:
            for future in pending:
                future.cancel()


def download(workers, verify_only=False):
    if not verify_only:
        DEST.mkdir(exist_ok=True, parents=True)
    cache = DEST / ".cache" / "huggingface" / "download"
    for name, (size, expected) in FILES.items():
        path = DEST / name
        if valid(path, size, expected):
            print("Verified", name, flush=True)
            continue
        if verify_only or path.exists():
            raise ValueError(f"Missing or incorrect file: {path}")
        tmp = DEST / (name + ".partial")
        log = DEST / (name + ".ranges")
        if not tmp.exists():
            seed_partial(tmp, log, cache, size, expected)
        fill_missing(name, size, tmp, log, workers)
        if not valid(tmp, size, expected):
            log.write_text("")
            raise ValueError(f"Checksum mismatch for {name}. Run again to retry all blocks.")
        tmp.rename(path)
        log.unlink(missing_ok=True)
        print("Verified", name, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=10, choices=range(1, 25))
    cli.add_argument("--verify-only", action="store_true", help="Check local files without network access")
    args = cli.parse_args()
    download(args.workers, args.verify_only)
