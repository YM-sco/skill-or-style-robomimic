"""Fetch the original low-dimensional Multi-Human files when absent."""
import json
import subprocess
from tempfile import NamedTemporaryFile

from base import DATA, ROOT, check, digest, verify


def validate(path, item):
    check(path.stat().st_size == item["bytes"] and digest(path) == item["sha256"],
          f"Unexpected size or SHA-256 for {path}. Check sources.json.")


if __name__ == "__main__":
    verify()
    for item in json.loads((ROOT / "sources.json").read_text()):
        path = DATA / item["task"] / "mh" / "low_dim.hdf5"
        if path.exists():
            validate(path, item)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp_path = path.parent / tmp.name
            try:
                subprocess.run(["curl", "--fail", "--location", "--retry", "3",
                                "--proto", "=https", "--output", str(tmp_path),
                                item["source"]], check=True)
                validate(tmp_path, item)
                tmp_path.replace(path)
            finally:
                tmp_path.unlink(missing_ok=True)
        print(item["task"], "verified", item["bytes"], "bytes")
