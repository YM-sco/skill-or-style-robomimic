"""Report numeric drift from the training tables without changing any fit."""
from math import isclose

from base import ROOT, OUT, read, verify


def close(left, right):
    if left == right:
        return True
    try:
        return isclose(float(left), float(right), rel_tol=1e-6, abs_tol=1e-8)
    except ValueError:
        return False


def compare(path):
    where = ROOT / "followup" if path.stem in ("s1", "s2") else OUT
    ref = read(path.stem, path.parent)
    got = read(path.stem, where)
    if len(ref) != len(got) or ref[0].keys() != got[0].keys():
        return "shape or fields changed"
    for line, (a, b) in enumerate(zip(ref, got), start=2):
        for key in a:
            if not close(a[key], b[key]):
                return f"line {line}, {key}: expected {a[key]}, got {b[key]}"
    return None


if __name__ == "__main__":
    verify()
    files = sorted((ROOT / "reference/train").glob("*.csv"))
    drift = 0
    for path in files:
        result = compare(path)
        print(path.name, result or "OK")
        drift += result is not None
    if drift:
        raise SystemExit(f"{drift} summary files differ. Inspect the first mismatch per file above.")
    print(f"All {len(files)} training summaries match the archived results.")
