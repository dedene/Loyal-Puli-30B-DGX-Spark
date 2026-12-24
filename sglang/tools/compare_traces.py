"""Compare private Puli writing traces without printing text or fingerprints."""

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import re


def valid(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{16}", value)


def read_trace(path):
    meta, plain, scored = map(json.loads, path.read_text().splitlines())
    settings = meta["settings"]
    label = f"{path.name} ({settings['SPEC']}, FP8={settings['PULI_DRAFT_FP8']})"
    for record, scores in ((plain, False), (scored, True)):
        rows = record["tokens"]
        if record["scores"] is not scores or not isinstance(rows, list) or not 0 < len(rows) <= 512:
            raise ValueError("invalid or empty token record")
        for row in rows:
            if not valid(row["id"]):
                raise ValueError("invalid token ID fingerprint")
            if scores:
                top, gap = row["top"], row["gap"]
                if not (isinstance(top, list) and len(top) >= 2 and all(map(valid, top))
                        and valid(row["chosen"]) and math.isfinite(gap) and gap >= 0):
                    raise ValueError("invalid token scores")
    return label, plain["tokens"], scored["tokens"]


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x["id"] != y["id"]), min(len(a), len(b)))


def describe(a, b):
    n = common(a, b)
    if n < min(len(a), len(b)):
        return f"first difference at token {n + 1}"
    if len(a) != len(b):
        return f"only a shared prefix of {n} tokens (lengths {len(a)}, {len(b)})"
    return f"identical over {n} recorded tokens"


def compare(left, right):
    _, a, sa = left
    _, b, sb = right
    result = f"plain: {describe(a, b)}; scored: {describe(sa, sb)}"
    i = common(a, b)
    if i == min(len(a), len(b)):
        return result
    if min(common(a, sa), common(b, sb)) <= i:
        return result + "; scores cannot explain this split"
    x, y = sa[i], sb[i]
    if x["chosen"] == y["chosen"]:
        return result + "; identical bytes for distinct IDs"
    mutual = x["chosen"] in y["top"][:2] and y["chosen"] in x["top"][:2]
    return result + f"; gaps {x['gap']:.6g}, {y['gap']:.6g} nats; mutual top two: {mutual}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    traces = []
    for path in parser.parse_args().files:
        try:
            traces.append(read_trace(path))
        except (OSError, KeyError, ValueError, TypeError, OverflowError) as error:
            parser.error(f"{path.name}: incomplete or invalid trace ({type(error).__name__})")
    for label, plain, scored in traces:
        print(f"{label} plain vs scored: {describe(plain, scored)}")
    for left, right in combinations(traces, 2):
        print(f"{left[0]} vs {right[0]}: {compare(left, right)}")


if __name__ == "__main__":
    main()
