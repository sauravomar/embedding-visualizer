"""Rebuilds data/merges.js and data/vectors.js.

    pip install numpy msgpack
    python tools/build_data.py vocab.bpe en_core_web_md-3.7.1-py3-none-any.whl

vocab.bpe: GPT-2 merges, for example from the npm package gpt-3-encoder.
The wheel: https://github.com/explosion/spacy-models/releases
"""

import base64
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import msgpack
import numpy as np

DIMS = 100
OUT = Path(__file__).resolve().parent.parent / "data"
MASK = (1 << 64) - 1


def spacy_hash(text: str) -> int:
    """MurmurHash64A with seed 1, which is how spaCy names its strings."""
    data, m = text.encode(), 0xC6A4A7935BD1E995
    h = (1 ^ (len(data) * m)) & MASK
    end = len(data) // 8 * 8
    for i in range(0, end, 8):
        k = int.from_bytes(data[i : i + 8], "little") * m & MASK
        k = (k ^ (k >> 47)) * m & MASK
        h = (h ^ k) * m & MASK
    if data[end:]:
        h = (h ^ int.from_bytes(data[end:], "little")) * m & MASK
    h = (h ^ (h >> 47)) * m & MASK
    return h ^ (h >> 47)


def main(merges_path: str, wheel_path: str) -> None:
    OUT.mkdir(exist_ok=True)
    lines = Path(merges_path).read_text(encoding="utf-8").strip().split("\n")[1:]
    (OUT / "merges.js").write_text(
        "globalThis.GPT2_MERGES = " + json.dumps("\n".join(lines), ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )

    wheel = zipfile.ZipFile(wheel_path)
    folder = next(n for n in wheel.namelist() if n.endswith("vocab/vectors"))[: -len("vectors")]
    table = np.load(io.BytesIO(wheel.read(folder + "vectors")), allow_pickle=False)
    rows = msgpack.unpackb(wheel.read(folder + "key2row"), strict_map_key=False)
    names = {spacy_hash(s): s for s in json.loads(wheel.read(folder + "strings.json"))}

    # The first len(table) keys own a row each; later keys borrow the nearest row.
    owners = [names.get(key) for key in list(rows)[: len(table)]]
    chosen = {}
    for row, name in enumerate(owners):
        if name and re.fullmatch(r"[A-Za-z]+", name) and (len(name) > 1 or name in "aI"):
            word = name.lower()
            if word not in chosen or (name == word and owners[chosen[word]] != word):
                chosen[word] = row
    words = sorted(chosen, key=chosen.get)
    full = table[[chosen[w] for w in words]].astype(np.float64)
    full /= np.linalg.norm(full, axis=1, keepdims=True)

    # Shrink 300 numbers to DIMS with SVD, then store each as one byte.
    _, _, axes = np.linalg.svd(full, full_matrices=False)
    small = full @ axes[:DIMS].T
    small /= np.linalg.norm(small, axis=1, keepdims=True)
    scale = float(np.abs(small).max() / 127)
    packed = np.round(small / scale).astype(np.int8)

    rng = np.random.default_rng(0)
    a, b = rng.integers(0, len(words), (2, 20000))
    unit = packed / np.linalg.norm(packed, axis=1, keepdims=True)
    fit = np.corrcoef((full[a] * full[b]).sum(1), (unit[a] * unit[b]).sum(1))[0, 1]
    print(f"{len(words)} words, {DIMS} numbers each, similarity correlation {fit:.3f}")

    data = {
        "dims": DIMS,
        "scale": scale,
        "words": " ".join(words),
        "bytes": base64.b64encode(packed.tobytes()).decode(),
    }
    (OUT / "vectors.js").write_text(
        "globalThis.WORD_VECTORS = " + json.dumps(data) + ";\n", encoding="utf-8"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
