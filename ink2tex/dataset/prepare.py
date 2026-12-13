"""Parse the two original UCI archives. Standard library plus gzip for .Z files."""

import gzip
import json
import subprocess
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVES = {
    "uji2.zip": "0881b522911b99d9922820289441b50fd3d307f71cd7f9cc70e86872424a5f90",
    "pendigits.zip": "1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64",
}


def archive(name):
    path = ROOT / "sources" / name
    if sha256(path.read_bytes()).hexdigest() != ARCHIVES[name]:
        raise ValueError(f"Source checksum mismatch for {name}")
    return ZipFile(path)


def uji_samples():
    with archive("uji2.zip") as source:
        lines = iter(source.read("ujipenchars2.txt").decode("utf8").splitlines())
    for line in lines:
        if not line.startswith("WORD "):
            continue
        _, label, session = line.split()
        who, repeat = session.split("-")
        writer = "uji2_" + who
        tag, number = next(lines).split()
        assert tag == "NUMSTROKES"
        paths = []
        for _ in range(int(number)):
            tag, count, mark, *raw = next(lines).split()
            assert tag == "POINTS" and mark == "#" and len(raw) == 2 * int(count)
            points = list(map(int, raw))
            paths.append(list(zip(points[::2], points[1::2], strict=False)))
        yield {
            "id": f"{writer}_{repeat}_{ord(label)}",
            "source": "uji2",
            "writer": writer,
            "official_split": "test" if who.startswith("tst") else "train",
            "label": label,
            "strokes": paths,
        }


def pen_samples():
    with archive("pendigits.zip") as source:
        for part, expected in [("tra", 7494), ("tes", 3498)]:
            packed = source.read(f"pendigits-orig.{part}.Z")
            text = subprocess.check_output(["gzip", "-dc"], input=packed).decode("ascii")
            check = source.read(f"pendigits.{part}").decode("ascii").splitlines()
            segments = text.split(".SEGMENT DIGIT")[1:]
            assert len(check) == len(segments) == expected
            for row, segment in enumerate(segments):
                lines = segment.splitlines()
                label = lines[0].split('"')[1]
                comment, digit, subject, number = lines[1].split()
                assert comment == ".COMMENT" and digit == label == check[row].split(",")[-1].strip()
                # Subject numbers start over in the official test file.
                writer = f"pen_{part}_{subject}"
                paths = []
                for line in lines[2:]:
                    if line.startswith(".PEN_DOWN"):
                        paths.append([])
                    elif line.strip() and not line.startswith("."):
                        x, y = map(int, line.split())
                        paths[-1].append((x, 500 - y))
                yield {
                    "id": f"{writer}_{number}",
                    "source": "pendigits",
                    "writer": writer,
                    "official_split": "test" if part == "tes" else "train",
                    "label": label,
                    "strokes": paths,
                }


def main():
    samples = list(uji_samples()) + list(pen_samples())
    assert len(samples) == len({s["id"] for s in samples}) == 22632
    counts = Counter((s["source"], s["official_split"]) for s in samples)
    assert counts == {
        ("uji2", "train"): 7760,
        ("uji2", "test"): 3880,
        ("pendigits", "train"): 7494,
        ("pendigits", "test"): 3498,
    }
    assert all(s["strokes"] and all(s["strokes"]) for s in samples)
    dest = ROOT / "glyphs.jsonl.gz"
    with gzip.GzipFile(str(dest) + ".tmp", "wb", mtime=0) as output:
        for sample in samples:
            line = json.dumps(sample, ensure_ascii=False, separators=(",", ":"))
            output.write((line + "\n").encode("utf-8"))
    Path(str(dest) + ".tmp").replace(dest)
    print(counts)


if __name__ == "__main__":
    main()
