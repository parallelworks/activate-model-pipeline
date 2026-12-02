"""Name the tensors that differ between two weight files of the same layout.

  diff_weights.py A.safetensors B.safetensors
  diff_weights.py A.gguf B.gguf

Prints the number of tensors, the names that differ and whether the bytes outside the tensor data
(header and metadata) are the same. Used to confirm that an edit changed only what it names.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # under `python -I` the script's directory is not on the path
import edit  # noqa: E402


def chunks(path, spans):
    with open(path, "rb") as f:
        for name, begin, size in spans:
            f.seek(begin)
            yield name, f.read(size)


def spans(path):
    if path.endswith(".gguf"):
        t = edit.gguf_tensors(path)
        return [(n, int(x.data_offset), int(x.n_bytes)) for n, x in sorted(t.items())]
    header, start = edit.read_header(path)
    return [(k, start + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
            for k, v in sorted(header.items()) if k != "__metadata__"]


def main(a, b):
    sa, sb = spans(a), spans(b)
    if [(n, o, s) for n, o, s in sa] != [(n, o, s) for n, o, s in sb]:
        raise SystemExit("the two files do not have the same tensor layout")
    differ = [n for (n, x), (_, y) in zip(chunks(a, sa), chunks(b, sb)) if x != y]
    first = min(o for _, o, _ in sa)
    with open(a, "rb") as fa, open(b, "rb") as fb:
        same_header = fa.read(first) == fb.read(first)
    print(json.dumps({"tensors": len(sa), "differ": len(differ), "names": differ, "header_identical": same_header}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
