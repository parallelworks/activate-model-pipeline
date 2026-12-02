"""File checks for intake: what each downloaded file is, judged by its content, and two file scanners.

The intake rules decide by file name: safetensors weights are required and pickle-format suffixes
are refused. A name proves nothing about content, so this module adds two checks.

Format check (standard library only). Every file is read at its first bytes and compared with the
signatures of formats that can run code when a loader opens them (pickle, zip and PyTorch archives,
HDF5, NumPy, gzip, executables). Every `.safetensors` file must parse as safetensors: a length, a
JSON header, and tensor byte ranges that tile the data section with no gap and no overlap. Every
`.json` file must parse as JSON and every `.parquet` file must carry the Parquet magic at both ends.

Scanners. modelscan and picklescan run as command-line tools from their own environment
(envs/scan) over each directory. Before the scan each tool is run on a positive control, a pickle
that names `posix.system` and is never loaded, and a tool that does not flag the control is
reported as a problem. On a repository that holds only safetensors and text both tools find no file
they can scan, so the format check above carries the weight and the scanners confirm that no file
of a format they know is present.

Nothing in this module loads a model file with a deserializer.
"""
import json
import struct
import subprocess
import tempfile
from pathlib import Path

HUB_BOOKKEEPING = (".cache", "huggingface")
MAX_HEADER_BYTES = 100 * 1024 * 1024   # the limit the safetensors reference implementation applies
DTYPE_BITS = {"BOOL": 8, "U8": 8, "I8": 8, "U16": 16, "I16": 16, "F16": 16, "BF16": 16, "U32": 32, "I32": 32, "F32": 32,
              "U64": 64, "I64": 64, "F64": 64, "F8_E4M3": 8, "F8_E5M2": 8}

# First bytes of formats whose loaders can execute code, or of executables themselves.
SIGNATURES = (
    (b"PK\x03\x04", "zip archive (also PyTorch and NumPy archives)"),
    (b"\x89HDF\r\n\x1a\n", "HDF5"),
    (b"\x93NUMPY", "NumPy array file"),
    (b"\x1f\x8b", "gzip stream"),
    (b"\x7fELF", "ELF executable or shared object"),
    (b"#!", "script with an interpreter line"),
)
# A pickle that names a module the old way, as the positive control does: GLOBAL 'posix system'.
CONTROL_PICKLE = b"cposix\nsystem\n(S'echo scanner-positive-control'\ntR."


def content_kind(head: bytes):
    """Name the code-capable format the first bytes belong to, or None."""
    for magic, kind in SIGNATURES:
        if head.startswith(magic):
            return kind
    if len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5:
        return "pickle (protocol 2 or later)"
    return None


def _no_duplicates(pairs):
    """A header that names one tensor twice reads differently in different parsers, so it is refused."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate key")
    return out


def safetensors_problems(path) -> list:
    """Problems that stop a file from being valid safetensors. An empty list means it parses.

    Checks follow the published format: an 8-byte little-endian header length, a JSON object, and for
    every tensor a known dtype, a shape, and a byte range whose length is shape times dtype width. The
    ranges must tile the data section exactly, which leaves no room for bytes outside a tensor."""
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            return ["shorter than the 8-byte header length"]
        n = struct.unpack("<Q", raw)[0]
        if n > MAX_HEADER_BYTES or n > size - 8:
            return [f"header length {n} is not plausible for a file of {size} bytes"]
        try:
            header = json.loads(f.read(n).decode("utf-8"), object_pairs_hook=_no_duplicates)
        except (UnicodeDecodeError, ValueError) as e:
            return [f"header is not JSON with unique keys: {type(e).__name__}"]
    if not isinstance(header, dict):
        return ["header is not a JSON object"]
    out, ranges, data = [], [], size - 8 - n
    meta = header.get("__metadata__", {})
    if not isinstance(meta, dict) or any(not isinstance(v, str) for v in meta.values()):
        out.append("__metadata__ is not a map of strings")
    for name, t in header.items():
        if name == "__metadata__":
            continue
        try:
            dtype, shape, (begin, end) = t["dtype"], t["shape"], t["data_offsets"]
            count = 1
            for d in shape:
                if not isinstance(d, int) or d < 0:
                    raise ValueError
                count *= d
            if dtype not in DTYPE_BITS:
                out.append(f"{name}: unknown dtype {dtype}")
            elif not 0 <= begin <= end <= data or end - begin != count * DTYPE_BITS[dtype] // 8:
                out.append(f"{name}: byte range does not match its shape and dtype")
            ranges.append((begin, end))
        except (KeyError, TypeError, ValueError):
            out.append(f"{name}: entry is not a tensor description")
    position = 0
    for begin, end in sorted(ranges):
        if begin != position:
            out.append(f"tensor data has a gap or an overlap at byte {position}")
            break
        position = end
    else:
        if position != data:
            out.append(f"{data - position} bytes of the data section belong to no tensor")
    return out[:10]


def check_file(path) -> list:
    """Problems with one file, judged by content."""
    path = Path(path)
    with path.open("rb") as f:
        head = f.read(16)
    name = path.name
    if name.endswith(".safetensors"):
        return [f"not valid safetensors: {p}" for p in safetensors_problems(path)]
    kind = content_kind(head)
    if kind:
        return [f"content is {kind}"]
    if name.endswith(".json"):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, ValueError):
            return ["not valid JSON"]
    if name.endswith(".parquet"):
        with path.open("rb") as f:
            f.seek(max(path.stat().st_size - 4, 0))
            tail = f.read(4)
        if head[:4] != b"PAR1" or tail != b"PAR1":
            return ["not a Parquet file"]
    return []


def check_dir(root) -> dict:
    """Format check over every file under root, apart from the Hub client's download bookkeeping."""
    root = Path(root)
    files = [p for p in sorted(root.rglob("*")) if p.is_file() and p.relative_to(root).parts[:2] != HUB_BOOKKEEPING]
    problems = [f"{p.relative_to(root)}: {msg}" for p in files for msg in check_file(p)]
    return {"files": len(files), "safetensors_parsed": sum(1 for p in files if p.name.endswith(".safetensors")),
            "problems": problems}


def _run(args, timeout=1800):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"{type(e).__name__}: {e}"


def parse_picklescan(code, text) -> dict:
    """picklescan prints a summary and exits 0 (clean), 1 (a dangerous import was found) or 2 (error)."""
    counts = {}
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key in ("Scanned files", "Infected files", "Dangerous globals", "Suspicious globals") and value.strip().isdigit():
            counts[key] = int(value)
    found = [ln.strip() for ln in text.splitlines() if "FOUND" in ln]
    ok = code in (0, 1) and "Scanned files" in counts
    return {"exit_code": code, "scanned": counts.get("Scanned files"), "issues": counts.get("Infected files", 0) if ok else None,
            "findings": found[:20], "error": None if ok else text.strip()[-300:] or "no output"}


def parse_modelscan(code, report) -> dict:
    """modelscan writes a JSON report and exits 0 (clean), 1 (issues), 3 (no file it can scan); 2 and 4 are errors."""
    ok = code in (0, 1, 3) and isinstance(report, dict) and "summary" in report
    if not ok:
        return {"exit_code": code, "scanned": None, "issues": None, "findings": [], "error": "scan failed or wrote no report"}
    errors = report.get("errors") or []
    return {"exit_code": code, "scanned": report["summary"].get("scanned", {}).get("total_scanned", 0),
            "issues": report["summary"].get("total_issues", 0),
            "findings": [f"{i.get('source')}: {i.get('description')} ({i.get('severity')})" for i in report.get("issues", [])][:20],
            "error": json.dumps(errors)[:300] if errors else None}


def scan_picklescan(bin_dir, path) -> dict:
    return parse_picklescan(*_run([str(Path(bin_dir) / "picklescan"), "-p", str(path)]))


def scan_modelscan(bin_dir, path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "report.json"
        code, _ = _run([str(Path(bin_dir) / "modelscan"), "scan", "-p", str(path), "-r", "json", "-o", str(out)])
        try:
            report = json.loads(out.read_text())
        except (OSError, ValueError):
            report = None
    return parse_modelscan(code, report)


SCANNERS = {"modelscan": scan_modelscan, "picklescan": scan_picklescan}


def tool_version(bin_dir, package):
    code, text = _run([str(Path(bin_dir) / "python"), "-I", "-c",
                       f"import importlib.metadata as m; print(m.version('{package}'))"], timeout=60)
    return text.strip() if code == 0 else None


def run_scanners(bin_dir, dirs: dict, names=("modelscan", "picklescan")) -> dict:
    """Run each scanner on a positive control and then on every directory. dirs maps a label to a path.

    Returns {"tools": [...], "findings": [...], "problems": [...]}. A finding is a file a scanner
    flagged. A problem is a scan that cannot be relied on: a missing tool, a control that was not
    flagged, or a scan error."""
    tools, findings, problems = [], [], []
    for name in names:
        scan = SCANNERS[name]
        tool = {"tool": name, "version": tool_version(bin_dir, name), "control_flagged": False, "directories": {}}
        tools.append(tool)
        if not (Path(bin_dir) / name).exists():
            problems.append(f"{name}: not installed in {Path(bin_dir).parent.name}; run setup_envs.sh")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "control.pkl").write_bytes(CONTROL_PICKLE)
            control = scan(bin_dir, tmp)
        tool["control_flagged"] = bool(control["issues"])
        if not tool["control_flagged"]:
            problems.append(f"{name}: did not flag the positive control, so its results are not relied on")
            continue
        for label, path in dirs.items():
            result = scan(bin_dir, path)
            result["findings"] = [f.replace(str(path) + "/", "") for f in result["findings"]]   # paths inside the directory
            tool["directories"][label] = result
            if result["error"]:
                problems.append(f"{name}: {label}: {result['error']}")
            elif result["issues"]:
                findings.append(f"{name}: {label}: {result['issues']} file(s) flagged: {result['findings']}")
    return {"tools": tools, "findings": findings, "problems": problems}


def intake_checks(format_dirs: dict, scan_dirs: dict, bin_dir, scanners) -> dict:
    """The file check record for intake. Each argument maps a label to a directory.

    format_dirs get the format check and the scanners; scan_dirs (quarantined repository code) get
    the scanners only, since code files are expected there. `findings` reject the intake and
    `problems` send it to review."""
    fmt = {label: check_dir(path) for label, path in format_dirs.items()}
    scan = run_scanners(bin_dir, {**format_dirs, **scan_dirs}, tuple(scanners)) if scanners \
        else {"tools": [], "findings": [], "problems": []}
    return {"format": fmt, "scanners": scan["tools"],
            "findings": [f"{label}: {p}" for label, r in fmt.items() for p in r["problems"]] + scan["findings"],
            "problems": scan["problems"]}


def summary_lines(fc: dict) -> list:
    """Two short statements of a file check record, for the report and the bill of materials."""
    files = sum(r["files"] for r in fc["format"].values())
    parsed = sum(r["safetensors_parsed"] for r in fc["format"].values())
    bad = sum(len(r["problems"]) for r in fc["format"].values())
    tools = ", ".join(f"{t['tool']} {t['version']} (control {'flagged' if t['control_flagged'] else 'not flagged'})"
                      for t in fc["scanners"]) or "none run"
    flagged = sum(r["issues"] or 0 for t in fc["scanners"] for r in t["directories"].values())
    return [f"{files} files checked by content, {parsed} safetensors files parsed, {bad} problems",
            f"scanners: {tools}; {flagged} files flagged"]
