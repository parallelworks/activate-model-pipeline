"""Append-only JSONL log in which every line carries the SHA-256 of the line before it.

Changing, removing or reordering a line breaks the chain from that point on, and verify() names
the first line that does not fit. A signer can be supplied to sign each line with a local key.
The module uses the standard library only, so every stage environment can import it.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64


def _body(entry: dict) -> bytes:
    """The bytes a line's hash and signature cover: the entry without its signature, keys sorted."""
    return json.dumps({k: v for k, v in entry.items() if k != "sig"}, sort_keys=True, separators=(",", ":")).encode()


class AuditLog:
    def __init__(self, path, signer=None):
        self.path, self.signer = Path(path), signer

    def _last_hash(self) -> str:
        if not self.path.exists():
            return GENESIS
        lines = [x for x in self.path.read_text().splitlines() if x.strip()]
        return hashlib.sha256(lines[-1].encode()).hexdigest() if lines else GENESIS

    def append(self, event: dict, when: str = None) -> dict:
        entry = {"ts": when or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "prev": self._last_hash(), "event": event}
        if self.signer:
            entry["sig"] = self.signer(_body(entry))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")
        return entry


def verify(path, verifier=None, require_signature=True) -> dict:
    """Check the chain, and each signature when a verifier is given.

    With a verifier, every line must carry a valid signature. A host that holds the public key
    only appends unsigned lines, so a check on such a log passes require_signature=False: a
    signature that is present must still verify, and the count of unsigned lines is returned.

    Returns {"ok", "lines", "first_bad_line", "reason"}, plus "unsigned_lines" when a verifier
    is given; line numbers count from 1.
    """
    prev, n, unsigned = GENESIS, 0, 0

    def result(ok, bad=None, reason=""):
        out = {"ok": ok, "lines": n, "first_bad_line": bad, "reason": reason}
        if verifier:
            out["unsigned_lines"] = unsigned
        return out

    for n, line in enumerate((x for x in Path(path).read_text().splitlines() if x.strip()), 1):
        try:
            entry = json.loads(line)
        except ValueError:
            return result(False, n, "not JSON")
        if not isinstance(entry, dict) or entry.get("prev") != prev:
            return result(False, n, "previous-line hash does not match")
        if verifier:
            if "sig" not in entry:
                unsigned += 1
                if require_signature:
                    return result(False, n, "signature missing")
            elif not verifier(_body(entry), entry["sig"]):
                return result(False, n, "signature invalid")
        prev = hashlib.sha256(line.encode()).hexdigest()
    return result(True)
