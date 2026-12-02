"""Local key handling and directory signatures for the release stage and the monitoring check.

Two mechanisms, both offline and both using a local EC P-256 key pair:

  directory signatures  OpenSSF model-signing in key mode, run from envs/signing as a subprocess.
                        The signature covers a SHA-256 of every file under the directory, so a
                        changed, added or removed file fails verification.
  log line signatures   the openssl command over the bytes of one audit-log line.

Key mode ties a signature to a key pair and to nothing else. The prototype generates the pair on
the resource. A deployment supplies its organization's key, keeps the private half off the
serving hosts, and distributes the public half and its fingerprint by a separate path.

The module uses the standard library only.
"""
import base64
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPENSSL = shutil.which("openssl") or "/usr/bin/openssl"
MODEL_SIGNING = [str(ROOT / "envs" / "signing" / "bin" / "python"), "-m", "model_signing"]


def _run(cmd, data=None):
    return subprocess.run(cmd, input=data, capture_output=True, timeout=3600)


def public_path(private) -> Path:
    return Path(private).with_suffix(".pub")


def ensure_key(private):
    """Return (private, public, created). Generates the pair when the private key is missing."""
    private = Path(private)
    public, created = public_path(private), False
    if not private.exists():
        private.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(private.parent, 0o700)
        r = _run([OPENSSL, "ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(private)])
        if r.returncode:
            raise RuntimeError(f"key generation failed: {r.stderr.decode()[:200]}")
        os.chmod(private, 0o600)
        created = True
    if not public.exists():
        r = _run([OPENSSL, "ec", "-in", str(private), "-pubout", "-out", str(public)])
        if r.returncode:
            raise RuntimeError(f"public key export failed: {r.stderr.decode()[:200]}")
    return private, public, created


def fingerprint(public) -> str:
    """SHA-256 of the public key in DER form. This is the value to compare out of band."""
    r = _run([OPENSSL, "pkey", "-pubin", "-in", str(public), "-outform", "DER"])
    if r.returncode:
        raise RuntimeError(f"cannot read the public key {public}: {r.stderr.decode()[:200]}")
    return hashlib.sha256(r.stdout).hexdigest()


def line_signer(private):
    """A signer for audit_log.AuditLog: bytes in, base64 signature out."""
    def sign(data: bytes) -> str:
        r = _run([OPENSSL, "dgst", "-sha256", "-sign", str(private)], data)
        if r.returncode:
            raise RuntimeError(f"signing failed: {r.stderr.decode()[:200]}")
        return base64.b64encode(r.stdout).decode()
    return sign


def line_verifier(public):
    """A verifier for audit_log.verify: (bytes, base64 signature) in, True or False out."""
    def check(data: bytes, sig: str) -> bool:
        with tempfile.NamedTemporaryFile() as f:
            try:
                f.write(base64.b64decode(sig))
            except ValueError:
                return False
            f.flush()
            return _run([OPENSSL, "dgst", "-sha256", "-verify", str(public), "-signature", f.name], data).returncode == 0
    return check


def sign_dir(directory, private, signature):
    """Sign every file under a directory. A signature file inside the directory is left out of it."""
    r = _run(MODEL_SIGNING + ["sign", "key", "--private_key", str(private), "--signature", str(signature), str(directory)])
    if r.returncode or not Path(signature).exists():
        raise RuntimeError(f"model-signing could not sign {directory}: {(r.stdout + r.stderr).decode()[-400:]}")
    return hashlib.sha256(Path(signature).read_bytes()).hexdigest()


def can_isolate_network() -> bool:
    """True when this host lets an unprivileged process start in an empty network namespace."""
    return bool(shutil.which("unshare")) and _run(["unshare", "-rn", "true"]).returncode == 0


def verify_dir(directory, public, signature, offline=False):
    """Return (ok, message). With offline set the verifier runs in a network namespace with no interfaces up."""
    cmd = MODEL_SIGNING + ["verify", "key", "--signature", str(signature), "--public_key", str(public), str(directory)]
    r = _run((["unshare", "-rn"] if offline else []) + cmd)
    text = (r.stdout + r.stderr).decode(errors="replace").strip()
    ok = r.returncode == 0 and "Verification succeeded" in text
    if ok:
        return True, "verified"
    at = text.find("Verification failed")
    return False, (text[at:at + 240] if at >= 0 else text[-240:]) or f"exit {r.returncode}"
