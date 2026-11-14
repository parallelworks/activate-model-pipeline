"""Path setup shared by the tests. The stage scripts are plain files, loaded here by path."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def load_script(filename):
    """Import a stage script whose name is not a valid module name (for example 04_abliterate.py)."""
    spec = importlib.util.spec_from_file_location(filename.replace(".py", "").lstrip("0123456789_"),
                                                  ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
