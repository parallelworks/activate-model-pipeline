"""Validate a bill of materials against the CycloneDX 1.7 JSON schema kept in schemas/.

The schema files are read from the repository, so the check needs no network. The bill of
materials schema refers to the SPDX license list schema and the JSF signature schema by URL, and
both are served from the local copies.
"""
import json
from pathlib import Path

from common import sha256_file

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "schemas" / "cyclonedx-1.7"
MAIN = "bom-1.7.schema.json"
FILES = (MAIN, "spdx.schema.json", "jsf-0.82.schema.json")


def schema_hashes() -> dict:
    return {f: sha256_file(SCHEMA_DIR / f) for f in FILES}


def validator():
    import jsonschema
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT7
    schemas = {f: json.loads((SCHEMA_DIR / f).read_text()) for f in FILES}
    resources = [(s["$id"], Resource.from_contents(s, default_specification=DRAFT7)) for s in schemas.values()]
    return jsonschema.Draft7Validator(schemas[MAIN], registry=Registry().with_resources(resources),
                                      format_checker=jsonschema.Draft7Validator.FORMAT_CHECKER)


def bom_errors(doc: dict, limit: int = 20) -> list:
    """Schema errors as 'path: message' strings, in document order. An empty list means valid."""
    errors = sorted(validator().iter_errors(doc), key=lambda e: [str(p) for p in e.absolute_path])
    return [f"{'/'.join(str(p) for p in e.absolute_path) or '(root)'}: {e.message[:200]}" for e in errors[:limit]]


def bom_check(doc: dict) -> dict:
    errors = bom_errors(doc)
    return {"schema": "CycloneDX 1.7 JSON schema", "schema_files_sha256": schema_hashes(), "valid": not errors,
            "errors": errors}
