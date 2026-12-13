"""Fingerprint of inkbench's code: new code gives the server new parameters, hence a new snapshot."""

import hashlib
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent


def code_rev() -> str:
    digest = hashlib.sha256()
    for path in sorted(PACKAGE.glob("*.py")) + [PACKAGE / "shape_template.json"]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]
