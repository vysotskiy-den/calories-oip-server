"""Check that an image SBOM only contains allowed Python packages.

The course allows these runtime libraries (checked by the grader from the image
SBOM): fastapi, uvicorn, grpcio, onnx, safetensors. Their transitive dependencies
are inevitably present too, so the allowed set is the dependency closure of those
roots, computed from ``uv.lock``.

Usage:
    python scripts/check_sbom.py sbom.json            # syft JSON or CycloneDX/SPDX JSON
    python scripts/check_sbom.py --print-allowed

Exit code 1 if the SBOM has a Python package outside the allowed closure.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

ALLOWED_ROOTS = {"fastapi", "uvicorn", "grpcio", "onnx", "safetensors"}
ROOT = Path(__file__).resolve().parent.parent


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def allowed_closure(lock_path: Path) -> dict[str, str]:
    """Package -> version for the runtime closure of ALLOWED_ROOTS in uv.lock."""
    lock = tomllib.loads(lock_path.read_text())
    packages = {normalize(p["name"]): p for p in lock["package"]}
    closure: dict[str, str] = {}
    stack = [r for r in ALLOWED_ROOTS if r in packages]
    while stack:
        name = stack.pop()
        if name in closure:
            continue
        pkg = packages[name]
        closure[name] = pkg.get("version", "")
        for dep in pkg.get("dependencies", []):
            if "marker" in dep and "sys_platform == 'win32'" in dep["marker"]:
                continue
            stack.append(normalize(dep["name"]))
    return closure


def python_packages(sbom: dict) -> dict[str, str]:
    """Extract Python packages from a syft-json, CycloneDX or SPDX document."""
    found: dict[str, str] = {}
    if "artifacts" in sbom:  # syft native JSON
        for art in sbom["artifacts"]:
            if art.get("type") == "python":
                found[normalize(art["name"])] = art.get("version", "")
    elif "components" in sbom:  # CycloneDX
        for comp in sbom["components"]:
            if str(comp.get("purl", "")).startswith("pkg:pypi/"):
                found[normalize(comp["name"])] = comp.get("version", "")
    elif "packages" in sbom:  # SPDX
        for pkg in sbom["packages"]:
            refs = pkg.get("externalRefs", [])
            if any(str(r.get("referenceLocator", "")).startswith("pkg:pypi/") for r in refs):
                found[normalize(pkg["name"])] = pkg.get("versionInfo", "")
    else:
        sys.exit("unrecognized SBOM format")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sbom", nargs="?", type=Path)
    parser.add_argument("--lock", type=Path, default=ROOT / "uv.lock")
    parser.add_argument("--print-allowed", action="store_true")
    args = parser.parse_args()

    allowed = allowed_closure(args.lock)
    if args.print_allowed or args.sbom is None:
        for name, version in sorted(allowed.items()):
            print(f"{name}=={version}")
        return

    found = python_packages(json.loads(args.sbom.read_text()))
    print(f"Python packages in SBOM: {len(found)}")
    for name, version in sorted(found.items()):
        mark = "ok " if name in allowed else "NOT ALLOWED"
        print(f"  [{mark}] {name} {version}")
    roots_present = sorted(ALLOWED_ROOTS & found.keys())
    print(f"Allowed roots present: {', '.join(roots_present) or '-'}")

    extra = sorted(set(found) - set(allowed))
    if extra:
        sys.exit(f"FAIL: packages outside the allowed dependency closure: {', '.join(extra)}")
    print("OK: every Python package is an allowed library or one of its dependencies")


if __name__ == "__main__":
    main()
