from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Final


ROOT: Final = Path(__file__).resolve().parents[2]
SOURCE_ROOT: Final = ROOT / "0325/src/lower_face_generator_v2"
EVIDENCE_ROOT: Final = ROOT / ".omo/evidence/lower_face_lnet_v1_rgb_contract_manifest_fix"
CANONICAL_MANIFEST: Final = ROOT / ".omo/evidence/t6_lower_face_lnet_v1/evidence_manifest.json"
MIRROR_MANIFEST: Final = EVIDENCE_ROOT / "scope_evidence_manifest.json"
INVENTORY_PATH: Final = EVIDENCE_ROOT / "scope_inventory.json"
POST_BINDING_EXCLUSIONS: Final = (
    CANONICAL_MANIFEST,
    MIRROR_MANIFEST,
    EVIDENCE_ROOT / "scope_coverage_receipt.json",
    EVIDENCE_ROOT / "manifest_final_verification.json",
    EVIDENCE_ROOT / "DoneClaim.json",
    EVIDENCE_ROOT / "cleanup_receipt.json",
)
REQUIRED_RUN_PATHS: Final = (
    ROOT / "0325/runs/lower_face_lnet_v1_qa/manifest_real_subset.jsonl",
    ROOT / "0325/runs/lower_face_lnet_v1_qa/index_lnet_v1.json",
    ROOT / "0325/runs/lower_face_lnet_v1_qa/final_review_protocol.json",
    ROOT / "0325/runs/lower_face_lnet_v1_qa/final_review_protocol_pairs.json",
    ROOT / "0325/runs/lower_face_lnet_v1_qa/controlled_qa_audio_authority.pth",
    ROOT / "0325/runs/lower_face_lnet_v1_qa/controlled_qa_geometry_probe.pth",
)
REQUIRED_RUN_DIRS: Final = (
    ROOT / "0325/runs/lower_face_lnet_v1_qa/final_review_safe_checkpoint",
    ROOT / "0325/runs/lower_face_lnet_v1_qa/final_review_inference",
    ROOT / "0325/runs/lower_face_lnet_v1_qa/final_review_smoke",
    ROOT / "0325/runs/lower_face_lnet_v1_qa/syncnet_mel",
)


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _display_path(path: Path) -> str:
    try:
        return _relative(path)
    except ValueError:
        return path.as_posix()


def _files(root: Path) -> set[Path]:
    return {path for path in root.rglob("*") if path.is_file() and "__pycache__" not in path.parts}


def _source_scope() -> set[Path]:
    queue = sorted({*SOURCE_ROOT.glob("*lnet_v1.py"), *SOURCE_ROOT.glob("*_lnet_v1.py")})
    found: set[Path] = set()
    while queue:
        path = queue.pop(0)
        if path in found:
            continue
        found.add(path)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level and node.module:
                dependency = SOURCE_ROOT / f"{node.module.replace('.', '/')}.py"
                if dependency.is_file() and dependency not in found:
                    queue.append(dependency)
    return found


def _extra_evidence_roots(roots: Sequence[str | Path]) -> tuple[Path, ...]:
    resolved_roots: set[Path] = set()
    for supplied in roots:
        if isinstance(supplied, str) and not supplied:
            raise ValueError("extra evidence root must not be empty")
        candidate = Path(supplied).expanduser()
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError as exc:
            raise ValueError(f"extra evidence root does not exist: {supplied}") from exc
        if not resolved.is_dir():
            raise ValueError(f"extra evidence root must be a directory: {supplied}")
        try:
            resolved.relative_to(ROOT)
        except ValueError as exc:
            raise ValueError(f"extra evidence root must resolve inside repository: {supplied}") from exc
        resolved_roots.add(resolved)
    return tuple(sorted(resolved_roots, key=_relative))


def _extra_files(root: Path) -> set[Path]:
    files: set[Path] = set()
    for path in _files(root):
        resolved = path.resolve()
        try:
            resolved.relative_to(ROOT)
        except ValueError as exc:
            raise ValueError(f"extra evidence file resolves outside repository: {path}") from exc
        files.add(resolved)
    return files


def _inventory_paths(inventory_path: Path) -> set[Path]:
    return {INVENTORY_PATH.resolve(), inventory_path.resolve()}


def _manifest_output_paths(manifest_paths: Sequence[Path]) -> set[Path]:
    return {
        path.resolve()
        for path in (CANONICAL_MANIFEST, MIRROR_MANIFEST, *manifest_paths)
    }


def scope_categories(
    extra_evidence_roots: Sequence[str | Path] = (),
    *,
    inventory_path: Path = INVENTORY_PATH,
    manifest_paths: Sequence[Path] = (),
) -> dict[str, set[Path]]:
    product = _source_scope()
    product.update((ROOT / "0325/scripts").glob("*lower_face_lnet_v1*"))
    product.update((ROOT / "0325/tests").glob("test_lower_face_lnet_v1*.py"))
    product.update((ROOT / "0325/docs").glob("LOWER_FACE_LNET_V1*.md"))
    runs = set(REQUIRED_RUN_PATHS)
    for directory in REQUIRED_RUN_DIRS:
        runs.update(_files(directory))
    evidence = _files(EVIDENCE_ROOT)
    for root in _extra_evidence_roots(extra_evidence_roots):
        evidence.update(_extra_files(root))
    excluded_identities = (
        {path.resolve() for path in POST_BINDING_EXCLUSIONS}
        | _manifest_output_paths(manifest_paths)
        | _inventory_paths(inventory_path)
    )
    return {
        name: {path for path in paths if path.resolve() not in excluded_identities}
        for name, paths in {"product": product, "runs": runs, "evidence": evidence}.items()
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _entry(path: Path) -> dict[str, str | int]:
    return {"path": _relative(path), "sha256": _sha256(path), "bytes": path.stat().st_size}


def build(
    extra_evidence_roots: Sequence[str | Path] = (),
    output: Path | None = None,
) -> dict[str, str | int]:
    EVIDENCE_ROOT.mkdir(parents=True, exist_ok=True)
    output_path = output.resolve() if output is not None else None
    inventory_path = output_path.with_name("scope_inventory.json") if output_path is not None else INVENTORY_PATH
    manifest_paths = (output_path,) if output_path is not None else (CANONICAL_MANIFEST, MIRROR_MANIFEST)
    manifest_output_paths = _manifest_output_paths(manifest_paths)
    inventory_paths = _inventory_paths(inventory_path)
    categories = scope_categories(
        extra_evidence_roots,
        inventory_path=inventory_path,
        manifest_paths=manifest_paths,
    )
    inventory = {
        "schema_version": "lower_face_lnet_v1_scope_inventory_v1",
        "categories": {
            name: sorted(_relative(path) for path in paths) for name, paths in categories.items()
        },
        "expected_paths": sorted(_relative(path) for paths in categories.values() for path in paths),
        "excluded_paths": {
            **{
                _display_path(path): "manifest self-reference or post-binding verification receipt"
                for path in sorted(
                    {path.resolve() for path in POST_BINDING_EXCLUSIONS},
                    key=_display_path,
                )
            },
            **{
                _display_path(path): "manifest output excluded to prevent self-reference"
                for path in sorted(manifest_output_paths, key=_display_path)
            },
            **{
                _display_path(path): "scope inventory metadata describing the manifest payload"
                for path in sorted(inventory_paths, key=_display_path)
            },
        },
    }
    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    inventory_path.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    categories = scope_categories(
        extra_evidence_roots,
        inventory_path=inventory_path,
        manifest_paths=manifest_paths,
    )
    paths = sorted({path for values in categories.values() for path in values}, key=_relative)
    missing = [_relative(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"L-Net v1 scope contains missing files: {missing}")
    checkpoint = ROOT / "0325/runs/lower_face_lnet_v1_qa/final_review_safe_checkpoint/checkpoint_last.pth"
    source_manifest = ROOT / "0325/runs/lower_face_lnet_v1_qa/manifest_real_subset.jsonl"
    index = ROOT / "0325/runs/lower_face_lnet_v1_qa/index_lnet_v1.json"
    protocol = ROOT / "0325/runs/lower_face_lnet_v1_qa/final_review_protocol.json"
    protocol_metadata = json.loads(protocol.read_text(encoding="utf-8"))
    manifest = {
        "schema_version": "lower_face_lnet_v1_final_evidence_v3",
        "status": "pass",
        "checkpoint_schema": "lower_face_lnet_v1_checkpoint_v2_safe",
        "checkpoint_sha256": _sha256(checkpoint),
        "source_manifest_sha256": _sha256(source_manifest),
        "index_file_sha256": _sha256(index),
        "protocol_sha256": protocol_metadata["protocol_sha256"],
        "file_count": len(paths),
        "files": [_entry(path) for path in paths],
    }
    payload = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    for manifest_path in manifest_paths:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_bytes(payload)
    if output_path is None:
        return {
            "canonical_manifest": _relative(CANONICAL_MANIFEST),
            "mirror_manifest": _relative(MIRROR_MANIFEST),
            "file_count": len(paths),
            "manifest_sha256": hashlib.sha256(payload).hexdigest(),
        }
    return {
        "output_manifest": _display_path(output_path),
        "scope_inventory": _display_path(inventory_path),
        "file_count": len(paths),
        "manifest_sha256": hashlib.sha256(payload).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-evidence-root", action="append", default=[], metavar="PATH")
    parser.add_argument("--output", type=Path, metavar="PATH")
    args = parser.parse_args()
    print(json.dumps(build(extra_evidence_roots=args.extra_evidence_root, output=args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
