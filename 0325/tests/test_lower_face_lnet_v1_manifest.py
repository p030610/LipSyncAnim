from __future__ import annotations

import ast
import importlib.util
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest


ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT / "0325/src/lower_face_generator_v2"
BUILDER_PATH = ROOT / "0325/scripts/build_lower_face_lnet_v1_evidence_manifest.py"
FIX_EVIDENCE_ROOT = ROOT / ".omo/evidence/lower_face_lnet_v1_manifest_builder_extension"
REQUIRED_PRODUCT_PATHS = {
    "0325/docs/LOWER_FACE_LNET_V1_ARCHITECTURE.md",
    "0325/scripts/build_lower_face_lnet_v1_evidence_manifest.py",
    "0325/src/lower_face_generator_v2/contract_lnet_v1.py",
    "0325/src/lower_face_generator_v2/lnet_v1.py",
    "0325/tests/test_lower_face_lnet_v1_evidence_manifest.py",
    "0325/tests/test_lower_face_lnet_v1_manifest.py",
}


def _builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location("lower_face_lnet_v1_manifest_builder", BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


@pytest.fixture
def evidence_output_root(tmp_path: Path) -> Iterator[Path]:
    root = FIX_EVIDENCE_ROOT / f".pytest-output-{tmp_path.parent.name}-{tmp_path.name}"
    root.mkdir(parents=True)
    try:
        yield root
    finally:
        shutil.rmtree(root)


def _independent_product_scope() -> set[str]:
    queue = sorted({*SOURCE_ROOT.glob("*lnet_v1.py"), *SOURCE_ROOT.glob("*_lnet_v1.py")})
    source: set[Path] = set()
    while queue:
        path = queue.pop(0)
        if path in source:
            continue
        source.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level and node.module:
                dependency = SOURCE_ROOT / f"{node.module.replace('.', '/')}.py"
                if dependency.is_file() and dependency not in source:
                    queue.append(dependency)
    expected = source
    expected.update((ROOT / "0325/scripts").glob("*lower_face_lnet_v1*"))
    expected.update((ROOT / "0325/tests").glob("test_lower_face_lnet_v1*.py"))
    expected.update((ROOT / "0325/docs").glob("LOWER_FACE_LNET_V1*.md"))
    return {_relative(path) for path in expected if path.is_file()}


def test_manifest_scope_has_zero_unexplained_product_differences(evidence_output_root: Path) -> None:
    builder = _builder()
    output = evidence_output_root / "semantic-scope/manifest.json"
    builder.build(output=output)

    manifest = json.loads(output.read_text(encoding="utf-8"))
    manifest_scope = {entry["path"] for entry in manifest["files"]}
    expected_product = _independent_product_scope()
    builder_product = {_relative(path) for path in builder.scope_categories()["product"]}

    assert REQUIRED_PRODUCT_PATHS <= builder_product
    assert builder_product == expected_product
    assert expected_product <= manifest_scope

    inventory = json.loads(output.with_name("scope_inventory.json").read_text(encoding="utf-8"))
    expected_scope = set(inventory["expected_paths"])
    explained_exclusions = set(inventory["excluded_paths"])

    unexplained_missing = expected_scope - manifest_scope
    unexplained_extra = manifest_scope - expected_scope
    assert unexplained_missing == set()
    assert unexplained_extra == set()
    assert not (manifest_scope & explained_exclusions)


def test_builder_no_argument_default_scope_is_deterministic(
    monkeypatch: pytest.MonkeyPatch,
    evidence_output_root: Path,
) -> None:
    builder = _builder()
    output_dir = evidence_output_root / "default-mode"
    monkeypatch.setattr(builder, "CANONICAL_MANIFEST", output_dir / "canonical.json")
    monkeypatch.setattr(builder, "MIRROR_MANIFEST", output_dir / "mirror.json")
    monkeypatch.setattr(builder, "INVENTORY_PATH", output_dir / "scope_inventory.json")

    first = builder.build()
    first_bytes = (output_dir / "canonical.json").read_bytes()
    second = builder.build()
    second_bytes = (output_dir / "canonical.json").read_bytes()

    assert first == second
    assert first_bytes == second_bytes
    assert list(first) == ["canonical_manifest", "mirror_manifest", "file_count", "manifest_sha256"]
    manifest_paths = [entry["path"] for entry in json.loads(first_bytes)["files"]]
    inventory = json.loads((output_dir / "scope_inventory.json").read_text(encoding="utf-8"))
    inventory_path = _relative(output_dir / "scope_inventory.json")
    assert first["file_count"] == len(manifest_paths)
    assert inventory["expected_paths"] == manifest_paths
    assert inventory_path in inventory["excluded_paths"]
    assert inventory_path not in manifest_paths
    assert not any("fractional_ownership" in path for path in manifest_paths)


def test_builder_includes_repeatable_extra_root_and_keeps_inventory_consistent(
    evidence_output_root: Path,
) -> None:
    builder = _builder()
    output = evidence_output_root / "include/manifest.json"
    extra_root = ROOT / ".omo/evidence/lower_face_lnet_v1_fractional_ownership_fix"

    builder.build(extra_evidence_roots=(extra_root,), output=output)

    manifest = json.loads(output.read_text(encoding="utf-8"))
    inventory = json.loads(output.with_name("scope_inventory.json").read_text(encoding="utf-8"))
    extra_paths = {
        f".omo/evidence/lower_face_lnet_v1_fractional_ownership_fix/{name}"
        for name in ("green.log", "receipt.md", "red.log", "status.log", "status_verification.log", "verifier.md", "verifier_matrix.log")
    }

    assert extra_paths <= set(inventory["expected_paths"])
    assert extra_paths <= {entry["path"] for entry in manifest["files"]}
    assert inventory["expected_paths"] == [entry["path"] for entry in manifest["files"]]


def test_builder_deduplicates_overlapping_extra_roots_deterministically(
    evidence_output_root: Path,
) -> None:
    builder = _builder()
    output = evidence_output_root / "overlap/manifest.json"
    extra_root = ROOT / ".omo/evidence/lower_face_lnet_v1_fractional_ownership_fix"

    builder.build(extra_evidence_roots=(extra_root, extra_root / "."), output=output)

    paths = [entry["path"] for entry in json.loads(output.read_text(encoding="utf-8"))["files"]]
    assert len(paths) == len(set(paths))
    assert paths == sorted(paths)


def test_builder_can_write_custom_output(evidence_output_root: Path) -> None:
    builder = _builder()
    output = evidence_output_root / "custom/manifest.json"

    result = builder.build(output=output)

    manifest = json.loads(output.read_text(encoding="utf-8"))
    inventory = json.loads(output.with_name("scope_inventory.json").read_text(encoding="utf-8"))
    inventory_path = _relative(output.with_name("scope_inventory.json"))
    assert result["output_manifest"] == _relative(output)
    assert inventory["expected_paths"] == [entry["path"] for entry in manifest["files"]]
    assert inventory_path in inventory["excluded_paths"]
    assert inventory_path not in inventory["expected_paths"]


@pytest.mark.parametrize(
    "extra_root",
    (
        ROOT / ".omo/evidence/lower_face_lnet_v1_manifest_builder_extension/.missing-root",
        ROOT / "0325/scripts/build_lower_face_lnet_v1_evidence_manifest.py",
        ROOT.parent / ".out-of-repository-root",
    ),
)
def test_builder_rejects_invalid_extra_roots(evidence_output_root: Path, extra_root: Path) -> None:
    builder = _builder()
    output = evidence_output_root / "invalid/manifest.json"

    with pytest.raises(ValueError, match="extra evidence root"):
        builder.build(extra_evidence_roots=(extra_root,), output=output)
