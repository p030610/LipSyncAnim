from __future__ import annotations

import importlib.util
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest


ROOT = Path(__file__).resolve().parents[2]
BUILDER_PATH = ROOT / "0325/scripts/build_lower_face_lnet_v1_evidence_manifest.py"
EXTRA_FIXTURE_PARENT = ROOT / ".omo/evidence/lower_face_lnet_v1_manifest_builder_extension"


def _builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location("lower_face_lnet_v1_evidence_manifest_builder", BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _manifest_and_inventory(output: Path) -> tuple[dict[str, object], dict[str, object]]:
    manifest = json.loads(output.read_text(encoding="utf-8"))
    inventory = json.loads((output.parent / "scope_inventory.json").read_text(encoding="utf-8"))
    return manifest, inventory


@pytest.fixture
def evidence_output_root(tmp_path: Path) -> Iterator[Path]:
    root = EXTRA_FIXTURE_PARENT / f".pytest-output-{tmp_path.parent.name}-{tmp_path.name}"
    root.mkdir(parents=True)
    try:
        yield root
    finally:
        shutil.rmtree(root)


def _make_recursive_extra_root(tmp_path: Path) -> tuple[Path, tuple[Path, ...]]:
    root = EXTRA_FIXTURE_PARENT / f".pytest-extra-{tmp_path.name}"
    nested = root / "nested/deeper"
    nested.mkdir(parents=True, exist_ok=True)
    files = (root / "root.txt", nested / "deep.txt")
    for path in files:
        path.write_text(path.name, encoding="utf-8")
    return root, files


def test_default_scope_is_deterministic_and_excludes_extra_roots(evidence_output_root: Path) -> None:
    builder = _builder()
    first_categories = builder.scope_categories()
    second_categories = builder.scope_categories()
    assert first_categories == second_categories
    assert all("fractional_ownership" not in path.as_posix() for paths in first_categories.values() for path in paths)

    output = evidence_output_root / "default" / "manifest.json"
    first_result = builder.build(output=output)
    first_bytes = output.read_bytes()
    second_result = builder.build(output=output)
    manifest, inventory = _manifest_and_inventory(output)

    assert first_result == second_result
    assert first_bytes == output.read_bytes()
    assert first_result["file_count"] == len(manifest["files"])
    assert inventory["expected_paths"] == [entry["path"] for entry in manifest["files"]]
    inventory_path = output.with_name("scope_inventory.json").relative_to(ROOT).as_posix()
    assert inventory_path in inventory["excluded_paths"]
    assert inventory_path not in inventory["expected_paths"]
    assert not any("fractional_ownership" in entry["path"] for entry in manifest["files"])


def test_existing_canonical_inventory_does_not_change_custom_output_payload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    evidence_output_root: Path,
) -> None:
    builder = _builder()
    scanned_evidence_root = evidence_output_root / "scanned-evidence"
    canonical_inventory = scanned_evidence_root / "scope_inventory.json"
    canonical_inventory.parent.mkdir(parents=True)
    canonical_inventory.write_text('{"stale": true}\n', encoding="utf-8")
    default_dir = evidence_output_root / "default-mode"
    custom_output = evidence_output_root / "custom-mode/manifest.json"
    extra_root, extra_files = _make_recursive_extra_root(tmp_path)
    monkeypatch.setattr(builder, "EVIDENCE_ROOT", scanned_evidence_root)
    monkeypatch.setattr(builder, "CANONICAL_MANIFEST", default_dir / "canonical.json")
    monkeypatch.setattr(builder, "MIRROR_MANIFEST", default_dir / "mirror.json")
    monkeypatch.setattr(builder, "INVENTORY_PATH", canonical_inventory)

    try:
        extra_roots = (extra_root, extra_root)
        builder.build(extra_evidence_roots=extra_roots)
        builder.build(extra_evidence_roots=extra_roots, output=custom_output)

        default_output = default_dir / "canonical.json"
        default_manifest = json.loads(default_output.read_text(encoding="utf-8"))
        default_inventory = json.loads(canonical_inventory.read_text(encoding="utf-8"))
        custom_manifest, custom_inventory = _manifest_and_inventory(custom_output)
        canonical_inventory_path = canonical_inventory.relative_to(ROOT).as_posix()
        custom_inventory_path = custom_output.with_name("scope_inventory.json").relative_to(ROOT).as_posix()
        expected_extra = {path.relative_to(ROOT).as_posix() for path in extra_files}

        assert default_output.read_bytes() == custom_output.read_bytes()
        for manifest, inventory in (
            (default_manifest, default_inventory),
            (custom_manifest, custom_inventory),
        ):
            manifest_paths = [entry["path"] for entry in manifest["files"]]
            assert expected_extra <= set(manifest_paths)
            assert inventory["expected_paths"] == manifest_paths
            assert canonical_inventory_path not in manifest_paths
            assert custom_inventory_path not in manifest_paths
        assert canonical_inventory_path in default_inventory["excluded_paths"]
        assert canonical_inventory_path in custom_inventory["excluded_paths"]
        assert custom_inventory_path in custom_inventory["excluded_paths"]
    finally:
        shutil.rmtree(extra_root)


def test_existing_custom_output_inside_extra_root_is_excluded_from_payload(
    evidence_output_root: Path,
) -> None:
    builder = _builder()
    output = evidence_output_root / "custom_manifest.json"
    included_evidence = evidence_output_root / "evidence.txt"
    included_evidence.write_text("included evidence\n", encoding="utf-8")
    output.write_text('{"seed": "original"}\n', encoding="utf-8")

    builder.build(extra_evidence_roots=(evidence_output_root,), output=output)
    first_payload = output.read_bytes()
    output.write_text('{"seed": "mutated"}\n', encoding="utf-8")
    builder.build(extra_evidence_roots=(evidence_output_root,), output=output)
    second_payload = output.read_bytes()
    builder.build(extra_evidence_roots=(evidence_output_root,), output=output)
    manifest, inventory = _manifest_and_inventory(output)

    manifest_paths = [entry["path"] for entry in manifest["files"]]
    output_path = output.relative_to(ROOT).as_posix()
    inventory_path = output.with_name("scope_inventory.json").relative_to(ROOT).as_posix()
    assert first_payload == second_payload == output.read_bytes()
    assert included_evidence.relative_to(ROOT).as_posix() in manifest_paths
    assert output_path not in manifest_paths
    assert inventory_path not in manifest_paths
    assert inventory["excluded_paths"][output_path] == "manifest output excluded to prevent self-reference"


def test_repeatable_extra_root_includes_recursive_files_and_keeps_inventory_consistent(
    tmp_path: Path,
    evidence_output_root: Path,
) -> None:
    builder = _builder()
    extra_root, extra_files = _make_recursive_extra_root(tmp_path)
    try:
        output = evidence_output_root / "recursive" / "manifest.json"
        builder.build(extra_evidence_roots=(extra_root, extra_root), output=output)
        manifest, inventory = _manifest_and_inventory(output)
        manifest_paths = [entry["path"] for entry in manifest["files"]]
        expected_extra = {path.relative_to(ROOT).as_posix() for path in extra_files}

        assert expected_extra <= set(manifest_paths)
        assert expected_extra <= set(inventory["expected_paths"])
        assert inventory["expected_paths"] == manifest_paths
    finally:
        shutil.rmtree(extra_root)


def test_overlapping_extra_roots_deduplicate_and_preserve_order(
    tmp_path: Path,
    evidence_output_root: Path,
) -> None:
    builder = _builder()
    extra_root, _ = _make_recursive_extra_root(tmp_path)
    try:
        single_output = evidence_output_root / "single/manifest.json"
        overlap_output = evidence_output_root / "overlap/manifest.json"
        builder.build(extra_evidence_roots=(extra_root,), output=single_output)
        builder.build(
            extra_evidence_roots=(extra_root / "nested", extra_root, extra_root / "."),
            output=overlap_output,
        )
        single_manifest, _ = _manifest_and_inventory(single_output)
        overlap_manifest, _ = _manifest_and_inventory(overlap_output)
        single_paths = [entry["path"] for entry in single_manifest["files"]]
        overlap_paths = [entry["path"] for entry in overlap_manifest["files"]]

        assert overlap_paths == sorted(set(overlap_paths))
        assert overlap_paths == single_paths
        assert overlap_output.read_bytes() == single_output.read_bytes()
    finally:
        shutil.rmtree(extra_root)


@pytest.mark.parametrize(
    "extra_root",
    (
        EXTRA_FIXTURE_PARENT / ".missing-root",
        BUILDER_PATH,
        ROOT / ".codegraph",
    ),
)
def test_missing_file_and_symlink_escape_roots_are_rejected(
    evidence_output_root: Path,
    extra_root: Path,
) -> None:
    builder = _builder()
    output = evidence_output_root / extra_root.name / "manifest.json"

    with pytest.raises(ValueError, match="extra evidence root"):
        builder.build(extra_evidence_roots=(extra_root,), output=output)


def test_existing_outside_repository_root_is_rejected(
    tmp_path: Path,
    evidence_output_root: Path,
) -> None:
    builder = _builder()
    assert tmp_path.is_dir()

    with pytest.raises(ValueError, match="extra evidence root"):
        builder.build(extra_evidence_roots=(tmp_path,), output=evidence_output_root / "manifest.json")
