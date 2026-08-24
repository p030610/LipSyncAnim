"""HDTF acquisition and preprocessing for the LipSyncAnim training pipeline."""

from .metadata import HDTFClip, load_manifest, parse_official_metadata

__all__ = ["HDTFClip", "load_manifest", "parse_official_metadata"]
