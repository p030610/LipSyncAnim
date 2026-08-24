from pathlib import Path

import numpy as np

from lower_face_generator_v2.structure_dataset_v4 import (
    DomainIdentityBalancedStructureSamplerV4,
    deterministic_structure_validation_indices_v4,
)


class _TinyDataset:
    def __init__(self):
        self.identity_to_indices = {
            ("hdtf", "a"): [0, 1, 2],
            ("hdtf", "b"): [3, 4],
            ("voxceleb2", "c"): [5, 6, 7, 8],
        }
        self.identities = sorted(self.identity_to_indices)
        self.domain_to_identities = {
            "hdtf": [("hdtf", "a"), ("hdtf", "b")],
            "voxceleb2": [("voxceleb2", "c")],
        }


def test_domain_identity_sampler_alternates_domains_and_is_deterministic():
    dataset = _TinyDataset()
    first = list(DomainIdentityBalancedStructureSamplerV4(dataset, 12, seed=7))
    second = list(DomainIdentityBalancedStructureSamplerV4(dataset, 12, seed=7))
    assert first == second
    assert all(value < 5 for value in first[0::2])
    assert all(value >= 5 for value in first[1::2])


def test_validation_indices_cover_every_identity_without_duplicates():
    dataset = _TinyDataset()
    values = deterministic_structure_validation_indices_v4(dataset, 2)
    assert len(values) == 6
    assert len(set(values)) == len(values)
    assert {next(identity for identity, indices in dataset.identity_to_indices.items() if value in indices) for value in values} == set(dataset.identities)
