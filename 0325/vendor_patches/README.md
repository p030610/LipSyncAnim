# Vendor patches

Vendor repositories are recorded as Git submodules. Apply the matching patch after initializing submodules when local behavior differs from the pinned upstream commit.

FaceXFormer base commit: `10fe8291f8a64e2ca1daf938e3e0007bd860303b`

```bash
git -C 0325/vendor/facexformer apply ../../vendor_patches/facexformer-local.patch
```

The FaceXFormer checkpoint under `0325/vendor/facexformer/ckpts/` is intentionally excluded from Git because it is approximately 1.1 GB.
