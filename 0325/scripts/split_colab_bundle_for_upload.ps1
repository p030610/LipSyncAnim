param(
    [string]$BundleDir = "C:\LipSyncAnim_ColabBundle\v8_frontal2d_v2",
    [string]$OutDir = "C:\LipSyncAnim_ColabUpload\v8_frontal2d_v2",
    [int]$PartSizeMiB = 1536
)

$ErrorActionPreference = "Stop"

python -u "$PSScriptRoot\split_colab_bundle_for_upload.py" `
    --bundle-dir $BundleDir `
    --out-dir $OutDir `
    --part-size-mib $PartSizeMiB
