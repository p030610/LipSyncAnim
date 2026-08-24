from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

from .torchvision_compat import install_torchvision_compat


LIP_LABELS = (10, 11, 12)
SKIN_LABEL = 1
NOSE_LABEL = 2

# FaceXFormer uses the 11-class LaPa label order. Values map into the existing
# 19-class canonical label space consumed by the post-processing pipeline.
FACEXFORMER_TO_CANONICAL = (0, 1, 6, 7, 4, 5, 2, 11, 10, 12, 13)
DEFAULT_FACEXFORMER_ROOT = Path(__file__).resolve().parents[2] / "vendor" / "facexformer"
DEFAULT_FACEXFORMER_CHECKPOINT = DEFAULT_FACEXFORMER_ROOT / "ckpts" / "model.pt"


def _unwrap_state_dict(checkpoint: object) -> dict:
    if not isinstance(checkpoint, dict):
        raise TypeError("Parsing checkpoint must contain a state dict.")
    for key in ("params_ema", "params", "state_dict", "model"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value
    return checkpoint


def build_lip_parser(checkpoint: Path | None = None, device: str | None = None):
    install_torchvision_compat()
    import torch

    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint is None:
        from facexlib.parsing import init_parsing_model

        return init_parsing_model(model_name="parsenet", device=selected_device)

    checkpoint = checkpoint.resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    from facexlib.parsing.parsenet import ParseNet

    model = ParseNet(in_size=512, out_size=512, parsing_ch=19)
    state = _unwrap_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False))
    clean_state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(clean_state, strict=True)
    return model.eval().to(selected_device)


def build_facexformer_parser(
    checkpoint: Path,
    vendor_root: Path,
    device: str | None = None,
):
    install_torchvision_compat()
    import torch

    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = checkpoint.resolve()
    vendor_root = vendor_root.resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if not (vendor_root / "network").is_dir():
        raise FileNotFoundError(f"FaceXFormer network package not found under {vendor_root}")

    vendor_text = str(vendor_root)
    if vendor_text not in sys.path:
        sys.path.insert(0, vendor_text)
    from network import FaceXFormer

    class FaceXFormerParsingAdapter(torch.nn.Module):
        input_size = 224
        input_mean = (0.485, 0.456, 0.406)
        input_std = (0.229, 0.224, 0.225)

        def __init__(self) -> None:
            super().__init__()
            self.model = FaceXFormer()

        def forward(self, images):
            batch_size = images.shape[0]
            tasks = torch.zeros(batch_size, dtype=torch.long, device=images.device)
            labels = {
                "segmentation": torch.zeros((batch_size, 224, 224), device=images.device),
                "lnm_seg": torch.zeros((batch_size, 5, 2), device=images.device),
                "landmark": torch.zeros((batch_size, 68, 2), device=images.device),
                "headpose": torch.zeros((batch_size, 3), device=images.device),
                "attribute": torch.zeros((batch_size, 40), device=images.device),
                "a_g_e": torch.zeros((batch_size, 3), device=images.device),
                "visibility": torch.zeros((batch_size, 29), device=images.device),
            }
            outputs = self.model(images, labels, tasks)
            facex_logits = outputs[-1]
            canonical = facex_logits.new_full(
                (batch_size, 19, facex_logits.shape[-2], facex_logits.shape[-1]),
                -1.0e4,
            )
            for facex_label, canonical_label in enumerate(FACEXFORMER_TO_CANONICAL):
                canonical[:, canonical_label] = facex_logits[:, facex_label]
            return (canonical,)

    parser = FaceXFormerParsingAdapter()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("state_dict_backbone", payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict):
        raise TypeError("FaceXFormer checkpoint does not contain a state dict")
    clean_state = {key.removeprefix("module."): value for key, value in state.items()}
    parser.model.load_state_dict(clean_state, strict=True)
    return parser.eval().to(selected_device)


def build_face_parser(
    backend: str,
    checkpoint: Path | None = None,
    device: str | None = None,
    facexformer_root: Path | None = None,
):
    if backend == "parsenet":
        return build_lip_parser(checkpoint, device=device)
    if backend == "facexformer":
        root = facexformer_root or DEFAULT_FACEXFORMER_ROOT
        model_path = checkpoint or root / "ckpts" / "model.pt"
        return build_facexformer_parser(model_path, root, device=device)
    raise ValueError(f"Unsupported face parser backend: {backend}")


def _preprocess_frames(frames_bgr: list[np.ndarray], parser):
    import torch

    input_size = int(getattr(parser, "input_size", 512))
    mean = np.asarray(getattr(parser, "input_mean", (0.5, 0.5, 0.5)), dtype=np.float32)
    std = np.asarray(getattr(parser, "input_std", (0.5, 0.5, 0.5)), dtype=np.float32)
    tensors = []
    original_shapes = []
    for frame in frames_bgr:
        original_shapes.append(frame.shape[:2])
        face = cv2.resize(frame, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - mean[None, None, :]) / std[None, None, :]
        tensors.append(torch.from_numpy(normalized).permute(2, 0, 1).contiguous())
    return tensors, original_shapes


def parse_lip_masks(
    frames_bgr: list[np.ndarray],
    parser,
    clip_gate: np.ndarray | None = None,
    min_pixels: int = 16,
    amp: bool = False,
    channels_last: bool = False,
    soft: bool = False,
) -> list[np.ndarray]:
    import torch

    if not frames_bgr:
        return []

    tensors, original_shapes = _preprocess_frames(frames_bgr, parser)

    device = next(parser.parameters()).device
    batch = torch.stack(tensors, dim=0).to(device)
    if channels_last:
        batch = batch.contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        device_type = device.type
        with torch.autocast(
            device_type=device_type,
            dtype=torch.float16,
            enabled=bool(amp and device_type == "cuda"),
        ):
            logits = parser(batch)[0]
    if soft:
        predictions = torch.softmax(logits.float(), dim=1)[:, list(LIP_LABELS)].sum(dim=1).cpu().numpy()
    else:
        predictions = logits.argmax(dim=1).cpu().numpy()

    masks = []
    for prediction, shape in zip(predictions, original_shapes):
        if soft:
            mask = cv2.resize(prediction.astype(np.float32), shape[::-1], interpolation=cv2.INTER_LINEAR)
        else:
            mask = np.isin(prediction, LIP_LABELS).astype(np.float32)
            mask = cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST)
        if clip_gate is not None:
            gate = clip_gate
            if gate.shape[:2] != shape:
                gate = cv2.resize(gate, shape[::-1], interpolation=cv2.INTER_NEAREST)
            mask = mask * (gate > 0.5).astype(np.float32)
        if int(np.count_nonzero(mask > (0.0 if soft else 0.5))) < int(min_pixels):
            mask.fill(0)
        masks.append(mask.astype(np.float32))
    return masks


def parse_face_labels(
    frames_bgr: list[np.ndarray],
    parser,
    amp: bool = False,
    channels_last: bool = False,
) -> list[np.ndarray]:
    """Return a canonical 19-class face label map at each input frame's resolution."""
    import torch

    if not frames_bgr:
        return []

    tensors, original_shapes = _preprocess_frames(frames_bgr, parser)

    device = next(parser.parameters()).device
    batch = torch.stack(tensors, dim=0).to(device)
    if channels_last:
        batch = batch.contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=bool(amp and device.type == "cuda"),
        ):
            logits = parser(batch)[0]
    predictions = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
    return [
        cv2.resize(prediction, shape[::-1], interpolation=cv2.INTER_NEAREST)
        for prediction, shape in zip(predictions, original_shapes)
    ]
