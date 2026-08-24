import torch
import torch.nn as nn
import torch.nn.functional as F

class InfoNCELoss(nn.Module):
    """
    InfoNCE Loss for (Image, Audio) alignment tasks.
    Supports unidirectional or bidirectional (CLIP-style) contrastive learning.
    """
    def __init__(self, temperature: float = 0.07, symmetric: bool = True):
        super(InfoNCELoss, self).__init__()
        self.tau = temperature
        self.symmetric = symmetric
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, f_I: torch.Tensor, f_A: torch.Tensor) -> torch.Tensor:
        """
        Args:
            f_I (torch.Tensor): Image features, Shape: (Batch_Size, Dim)
            f_A (torch.Tensor): Audio features, Shape: (Batch_Size, Dim)
        Returns:
            loss (torch.Tensor): Scalar contrastive loss
        """
        # 1. Feature Normalization (L2 Normalize)
        # Ensures that dot product is equivalent to cosine similarity
        f_I = F.normalize(f_I, p=2, dim=1)
        f_A = F.normalize(f_A, p=2, dim=1)

        # 2. Calculate Similarity Matrix (B x B)
        # logits[i, j] represents the matching score between i-th image and j-th audio
        logits_per_image = torch.matmul(f_I, f_A.t()) / self.tau

        # 3. Generate Ground Truth Labels (Diagonal indices: 0, 1, ..., B-1)
        batch_size = f_I.shape[0]
        labels = torch.arange(batch_size, device=f_I.device)

        # 4. Calculate Loss
        if self.symmetric:
            # Bidirectional: Image-to-Audio and Audio-to-Image
            logits_per_audio = logits_per_image.t()
            loss_i = self.criterion(logits_per_image, labels)
            loss_a = self.criterion(logits_per_audio, labels)
            loss = (loss_i + loss_a) / 2
        else:
            # Unidirectional: Only Image-to-Audio
            loss = self.criterion(logits_per_image, labels)

        return loss