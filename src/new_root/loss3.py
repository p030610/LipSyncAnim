import torch.nn.functional as F
def get_loss3(p_full, io):
    return F.l1_loss(p_full, io)