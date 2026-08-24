import torch.nn.functional as F
def get_loss1(p_mouth, ir):
    return F.l1_loss(p_mouth, ir)