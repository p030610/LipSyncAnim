import torch.nn.functional as F
def get_loss2(p_bg, im):
    return F.l1_loss(p_bg, im)