import torch.nn.functional as F
def get_loss4(pf, ir, boxes):
    loss_acc = 0.0
    bs = pf.size(0)
    for i in range(bs):
        x1, y1, x2, y2 = (boxes[i] * 96).long()
        # 裁剪并插值对比
        grabbed = pf[i:i+1, :, max(0,y1):min(96,y2), max(0,x1):min(96,x2)]
        if grabbed.numel() > 0:
            grabbed_up = F.interpolate(grabbed, size=(96, 96), mode='bilinear', align_corners=False)
            loss_acc += F.l1_loss(grabbed_up, ir[i:i+1])
    return loss_acc / bs