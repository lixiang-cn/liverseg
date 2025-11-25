from .Dice import MultiClassDiceLoss
import torch
import torch.nn as nn
import torch.nn.functional as F

def containment_loss(pred_seg):
    if pred_seg.size(1) == 3:
        prob = F.softmax(pred_seg, dim=1)  
    else:
        raise ValueError("Expected 3 channels")
    liver_prob = prob[:, 1, :, :] 
    tumor_prob = prob[:, 2, :, :]  
    violation = torch.relu(tumor_prob - liver_prob)
    return violation.mean()

class CodebookLoss_constrant(nn.Module):
    def __init__(self, lambda_contain=0.5):
        super().__init__()
        self.dice_loss = MultiClassDiceLoss()
        self.lambda_contain = lambda_contain 

    def forward(self, pred, y):
        dice_loss, _ = self.dice_loss.forward(pred[0], y)
        pred_seg = pred[0] 
        vq_loss = pred[1]
        contain_loss = containment_loss(pred_seg)
        total_loss = dice_loss + vq_loss + self.lambda_contain * contain_loss
        return total_loss, [vq_loss, dice_loss, contain_loss]