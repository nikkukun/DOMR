import torch
import torch.nn.functional as F

# def dice_loss_with_logits(input_mask, cls_gt):
#     input_mask = input_mask.sigmoid()

#     num_objects = input_mask.shape[1]
#     losses = []
#     for i in range(num_objects):
#         mask = input_mask[:, i].flatten(start_dim=1)
#         # background not in mask, so we add one to cls_gt
#         gt = (cls_gt == (i + 1)).float().flatten(start_dim=1)
#         numerator = 2 * (mask * gt).sum(-1)
#         denominator = mask.sum(-1) + gt.sum(-1)
#         loss = 1 - (numerator + 1) / (denominator + 1)
#         losses.append(loss)
#     return torch.cat(losses).mean()

def dice_loss_with_logits(input_mask, cls_gt, return_mean=False):
    """
    Args:
        - input_mask (torch.Tensor): 预测的 logits，shape 为 (B, H, W)。
        - cls_gt (torch.Tensor): 真实的类别标签，shape 为 (B, H, W)，值为整数（0, 1, 2, ...）。

    """
    input_mask = input_mask.sigmoid()

    # 将 input_mask 和 cls_gt 展平为 (B, H*W)
    input_mask = input_mask.flatten(start_dim=1)  # shape: (B, H*W)
    cls_gt = cls_gt.flatten(start_dim=1)  # shape: (B, H*W)

    # 计算 Dice Loss
    numerator = 2 * (input_mask * cls_gt).sum(-1)  # 2 * 交集
    denominator = input_mask.sum(-1) + cls_gt.sum(-1)  # 并集
    loss = 1 - (numerator + 1) / (denominator + 1)  # Dice Loss

    if return_mean:
        return loss.mean()  # 返回平均损失
    else:
        return loss

def sigmoid_focal_loss(
    inputs,
    targets,
    alpha: float = 0.25,
    gamma: float = 2,
):
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    per_sample_loss = loss.mean(dim=[1, 2])  # 空间维度平均
    return per_sample_loss

    