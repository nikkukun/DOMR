import torch
import torch.nn.functional as F

def get_mask_feature(mask, high_res_features):
    '''
    Args:
        - mask (torch.Tensor): (num_objs, h, w) 二值 mask
        - high_res_features (Tuple[torch.Tensor, torch.Tensor]): 
            高分辨率特征图，如 (feat_s0, feat_s1)
            - feat_s0: (1, 32, 256, 256)
            - feat_s1: (1, 64, 128, 128)
    Returns:
        - mean_features (torch.Tensor): (num_objs, 32 + 64)
    '''
    num_objs = mask.shape[0]
    feat_s0, feat_s1 = high_res_features
    # from utils import timer
    # timer.tick()
    feat_s0 = feat_s0.cuda()
    feat_s1 = feat_s1.cuda()
    # timer.tick('to cuda')

    def reshape_mask(mask, target_size):
        # 输入 mask: (num_objs, h, w)
        # 转换为 (num_objs, 1, h, w) 后插值，避免通道维度混淆
        mask_reshaped = F.interpolate(
            mask.unsqueeze(1).float(),  # (num_objs, 1, h, w)
            size=target_size,
            mode='nearest'
        ).squeeze(1).bool()  # (num_objs, H_target, W_target)
        return mask_reshaped

    # 调整到 feat_s0 和 feat_s1 的尺寸
    mask_s0 = reshape_mask(mask, feat_s0.shape[2:])  # (num_objs, 256, 256)
    mask_s1 = reshape_mask(mask, feat_s1.shape[2:])  # (num_objs, 128, 128)

    def compute_mean(feature, mask_reshaped):
        # feature: (1, C, H, W)
        # mask_reshaped: (num_objs, H, W)
        num_objs = mask_reshaped.shape[0]
        C = feature.shape[1]

        mask_expanded = mask_reshaped.unsqueeze(1)  # (num_objs, 1, H, W)

        # 计算每个通道的均值和
        sum_per_channel = (feature * mask_expanded).sum(dim=(2, 3))  # (num_objs, C)
        count_per_channel = mask_expanded.sum(dim=(2, 3))  # (num_objs, 1)

        # 避免除零（如果 count 为 0，返回 0）
        mean_per_channel = sum_per_channel / count_per_channel.clamp(min=1e-6)  # (num_objs, C)
        return mean_per_channel

    # 分别计算两个尺度特征的均值
    mean_s0 = compute_mean(feat_s0, mask_s0)  # (num_objs, 32)
    mean_s1 = compute_mean(feat_s1, mask_s1)  # (num_objs, 64)

    feat = torch.concat([
        mean_s0,
        mean_s1
    ], dim=-1)

    # return mean_s0, mean_s1
    return feat
