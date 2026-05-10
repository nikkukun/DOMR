import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2

# def show_anns(masks):
#     if len(masks) == 0:
#         return
#     # sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
#     ax = plt.gca()
#     ax.set_autoscale_on(False)

#     img = np.ones((masks.shape[1], masks.shape[2], 4))
#     img[:, :, 3] = 0
#     for m in masks:
#         color_mask = np.concatenate([np.random.random(3), [0.6]])
#         m = m.astype(bool)
#         img[m] = color_mask
#     ax.imshow(img)

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import binary_erosion

# mask_palette = [
#     np.concatenate([np.random.random(3), [0.6]])
#     for _ in range(100)
# ]

# 使用 matplotlib 的 tab20 colormap
cmap = plt.get_cmap('tab20')
mask_palette = [list(cmap(i)[:3]) + [0.4] for i in range(20)]

def show_anns(masks, show_edge=False):
    """
    显示 masks，并可选地绘制边界。

    参数:
    masks (np.ndarray): 形状为 (N, H, W) 的二值 mask 数组。
    show_edge (bool): 是否绘制 mask 的边界，默认为 True。
    """
    if len(masks) == 0:
        return
    ax = plt.gca()
    ax.set_autoscale_on(False)

    img = np.ones((masks.shape[1], masks.shape[2], 4))
    img[:, :, 3] = 0
    for i, m in enumerate(masks):
        cmap = plt.get_cmap("tab10")
        cmap_idx = 4
        color = np.array([*cmap(cmap_idx)[:3], 0.6])
        color_mask = color
        # color_mask = np.concatenate([np.random.random(3), [0.6]])
        m = m.astype(bool)

        # 填充 mask
        img[m] = color_mask

        # 如果需要绘制边界
        if show_edge:
            # 找到 mask 的边缘
            eroded = binary_erosion(m, structure=np.ones((3, 3)))
            edge = m & ~eroded

            # 绘制描边
            img[edge] = [0, 0, 0, 1]  # 黑色描边，可以根据需要调整颜色

    ax.imshow(img)

def plot_mask(image: np.ndarray, masks: np.ndarray, save_path):
    plt.figure(figsize=(10, 10))
    plt.imshow(image, alpha=1)
    show_anns(masks)
    plt.axis('off')
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)

def compute_iou_matrix_cpu_np(ax: np.ndarray, bx: np.ndarray, device=None) -> np.ndarray:
    """
    高效计算 IoU 矩阵（直接操作 uint8 numpy 数组）
    Args:
        ax (np.ndarray): uint8 类型，形状为 (N, H, W)，取值为 0/1
        bx (np.ndarray): uint8 类型，形状为 (M, H, W)，取值为 0/1，M < 5
    Returns:
        np.ndarray: IoU 矩阵，形状为 (N, M)
    """
    # 展平掩码为 (N, H*W) 和 (M, H*W)，利用 uint8 节省内存
    ax_flat = ax.reshape(ax.shape[0], -1)  # (N, H*W)
    bx_flat = bx.reshape(bx.shape[0], -1)  # (M, H*W)

    # 计算交集矩阵 (N, M) —— 使用 uint32 避免求和溢出
    intersection = np.dot(ax_flat.astype(np.uint32), bx_flat.T.astype(np.uint32))

    # 计算每个掩码的像素和 (直接求和 uint8 结果为整数)
    ax_sum = ax_flat.sum(axis=1, dtype=np.uint32)  # (N,)
    bx_sum = bx_flat.sum(axis=1, dtype=np.uint32)  # (M,)

    # 计算并集矩阵 (N, M)
    union = ax_sum[:, None] + bx_sum - intersection

    # 计算 IoU，处理除零问题
    iou_matrix = np.divide(
        intersection, 
        union, 
        out=np.zeros_like(intersection, dtype=np.float32), 
        where=(union != 0)
    )
    return iou_matrix

def compute_iou_matrix_cpu_torch(ax: np.ndarray, bx: np.ndarray, device=None) -> np.ndarray:
    """
    计算 IoU 矩阵（优化版，全程在 CPU 处理）
    Args:
        ax (np.ndarray): 第一个输入的掩码，形状为 (N, H, W)，bool 类型
        bx (np.ndarray): 第二个输入的掩码，形状为 (M, H, W)，bool 类型，M < 5
    Returns:
        np.ndarray: IoU 矩阵，形状为 (N, M)
    """
    # 直接将 numpy 转换为 Tensor（共享内存，无拷贝）
    ax_t = torch.from_numpy(ax).float()  # shape (N, H, W)
    bx_t = torch.from_numpy(bx).float()  # shape (M, H, W)

    # 展平掩码
    ax_flat = ax_t.flatten(start_dim=1)  # (N, H*W)
    bx_flat = bx_t.flatten(start_dim=1)  # (M, H*W)

    # 计算交集矩阵 (N, M)
    intersection = ax_flat @ bx_flat.T  # 矩阵乘法

    # 计算各掩码的像素和
    ax_sum = ax_flat.sum(dim=1)  # (N,)
    bx_sum = bx_flat.sum(dim=1)  # (M,)

    # 计算并集并避免除以零
    union = ax_sum.unsqueeze(1) + bx_sum.unsqueeze(0) - intersection
    iou_matrix = torch.where(
        union > 0,
        intersection / union,
        torch.zeros_like(intersection)
    )

    return iou_matrix.numpy()

def compute_iou_matrix(ax: torch.Tensor, bx: torch.Tensor, device: str) -> torch.Tensor:
    """
    计算 IoU 矩阵。
    Args:
        ax (torch.Tensor): 第一个输入的掩码，形状为 (N, H, W)。
        bx (torch.Tensor): 第二个输入的掩码，形状为 (M, H, W)。
        device (str): 计算设备。
    Returns:
        torch.Tensor: IoU 矩阵，形状为 (N, M)。
    """
    ax = torch.as_tensor(ax).to(device).float()
    bx = torch.as_tensor(bx).to(device).float()

    # 展平为二维张量 (N, H*W) 和 (M, H*W)
    ax_flat = ax.flatten(start_dim=1)  # (N, H*W)
    bx_flat = bx.flatten(start_dim=1)  # (M, H*W)

    # 计算交集矩阵 (N, M)
    intersection = ax_flat @ bx_flat.T  # 矩阵乘法实现高效计算

    # 计算每个样本的像素和
    ax_sum = ax_flat.sum(dim=1)  # (N,)
    bx_sum = bx_flat.sum(dim=1)  # (M,)

    # 计算并集矩阵 (N, M)
    union = ax_sum.unsqueeze(1) + bx_sum.unsqueeze(0) - intersection

    # 计算 IoU
    iou_matrix = intersection / union

    iou_matrix = iou_matrix.cpu().numpy()

    return iou_matrix