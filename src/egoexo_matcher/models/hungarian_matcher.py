# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Modules to compute the matching cost and solve the corresponding LSAP.
"""
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

class HungarianMatcher(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network

    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-1 matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    def __init__(self, gt_weight=1000):
        """Creates the matcher
        """
        super().__init__()
        self.gt_weight = gt_weight

    @torch.no_grad()
    def forward(self, sim_matrix: torch.Tensor, num_gts):
        # TODO: gt iou > 0.5 的可以处理掉
        sim_matrix = sim_matrix.clone().cpu()

        # add weight to be chosen
        # sim_matrix[-num_gts:] = sim_matrix[-num_gts:] + self.gt_weight

        # topk = 5
        # for i, sim in enumerate(sim_matrix):
        #     exclude_indices = torch.argsort(sim, descending=True)[topk:]
        #     sim_matrix[i][exclude_indices] = 0

        row_indices, col_indices = linear_sum_assignment(
            sim_matrix,
            maximize=True
        )

        row_indices = torch.as_tensor(row_indices, dtype=torch.int64)
        col_indices = torch.as_tensor(col_indices, dtype=torch.int64)
        mix_indices = torch.argmax(sim_matrix, dim=-1)
        mix_indices[row_indices] = col_indices

        return mix_indices

def build_matcher():
    return HungarianMatcher()
