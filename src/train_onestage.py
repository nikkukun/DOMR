
from pycocotools import mask as mask_utils
from egoexo_matcher.models.mlp import MLP
import utils
import time
import torch.nn.functional as F
from tqdm import tqdm
from train_uniow import get_bboxes
import numpy as np
from sam2.automatic_mask_generator import SAM2ImagePredictor
from sam2.build_sam import build_sam2
from dataloader_scene_cost_fix import getDataloader
from yolouniow import get_predictor
import argparse

from typing import Tuple, Optional
from collections import OrderedDict

import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
# DEBUG: DistributedSampler 没用到
from torch.utils.data.distributed import DistributedSampler

import cv2
from utils import timer

from torch.optim import lr_scheduler
import logging

# 配置 logger
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("training.log"),  # 记录到文件
        logging.StreamHandler()              # 同时输出到控制台
    ]
)
logger = logging.getLogger(__name__)

def pad_dimension_to_length(tensor: torch.Tensor, dim: int, target_length: int, pad_value: float = 0) -> torch.Tensor:
    """
    将张量的指定维度填充到目标长度。

    Args:
        tensor (torch.Tensor): 输入张量。
        dim (int): 需要填充的维度索引（从 0 开始）。
        target_length (int): 目标长度。
        pad_value (float): 填充值，默认为 0。

    Returns:
        torch.Tensor: 填充后的张量。
    """
    # 获取当前维度的长度
    current_length = tensor.size(dim)

    # 如果当前长度已经大于等于目标长度，则直接返回
    if current_length > target_length:
        assert False
        return tensor

    # 计算需要填充的长度
    pad_length = target_length - current_length

    # 构造 pad 参数
    # F.pad 的 pad 参数是一个元组，表示每个维度的填充量（从最后一个维度开始）
    # 例如，对于一个 3D 张量 (B, C, H, W)，pad 参数的顺序是 (W_left, W_right, H_left, H_right, C_left, C_right, B_left, B_right)
    # 因此，我们需要根据 dim 计算 pad 参数
    pad = [0] * (2 * tensor.dim())  # 初始化所有维度不填充
    pad[-(2 * (dim + 1))] = 0  # 填充维度的左侧
    pad[-(2 * (dim + 1)) + 1] = pad_length  # 填充维度的右侧

    # 使用 F.pad 进行填充
    padded_tensor = F.pad(tensor, pad=tuple(
        pad), mode='constant', value=pad_value)

    return padded_tensor

from torch import Tensor

class TransformerDecoderLayerPE(nn.TransformerDecoderLayer):
    def __init__(self, *args, **kwargs):
        super(TransformerDecoderLayerPE, self).__init__(*args, **kwargs)

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_pe: Tensor,
        memory_pe: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        tgt_is_causal: bool = False,
        memory_is_causal: bool = False,
    ) -> Tensor:
        r"""Pass the inputs (and mask) through the decoder layer.

        Args:
            tgt: the sequence to the decoder layer (required).
            memory: the sequence from the last layer of the encoder (required).
            tgt_mask: the mask for the tgt sequence (optional).
            memory_mask: the mask for the memory sequence (optional).
            tgt_key_padding_mask: the mask for the tgt keys per batch (optional).
            memory_key_padding_mask: the mask for the memory keys per batch (optional).
            tgt_is_causal: If specified, applies a causal mask as tgt mask.
                Mutually exclusive with providing tgt_mask. Default: ``False``.
            memory_is_causal: If specified, applies a causal mask as tgt mask.
                Mutually exclusive with providing memory_mask. Default: ``False``.
        Shape:
            see the docs in Transformer class.
        """
        # see Fig. 1 of https://arxiv.org/pdf/2002.04745v1.pdf

        x = tgt
        if self.norm_first:
            raise NotImplementedError()
            x = x + self._sa_block(self.norm1(x), tgt_mask, tgt_key_padding_mask, tgt_is_causal)
            x = x + self._mha_block(self.norm2(x), memory, memory_mask, memory_key_padding_mask, memory_is_causal)
            x = x + self._ff_block(self.norm3(x))
        else:
            x = self.norm1(x + self._sa_block(x, tgt_pe, tgt_mask, tgt_key_padding_mask, tgt_is_causal))
            x = self.norm2(x + self._mha_block(x, memory, tgt_pe, memory_pe, memory_mask, memory_key_padding_mask, memory_is_causal))
            x = self.norm3(x + self._ff_block(x))

        return x

    # self-attention block
    def _sa_block(self, x: Tensor, x_pe: Tensor,
                  attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor], is_causal: bool = False) -> Tensor:
        x = self.self_attn(x + x_pe, x + x_pe, x,
                           attn_mask=attn_mask,
                           key_padding_mask=key_padding_mask,
                           is_causal=is_causal,
                           need_weights=False)[0]
        return self.dropout1(x)

    # multihead attention block
    def _mha_block(self, x: Tensor, mem: Tensor, x_pe: Tensor, mem_pe: Tensor,
                   attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor], is_causal: bool = False) -> Tensor:
        x = self.multihead_attn(x + x_pe, mem + mem_pe, mem,
                                attn_mask=attn_mask,
                                key_padding_mask=key_padding_mask,
                                is_causal=is_causal,
                                need_weights=False)[0]
        return self.dropout2(x)

class TransformerDecoderIntermediate(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super(TransformerDecoderIntermediate, self).__init__()
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers)

    def forward(self, src, src_pe, tgt, tgt_pe, src_key_padding_mask):
        intermediate_outputs = []  # 清空之前的输出
        output = src
        for layer in self.transformer_encoder.layers:
            output = layer(tgt=output,
                           memory=tgt,
                           tgt_pe=src_pe,
                           memory_pe=tgt_pe,
                           tgt_key_padding_mask=src_key_padding_mask)
            intermediate_outputs.append(output)  # 保存每一层的输出
        return output, intermediate_outputs

class AttentionModel(nn.Module):
    def __init__(self,
                 dim_mask=256,
                 dim_text=512,
                 dim_fuse=256,
                 dim_mask_feat=32+64,
                 use_text=False,
                 use_mask_feat=False,
                 n_heads=8, num_layers=6,
                 use_mlp_sim=False,
                 use_bce_loss=False,
                 not_use_sam_pe=False,
                 load_from: Optional[str] = None):
        """
        Args:
            d_model (int): 模型的特征维度。
            proj_dim (int): 投影层的输出维度。
            n_heads (int): 注意力头的数量。
            load_from (Optional[str]): 预训练权重路径。
        """
        super().__init__()
        encoder_layer = TransformerDecoderLayerPE(
            d_model=dim_fuse,
            nhead=n_heads,
            batch_first=True
        )
        # self.transformer_encoder = nn.TransformerEncoder(
        #     encoder_layer, num_layers=num_layers)
        self.transformer_encoder = TransformerDecoderIntermediate(
            encoder_layer, num_layers=num_layers)

        self.embed_proj1 = nn.Linear(dim_fuse, dim_fuse)
        self.embed_proj2 = nn.Linear(dim_fuse, dim_fuse)
        self.pos_embeds = nn.Embedding(2, dim_fuse)
        self.ego_image_pe = nn.Embedding(1, dim_fuse)
        self.exo_image_pe = nn.Embedding(1, dim_fuse)
        self.epsilon = 1e-6

        self.mask_proj = nn.Linear(dim_mask, dim_fuse)

        self.not_use_sam_pe = not_use_sam_pe

        self.use_text = use_text
        if use_text:
            self.text_proj = nn.Linear(dim_text, dim_fuse)

        self.use_mask_feat = use_mask_feat
        if use_mask_feat:   
            self.mask_feat_proj = nn.Linear(dim_mask_feat, dim_fuse)

        self.use_mlp_sim = use_mlp_sim
        if use_mlp_sim:
            self.mlps = nn.ModuleList([
                MLP(input_dim=dim_fuse * 2,
                    hidden_dim=dim_fuse * 2,
                    output_dim=1,
                    num_layers=3)
                for _ in range(num_layers)
            ])
        else:
            self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.use_bce_loss = use_bce_loss

        if load_from is not None:
            self._load_ckpt(load_from)

    def _load_ckpt(self, ckpt_path):
        """
        加载预训练权重。
        Args:
            ckpt_path (str): 权重文件路径。
        """
        print(f'LOADING attention model: {ckpt_path}')
        ckpt = torch.load(ckpt_path, map_location='cpu')  # 加载到 CPU
        state_dict = ckpt['model']

        # 如果模型是 DDP 包装的，去掉 state_dict 中的 'module.' 前缀
        if isinstance(self, DDP):
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k.startswith('module.'):
                    k = k[7:]  # 去掉 'module.' 前缀
                new_state_dict[k] = v
            state_dict = new_state_dict

        self.load_state_dict(state_dict)
        print(f"Successfully loaded checkpoint from {ckpt_path}")

    def _pad_embeds(self, embeds_list):
        bs = len(embeds_list)
        device = next(self.parameters()).device

        max_len = 0
        for embeds in embeds_list:
            max_len = max(len(embeds), max_len)

        padded_embeds_list = []
        masks = torch.zeros((len(embeds_list), max_len)).to(device).bool()
        for b in range(bs):
            embeds = embeds_list[b]
            num_embeds = len(embeds)
            masks[b, :num_embeds] = True
            # (len, dim)
            padded_embeds = torch.Tensor(embeds).to(device)
            # (max_len, dim)
            padded_embeds = pad_dimension_to_length(
                padded_embeds, dim=0, target_length=max_len, pad_value=0)
            padded_embeds_list.append(padded_embeds)

        padded_embeds = torch.stack(padded_embeds_list, dim=0)

        return padded_embeds, masks

    def forward(self,
                embed1, embed2,
                text_embed1, text_embed2,
                mask_embed1, mask_embed2,
                pe1, pe2,
                intermediate_data,
                sam_predictor,
                return_intermediate=False):
        """
        前向传播。
        Args:
            embed1 (torch.Tensor): 第一个输入的嵌入，形状为 (B, N1, D)，其中 B 是批量大小，N1 是对象数量，D 是特征维度。
            embed2 (torch.Tensor): 第二个输入的嵌入，形状为 (B, N2, D)。
            mask1 (Optional[torch.Tensor]): 第一个输入的掩码，形状为 (B, N1)。
            mask2 (Optional[torch.Tensor]): 第二个输入的掩码，形状为 (B, N2)。
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 两个投影后的嵌入，形状分别为 (B, N1, D) 和 (B, N2, proj_dim)。
        """
        embed1, mask1 = self._pad_embeds(embed1)
        embed2, mask2 = self._pad_embeds(embed2)

        bs, num_objs1, _ = embed1.shape
        _, num_objs2, _ = embed2.shape

        embed1 = self.mask_proj(embed1)
        embed2 = self.mask_proj(embed2)

        if self.use_text:
            text_embed1, mask1 = self._pad_embeds(text_embed1)
            text_embed2, mask2 = self._pad_embeds(text_embed2)
            embed1 = embed1 + self.text_proj(text_embed1)
            embed2 = embed2 + self.text_proj(text_embed2)
            
        if self.use_mask_feat:
            mask_embed1, mask1 = self._pad_embeds(mask_embed1)
            mask_embed2, mask2 = self._pad_embeds(mask_embed2)
            embed1 = embed1 + self.mask_feat_proj(mask_embed1)
            embed2 = embed2 + self.mask_feat_proj(mask_embed2)

        # 位置编码
        pos_embeds = torch.zeros(
            (bs, num_objs1 + num_objs2), device=embed1.device).long()
        pos_embeds[:, :num_objs1] = 0
        pos_embeds[:, num_objs1:] = 1
        pos_embeds = self.pos_embeds(pos_embeds)  # (B, N1 + N2, D)

        if not self.not_use_sam_pe:
            pe1, _ = self._pad_embeds(pe1)
            pe2, _ = self._pad_embeds(pe2)

            # (bs, num_objs, 3, dim) -> (bs, num_objs, dim)
            pe1 = pe1[:, :, 0] + pe1[:, :, 1]
            pe2 = pe2[:, :, 0] + pe2[:, :, 1]
            pe = torch.concat([pe1, pe2], dim=1)
            pos_embeds = pos_embeds + pe

        # 拼接嵌入并添加位置编码
        embeds = torch.cat([embed1, embed2], dim=1)   # (B, N1 + N2, D)

        # 生成 padding mask
        if mask1 is not None and mask2 is not None:
            padding_mask = torch.cat(
                [mask1, mask2], dim=1).bool()  # (B, N1 + N2)
        else:
            padding_mask = None

        # image embed
        image_embedding = []
        for b in range(bs):
            # (1, dim=256, h=64, w=64) -> (1, dim, h, w + w)
            image_embedding_b = torch.concat([
                intermediate_data[0][b]['image_embeddings'].float().clone().cuda(),
                intermediate_data[1][b]['image_embeddings'].float().clone().cuda(),
            ], dim=-1)
            image_embedding.append(image_embedding_b)
        image_embedding = torch.concat(image_embedding, dim=0)
        # (bs, 2hw, dim)
        image_embedding = image_embedding.flatten(2).transpose(1, 2)
        # image_embedding = torch.repeat_interleave(image_embedding, embeds.shape[0], dim=0)

        image_pe = sam_predictor.model.sam_prompt_encoder.get_dense_pe()
        # (1, dim=256, h=64, w=64) -> (1, dim, h, w + w)
        image_pe = torch.concat([
            image_pe + self.ego_image_pe.weight.view(1, -1, 1, 1),
            image_pe + self.exo_image_pe.weight.view(1, -1, 1, 1),
        ], dim=-1)
        image_pe = torch.repeat_interleave(image_pe, embeds.shape[0], dim=0)
        # (bs, 2hw, dim)
        image_pe = image_pe.flatten(2).transpose(1, 2)

        # 通过注意力层
        output, intermediate_outputs = self.transformer_encoder(
            src=embeds, 
            src_pe=pos_embeds,
            tgt=image_embedding,
            tgt_pe=image_pe,
            src_key_padding_mask=~padding_mask,
        )  # (B, N1 + N2, D)

        def post_process(output):
            # 分割并投影
            embed1_out = self.embed_proj1(output[:, :num_objs1])  # (B, N1, D)
            embed2_out = self.embed_proj2(
                output[:, num_objs1:])  # (B, N2, proj_dim)

            def to_list(embeds, mask):
                embed_list = []
                for b in range(bs):
                    embed = embeds[b][mask[b]]
                    embed_list.append(embed)
                return embed_list

            embed1_out = to_list(embed1_out, mask1)
            embed2_out = to_list(embed2_out, mask2)

            return (embed1_out, embed2_out)

        # embed_out = post_process(output)
        # embed_intermediates = None
        if return_intermediate:
            embed_intermediates = []
            for intermediate in intermediate_outputs:
                embed_intermediates.append(post_process(intermediate))
            return embed_intermediates
        else:
            embed_out = post_process(output)
            return embed_out

    def _set_ignored_label(self, indices, weights, threshold=0.5):
        ret = indices.copy()
        for i in range(indices.shape[0]):
            w = weights[indices[i]]
            if w < threshold:
                ret[i] = -100
        return ret

    def contrastive_loss(self,
                         embeds1: torch.Tensor,
                         embeds2: torch.Tensor,
                         indices: Tuple[torch.Tensor, torch.Tensor],
                         cls_weights,
                         layer_id=None,
                         ):
        """
        计算对比损失。
        Args:
            embeds1 (torch.Tensor): 第一个输入的嵌入，形状为 (B, N1, D)。
            embeds2 (torch.Tensor): 第二个输入的嵌入，形状为 (B, N2, D)。
        Returns:
            torch.Tensor: 对比损失值。
        """
        indices1, indices2 = indices
        cls_weights1, cls_weights2 = cls_weights
        bs = len(embeds1)

        total_loss = 0.0
        for b in range(bs):
            logits = self.get_sim_matrix(
                embeds1[b], embeds2[b], layer_id=layer_id)  # (N1, N2)
            logits_t = logits.transpose(-2, -1)  # (N2, N1)

            # 提取当前样本的有效索引
            valid_idx1 = indices1[b]
            valid_idx2 = indices2[b]

            # cls_weight1 = torch.Tensor(cls_weights1[b]).to(logits.device) + self.epsilon
            # cls_weight2 = torch.Tensor(cls_weights2[b]).to(logits.device) + self.epsilon

            cls_weight1 = cls_weights1[b]
            cls_weight2 = cls_weights2[b]

            valid_label1 = self._set_ignored_label(
                valid_idx1, cls_weight1, 0.5)
            valid_label2 = self._set_ignored_label(
                valid_idx2, cls_weight2, 0.5)

            valid_label1 = torch.as_tensor(valid_label1).to(logits.device)
            valid_label2 = torch.as_tensor(valid_label2).to(logits.device)

            valid_idx1 = torch.as_tensor(valid_idx1).to(logits.device)
            valid_idx2 = torch.as_tensor(valid_idx2).to(logits.device)

            pos_mask1 = (valid_label1 != -100)
            pos_mask2 = (valid_label2 != -100)

            # 计算正样本的相似度
            # sim = logits[valid_idx1, valid_idx2]  # (K1, K2)
            # target = torch.arange(len(valid_idx1), device=sim.device)

            loss = self._contrastive_loss(
                logits[valid_idx1][pos_mask1],
                valid_label2[pos_mask1],
                ignore_index=-100)
            loss = torch.nan_to_num(loss)

            loss_t = self._contrastive_loss(
                logits_t[valid_idx2][pos_mask2],
                valid_label1[pos_mask2],
                ignore_index=-100)
            loss_t = torch.nan_to_num(loss_t)

            total_loss += (loss + loss_t) / 2

            # print(loss, loss_t)

        return total_loss / bs

    def _contrastive_loss(self, preds, labels, ignore_index=-100):
        '''
        Args:
            - preds (torch.Tensor): (N2, N1)
            - labels (torch.Tensor): (N2)
        '''
        if self.use_bce_loss:
            pos_mask2 = (labels != ignore_index)  # (N2,)
            logits_t_filtered = preds[pos_mask2]  # (K, N1)
            valid_label1_filtered = labels[pos_mask2]  # (K,)

            num_classes = logits_t_filtered.size(1)  # N1
            target_one_hot = F.one_hot(
                valid_label1_filtered, num_classes=num_classes).float()  # (K, N1)

            loss = F.binary_cross_entropy_with_logits(
                logits_t_filtered,
                target_one_hot,
                reduction='mean')
            weight = 10
            loss = loss * weight

            return loss
        else:
            loss = F.cross_entropy(
                preds,
                labels,
                ignore_index=ignore_index,
                reduction='mean')

            return loss

    def get_sim_matrix(self, embeds1: torch.Tensor, embeds2: torch.Tensor, layer_id=None) -> torch.Tensor:
        """
        计算相似度矩阵。
        Args:
            embeds1 (torch.Tensor): 第一个输入的嵌入，形状为 (N1, D)。
            embeds2 (torch.Tensor): 第二个输入的嵌入，形状为 (N2, D)。
        Returns:
            torch.Tensor: 相似度矩阵，形状为 (N1, N2)。
        """
        if self.use_mlp_sim:
            n1, dim = embeds1.shape
            n2, dim = embeds2.shape

            embeds = torch.cat([
                embeds1.unsqueeze(1).expand(n1, n2, dim),
                embeds2.unsqueeze(0).expand(n1, n2, dim)
            ], dim=2)

            if layer_id is None:
                layer_id = -1
            logits = self.mlps[layer_id](embeds)
            # logit_scale = self.logit_scale.exp()
            # logits = logits * logit_scale
            logits = logits.squeeze(-1)

            return logits
        else:
            # 归一化特征
            embeds1 = embeds1 / \
                (embeds1.norm(p=2, dim=-1, keepdim=True) + self.epsilon)
            embeds2 = embeds2 / \
                (embeds2.norm(p=2, dim=-1, keepdim=True) + self.epsilon)

            # 计算相似度矩阵
            logit_scale = self.logit_scale.exp()
            logits = torch.matmul(
                embeds1, embeds2.transpose(-1, -2)) * logit_scale  # (B, N1, N2)
            return logits

from egoexo_matcher.mask.utils import compute_iou_matrix

def parse_args():
    parser = argparse.ArgumentParser(
        description="Distributed Training with Cross-Attention")

    # 训练参数
    parser.add_argument("--batch-size", type=int, default=1,
                        help="input batch size for training (default: 32)")
    parser.add_argument("--epochs", type=int, default=12,
                        help="number of epochs to train (default: 10)")
    parser.add_argument("--lr", type=float, default=5e-3,
                        help="learning rate (default: 1e-4)")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--clip-max-norm", type=float, default=1)
    parser.add_argument("--lr-drop", type=int, default=8)
    # parser.add_argument("--lr-drop", type=float, default=1e-4)
    parser.add_argument("--lr-drops", type=int, nargs='+',
                        default=[], help="List of epochs to drop LR")

    # 模型参数
    parser.add_argument("--dim-mask", type=int, default=256)
    parser.add_argument('--use-text', action='store_true')
    parser.add_argument('--use-mask-feat', action='store_true')
    parser.add_argument("--dim-text", type=int, default=512)
    parser.add_argument("--dim-fuse", type=int, default=128)
    parser.add_argument("--dim-mask-feat", type=int, default=64+32)
    parser.add_argument("--text-embed-path", type=str, default='text_embed.pt')
    parser.add_argument("--n-heads", type=int, default=8,
                        help="number of attention heads (default: 8)")
    parser.add_argument("--num-layers", type=int, default=6)

    # 分布式参数
    parser.add_argument("--local-rank", type=int, default=-1,
                        help="local rank for distributed training")

    # 数据参数
    parser.add_argument("--num-samples", type=int, default=1000,
                        help="number of samples in synthetic dataset (default: 1000)")
    parser.add_argument("--num-workers", type=int, default=2,
                        help="number of data loading workers (default: 4)")
    parser.add_argument("--device", type=str, default='cuda:0')
    parser.add_argument("--work-dir", type=str, default='exps')

    parser.add_argument("--exp-name", type=str, default='exp_name')
    parser.add_argument("--resume", type=str, default='')

    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--eval', action='store_true')

    parser.add_argument('--use-intermediate', action='store_true')
    parser.add_argument('--use-mlp-sim', action='store_true')
    parser.add_argument('--use-bce-loss', action='store_true')
    parser.add_argument('--not-use-sam-pe', action='store_true')
    parser.add_argument("--num-proposals", type=int, default=160)

    parser.add_argument("--num-train", type=int, default=10000)
    parser.add_argument("--num-val", type=int, default=2000)

    args = parser.parse_args()
    return args

def prepare(args):
    device = f'cuda:{args.local_rank}'

    train_dir_list = [
        './data/downsampled_data']  # please update to your local data path

    trainLoader, valLoader, valLoader_full = getDataloader(
        train_dir_list=train_dir_list,
        batch_size=args.batch_size,
        img_size=(480, 480),
        reverse=args.reverse,
        local_rank=args.local_rank,
        num_val=args.num_val,
        return_valloader_full=True,
        num_proposals=args.num_proposals
    )

    # DEBUG:
    # trainLoader_iter = iter(trainLoader)
    # trainLoader_iter = None
    # valLoader_iter = iter(valLoader)

    # yolowd
    yolowd_predictor = get_predictor(device=device)
    # yolowd_predictor = None

    # sam2
    # sam2_checkpoint = "../checkpoints/sam2.1_hiera_tiny.pt"
    # model_cfg = "../sam2/configs/sam2.1/sam2.1_hiera_t.yaml"

    sam2_checkpoint = "../checkpoints/sam2.1_hiera_base_plus.pt"
    model_cfg = "../sam2/configs/sam2.1/sam2.1_hiera_b+.yaml"

    # if args.device == "cuda":
    #     # use bfloat16 for the entire notebook
    #     torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    #     # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
    #     if torch.cuda.get_device_properties(0).major >= 8:
    #         torch.backends.cuda.matmul.allow_tf32 = True
    #         torch.backends.cudnn.allow_tf32 = True

    sam2 = build_sam2(model_cfg, sam2_checkpoint,
                      device=device, apply_postprocessing=False)
    print(f'load sam2 to device: {device}')
    sam_predictor = SAM2ImagePredictor(sam2)

    text_embeds = torch.load(args.text_embed_path,
                             map_location='cpu').to(device)

    return yolowd_predictor, sam_predictor, trainLoader, valLoader, text_embeds, valLoader_full

def predict_masks(mask_generator,
                  image,
                  bboxes):
    '''
    Args:
        - image: (h, w, 3)
        - mask_gts: Tensor(n_masks, h, w)
    '''
    # mask_gts = torch.cat(mask_gts, dim=0)

    # (h, w, 3)
    image = image.numpy()
    # image = image.astype(np.uint8)

    if bboxes.shape[0] == 0:
        raise NotImplementedError()

    import time
    st = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        mask_generator.set_image(image)
        # masks: (n_masks, 1, h, w)
        # embeds: (n_masks, 1, hdim=256)
        ed = time.time()
        print('sub: encode', ed - st)
        masks, scores, _, intermediate_data = mask_generator.predict(
            point_coords=None,
            point_labels=None,
            box=bboxes,
            multimask_output=False,
            return_intermediate=True,
        )
        ed = time.time()
        print('sub: predict', ed - st)

    embeds = intermediate_data['mask_tokens_out']
    # TODO: intermediate data 全都需要 float32
    embeds = embeds.to(dtype=torch.float32)

    # (num_masks, 1~, h, w)
    masks = masks.astype(bool)
    if len(masks.shape) == 4:
        # (n_masks, h, w)
        masks = masks[:, 0, :, :]
        # (n_masks, hdim=256)
        embeds = embeds[:, 0, :]

    return masks, scores, embeds, intermediate_data

def get_relevant_masks(mask_generator, image, mask_gts, bboxes, relevant_only=True,
                       cache_data=None, use_gt=False, num_gts=0, device='cuda') -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    '''
    Args:
        - image: (bs, h, w, 3)
        - mask_gts: [(1, h, w)]
    '''
    bs = len(image)

    relevant_mask_list = []
    max_iou_list = []
    relevant_embeds_list = []
    max_iou_idx_list = []
    masks_list = []
    embeds_list = []
    max_ious_list = []
    max_gt_ious_list = []

    intermediate_data_list = []

    for b in range(bs):
        # # # timer.tick()
        # (n_masks, h, w)
        # # timer.tick()
        if cache_data[b]:
            masks = cache_data[b]['masks']
            # masks = mask_utils.decode(cache_data[b]['masks'])
            intermediate_data = cache_data[b]['intermediate_data']
            # embeds = cache_data[b]['embeds'].to(device, dtype=torch.float32)
            embeds = intermediate_data['mask_tokens_out'].float().cuda()
            embeds = embeds[:, 0, :]
        else:
            
            st = time.time()
            masks, _, embeds, intermediate_data = predict_masks(mask_generator,
                                                                image[b],
                                                                # mask_gts[b],
                                                                bboxes[b])
            ed = time.time()
            print('sub: ', ed - st)

        intermediate_data_list.append(intermediate_data)
        # # timer.tick('get cache data')

        max_ious = compute_iou_matrix(mask_gts[b], masks, device)

        # # timer.tick('compute iou')

        # 找到最大 IoU 的索引
        max_iou_idx = np.argmax(max_ious, axis=1)

        # 获取最大 IoU 和对应的掩码
        num_objs = mask_gts[b].shape[0]

        indices = np.arange(num_objs)
        max_iou = max_ious[indices, max_iou_idx]
        relevant_mask = masks[max_iou_idx]
        relevant_embeds = embeds[max_iou_idx]

        max_gt_ious = np.max(max_ious, axis=0)

        relevant_mask_list.append(relevant_mask)
        max_iou_list.append(max_iou)
        relevant_embeds_list.append(relevant_embeds)
        max_iou_idx_list.append(max_iou_idx)
        masks_list.append(masks)
        embeds_list.append(embeds)
        max_ious_list.append(max_ious)
        max_gt_ious_list.append(max_gt_ious)

        # # timer.tick('pos process')

    return relevant_mask_list, max_iou_list, relevant_embeds_list, max_iou_idx_list, masks_list, embeds_list, max_ious_list, max_gt_ious_list, intermediate_data_list

def masks_to_xyxy_bboxes(masks):
    '''
    Args:
        - masks: [Tensor(1, h, w)]
    Returns:
        - xyxy_bboxes: np.array[num_objs, 4]
    '''
    xyxy_bboxes = []
    for mask in masks:
        mask = np.array(mask)
        if mask.sum() == 0:
            xyxy_bboxes.append([0, 0, 0, 0])
        else:
            rows = np.any(mask, axis=-1)
            cols = np.any(mask, axis=-2)
            y_min, y_max = np.where(rows)[-1][[0, -1]]
            x_min, x_max = np.where(cols)[-1][[0, -1]]
            xyxy_bboxes.append([x_min, y_min, x_max + 1, y_max + 1])

    xyxy_bboxes = np.array(xyxy_bboxes)
    return xyxy_bboxes

from egoexo_matcher.mask.mask_feature import get_mask_feature

def get_embeddings(batch, text_embeds,
                   yolowd_predictor, sam_predictor, use_gt=False, device='cuda'):
    # put all into cuda
    # bs * [(num_masks, h, w)]
    masks1 = batch['masks1']
    masks2 = batch['masks2']

    # (bs, h, w, 3)
    img1 = batch['img1']
    img2 = batch['img2']

    img_path1 = batch['img_path1']
    img_path2 = batch['img_path2']

    cache_data1 = batch['cache_data1']
    cache_data2 = batch['cache_data2']

    idx = batch['idx']

    bs = len(masks1)

    # # timer.tick()

    force = False
    if force:
        cache_data1 = [None] * bs
        cache_data2 = [None] * bs

    # def to_bool(mask2):
    #     mask2 = mask2.numpy()
    #     mask2 = mask2.squeeze(1)
    #     return mask2

    save_image = False

    # timer = time.time()

    # bs * (num_bboxes, 4)

    import time

    st = time.time()
    bboxes1, labels1 = get_bboxes(yolowd_predictor, img_path1,
                                  save_image, 'ego_bbox.png',
                                  cache_data=cache_data1)
    bboxes2, labels2 = get_bboxes(yolowd_predictor, img_path2,
                                  save_image, 'exo_bbox.png',
                                  cache_data=cache_data2)
    ed = time.time()
    print('yolo:', ed - st)

    # # timer.tick('get_embeddings: get_bboxes')

    all_text_embeds1, all_text_embeds2 = [], []
    for b in range(bs):
        all_text_embeds1.append(text_embeds[labels1[b]])
        all_text_embeds2.append(text_embeds[labels2[b]])

    def save_labels(img_path, labels, force=False):
        path = img_path.replace('/', '=')
        path = 'extracted_data_with_text/' + path
        path = path[:-4] + '.pt'
        if not force and os.path.exists(path):
            return

        # print(f'save to {path}')

        data = {
            # np(num_objs, 4)
            "labels": labels,
            # "masks": masks,
            # tensor(num_objs, 256)
            # "embeds": embeds.cpu(),
        }

        torch.save(data, path)

    # if int(os.environ["LOCAL_RANK"]) == 0:
    #     print('get bboxes', time.time() - timer)
    # timer = time.time()

    num_gts_list = []
    for b in range(bs):
        num_gts = len(masks1[b])
        num_gts_list.append(num_gts)
        if use_gt:
            if not cache_data1[b]:
                gt_bboxes1 = masks_to_xyxy_bboxes(masks1[b])
                bboxes1[b] = np.concatenate([bboxes1[b], gt_bboxes1], axis=0)

            if not cache_data2[b]:
                gt_bboxes2 = masks_to_xyxy_bboxes(masks2[b])
                bboxes2[b] = np.concatenate([bboxes2[b], gt_bboxes2], axis=0)

    # relevant_only = not use_gt
    # if int(os.environ["LOCAL_RANK"]) == 0:
    #     print('enhance gt', time.time() - timer)
    # timer = time.time()

    # # timer.tick('get_embeddings: pad gt')

    st = time.time()
    pred_masks1, pred_ious1, embeds1, max_indices1, all_masks1, all_embeds1, all_ious1, max_gt_ious1, intermediate_data_list1 = get_relevant_masks(
        sam_predictor, img1, masks1, bboxes1,
        relevant_only=True,
        use_gt=use_gt,
        cache_data=cache_data1,
        device=device)
    pred_masks2, pred_ious2, embeds2, max_indices2, all_masks2, all_embeds2, all_ious2, max_gt_ious2, intermediate_data_list2 = get_relevant_masks(
        sam_predictor, img2, masks2, bboxes2,
        relevant_only=True,
        use_gt=use_gt,
        cache_data=cache_data2,
        device=device)
    ed = time.time()
    print('sam:', ed - st)

    # # timer.tick('get_embeddings: get revelant mask')

    # for b in range(bs):
    #     save_labels(
    #         img_path1[b],
    #         labels1[b],
    #         force=force,
    #     )
    #     save_labels(
    #         img_path2[b],
    #         labels2[b],
    #         force=force,
    #     )

    for b in range(bs):
        num_gts = len(masks1[b])
        assert num_gts > 0
        if use_gt:
            if not cache_data1[b]:
                max_ious = compute_iou_matrix(
                    masks1[b],
                    all_masks1[b][:-num_gts],
                    device)
                # assert labels1[b].shape[0] == all_masks1[b].shape[0]
                max_indices = np.argmax(max_ious, axis=1)
                all_text_embeds1[b] = torch.cat([
                    all_text_embeds1[b],
                    all_text_embeds1[b][max_indices]
                ], dim=0)
                # ious_sum1 += np.max(max_ious, axis=1).sum()

            if not cache_data2[b]:
                max_ious = compute_iou_matrix(
                    masks2[b],
                    all_masks2[b][:-num_gts],
                    device)
                max_indices = np.argmax(max_ious, axis=1)
                all_text_embeds2[b] = torch.cat([
                    all_text_embeds2[b],
                    all_text_embeds2[b][max_indices]
                ], dim=0)
                # ious_sum2 += np.max(max_ious, axis=1).sum()

    # # timer.tick('get_embeddings: save data')
    # cal_iou = True
    # ious_sum1, ious_sum2, sgt = 0, 0, 0

    # for b in range(bs):
    #     num_gts = len(masks1[b])
    #     if use_gt or cal_iou:
    #         max_ious = compute_iou_matrix(
    #             masks1[b],
    #             all_masks1[b][:-num_gts],
    #             device)
    #         assert labels1[b].shape[0] == all_masks1[b].shape[0]
    #         max_indices = np.argmax(max_ious, axis=1)
    #         # all_text_embeds1[b] = torch.cat([
    #         #     all_text_embeds1[b],
    #         #     all_text_embeds1[b][max_indices]
    #         # ], dim=0)
    #         ious_sum1 += np.max(max_ious, axis=1).sum()

    #         max_ious = compute_iou_matrix(
    #             masks2[b],
    #             all_masks2[b][:-num_gts],
    #             device)
    #         max_indices = np.argmax(max_ious, axis=1)
    #         # all_text_embeds2[b] = torch.cat([
    #         #     all_text_embeds2[b],
    #         #     all_text_embeds2[b][max_indices]
    #         # ], dim=0)
    #         ious_sum2 += np.max(max_ious, axis=1).sum()

    #         sgt += num_gts

    # # timer.tick('get_embeddings: post process gt')

    # if int(os.environ["LOCAL_RANK"]) == 0:
    #     print('get masks', time.time() - timer)
    # timer = time.time()

    # for b in range(bs):
    #     utils.save_cache_data(
    #         img_path1[b],
    #         bboxes1[b],
    #         all_masks1[b],
    #         all_embeds1[b],
    #         labels1[b],
    #         force=force)
    #     utils.save_cache_data(
    #         img_path2[b],
    #         bboxes2[b],
    #         all_masks2[b],
    #         all_embeds2[b],
    #         labels2[b],
    #         force=force)

    # # timer.tick('get_embeddings: save_data 2')

    # get pe
    sparse_embeddings1, sparse_embeddings2 = [], []
    for b in range(bs):
        boxes = torch.as_tensor(bboxes1[b]).cuda()
        box_coords = boxes.reshape(-1, 2, 2)
        box_labels = torch.tensor(
            [[2, 3]], dtype=torch.int, device=boxes.device)
        box_labels = box_labels.repeat(boxes.size(0), 1)
        concat_points = (box_coords, box_labels)

        sparse_embeddings, dense_embeddings = sam_predictor.model.sam_prompt_encoder(
            points=concat_points,
            boxes=None,
            masks=None,
        )
        sparse_embeddings1.append(sparse_embeddings)

        boxes = torch.as_tensor(bboxes2[b]).cuda()
        box_coords = boxes.reshape(-1, 2, 2)
        box_labels = torch.tensor(
            [[2, 3]], dtype=torch.int, device=boxes.device)
        box_labels = box_labels.repeat(boxes.size(0), 1)
        concat_points = (box_coords, box_labels)

        sparse_embeddings, dense_embeddings = sam_predictor.model.sam_prompt_encoder(
            points=concat_points,
            boxes=None,
            masks=None,
        )
        sparse_embeddings2.append(sparse_embeddings)

    # save
    for b in range(bs):
        if use_gt:
            pass
    #         utils.save_cache_data(
    #             img_path1[b],
    #             bboxes1[b],
    #             all_masks1[b],
    #             labels1[b],
    #             intermediate_data_list1[b],
    #             val=True,
    #             val_prefix=f'{idx[b].detach().cpu().item()}_ego',
    #             force=(cache_data1[b] is None))
    #         utils.save_cache_data(
    #             img_path2[b],
    #             bboxes2[b],
    #             all_masks2[b],
    #             labels2[b],
    #             intermediate_data_list2[b],
    #             val=True,
    #             val_prefix=f'{idx[b].detach().cpu().item()}_exo',
    #             force=(cache_data2[b] is None))
        else:
            utils.save_cache_data(
                img_path1[b],
                bboxes1[b],
                all_masks1[b],
                labels1[b],
                intermediate_data_list1[b],
                val=False,
                force=(cache_data1[b] is None))
            utils.save_cache_data(
                img_path2[b],
                bboxes2[b],
                all_masks2[b],
                labels2[b],
                intermediate_data_list2[b],
                val=False,
                force=(cache_data2[b] is None))

    # get mask feat
    mask_feats1, mask_feats2 = [], []
    for b in range(bs):
        # mask_feat1 = get_mask_feature(
        #     mask=all_masks1[b], 
        #     high_res_features=intermediate_data_list1[b]['high_res_features']
        # )
        # mask_feat2 = get_mask_feature(
        #     mask=all_masks2[b], 
        #     high_res_features=intermediate_data_list2[b]['high_res_features']
        # )
        # mask_feats1.append(mask_feat1)
        # mask_feats2.append(mask_feat2)
        mask_feats1.append(None)
        mask_feats2.append(None)

    outputs = {
        'num_gts': num_gts_list,
        'pred_masks': (pred_masks1, pred_masks2),
        'pred_ious': (pred_ious1, pred_ious2),
        'embeds': (embeds1, embeds2),
        'max_indices': (max_indices1, max_indices2),
        'all_masks': (all_masks1, all_masks2),
        'all_embeds': (all_embeds1, all_embeds2),
        'all_ious': (all_ious1, all_ious2),
        'max_gt_ious': (max_gt_ious1, max_gt_ious2),
        'all_text_embeds': (all_text_embeds1, all_text_embeds2),
        'all_mask_embeds': (mask_feats1, mask_feats2),
        'intermediate_data': (intermediate_data_list1, intermediate_data_list2),
        # 'ious_sum': (ious_sum1, ious_sum2, sgt),
        'sparse_embeddings': (sparse_embeddings1, sparse_embeddings2)
    }

    return outputs

from utils import batch_postprocess

def train_epoch(model,
                loader,
                yolowd_predictor,
                sam_predictor,
                local_rank,
                optimizer,
                scheduler,
                epoch,
                max_norm,
                text_embeds,
                args):
    model.train()

    # tot_iter = 10000 // 16
    tot_iter = args.num_train // (args.batch_size *
                                  torch.distributed.get_world_size())

    train_iter = iter(loader)
    losses = []
    # ious_sum1 = []
    # ious_sum2 = []
    # sgt = []
    for batch_idx, batch in tqdm(enumerate(train_iter), total=tot_iter, position=0, disable=not utils.is_main_process()):
        with torch.cuda.amp.autocast(enabled=False):
            if batch_idx >= tot_iter:
                break

            # print(batch['img_path1'])

            # timer.tick()

            # batch = batch_postprocess(batch)

            with torch.no_grad():
                outputs = get_embeddings(batch,
                                         text_embeds,
                                         yolowd_predictor,
                                         sam_predictor,
                                         device=model.device)

            # ious_sum1.append(outputs['ious_sum'][0])
            # ious_sum2.append(outputs['ious_sum'][1])
            # sgt.append(outputs['ious_sum'][2])
            # print(outputs['ious_sum'][0], outputs['ious_sum'][1])

            # embeds1, embeds2 = outputs['embeds']
            # bs * (num_objs, dim)
            embeds1, embeds2 = outputs['all_embeds']
            # bs = len(embeds1)
            # if args.use_text:
            #     text_embeds1, text_embeds2 = outputs['all_text_embeds']
            #     for b in range(bs):
            #         embeds1[b] = torch.concat([
            #             embeds1[b],
            #             text_embeds1[b]
            #         ], dim=-1)
            #         embeds2[b] = torch.concat([
            #             embeds2[b],
            #             text_embeds2[b]
            #         ], dim=-1)

            # embeds1 = embeds1
            # embeds2 = embeds2

            # 前向传播
            # bs * (len, dim)

            # # # timer.tick('get embedding')
            # embeds = model(embeds1, embeds2,
            #                return_intermediate=args.use_intermediate)

            text_embeds1, text_embeds2 = outputs['all_text_embeds']
            # mask_embeds1, mask_embeds2 = outputs['all_mask_embeds']
            embeds = model(
                embeds1, embeds2,
                text_embeds1, text_embeds2,
                None, None,
                # mask_embeds1, mask_embeds2,
                outputs['sparse_embeddings'][0], outputs['sparse_embeddings'][1],
                intermediate_data=outputs['intermediate_data'],
                sam_predictor=sam_predictor,
                return_intermediate=args.use_intermediate
            )

            # timer.tick('forward')

            if args.use_intermediate:
                loss = 0
                for layer_id, (embeds1, embeds2) in enumerate(embeds):
                    # bs = len(embeds1)
                    loss_layer = model.module.contrastive_loss(
                        embeds1, embeds2,
                        indices=outputs['max_indices'],
                        cls_weights=outputs['max_gt_ious'],
                        layer_id=layer_id
                    )
                    loss += loss_layer
            else:
                embeds1, embeds2 = embeds
                loss = model.module.contrastive_loss(
                    embeds1, embeds2,
                    indices=outputs['max_indices'],
                    cls_weights=outputs['max_gt_ious']
                )

            # timer.tick('contrastive loss')

            # if local_rank == 0:
            #     print('get loss', time.time() - timer)
            # timer = time.time()

            # 同步各GPU的loss
            torch.distributed.all_reduce(
                loss, op=torch.distributed.ReduceOp.SUM)
            loss = loss / torch.distributed.get_world_size()
            losses.append(loss)

            # timer.tick('sync')

            # 反向传播
            optimizer.zero_grad()
            loss.backward()

            # timer.tick('backward')

            if max_norm > 0:
                grad_total_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm
                )
            else:
                grad_total_norm = utils.get_total_grad_norm(
                    model.parameters())

            # timer.tick('clip grad')
            optimizer.step()

            # timer.tick('optimizer')

            if (batch_idx + 1) % 10 == 0 and local_rank == 0:
                print(
                    f"Epoch [{epoch+1}/{args.epochs}], Batch {batch_idx}/{len(train_iter)}, Loss: {torch.Tensor(losses).detach().mean().cpu().item():.4f}, LR: {optimizer.param_groups[0]['lr']}, grad norm: {grad_total_norm}", flush=True)
                losses = []

            # if (batch_idx + 1) % 500 == 0 and local_rank == 0:
            #     save_path = os.path.join(
            #         args.work_dir, f'checkpoints/{epoch}-{batch_idx}.pth')
            #     print(f"Save model to: {save_path}")
            #     torch.save(model.module.state_dict(), save_path)

                # save_path = f''
                # utils.save_on_master(
                #         {
                #             "model": model_without_ddp.state_dict(),
                #             "optimizer": optimizer.state_dict(),
                #             "lr_scheduler": lr_scheduler.state_dict(),
                #             "epoch": epoch,
                #             "args": args,
                #         },
                #         checkpoint_path,
                #     )

            # # # timer.tick('print')

    # ious_sum1 = torch.Tensor(ious_sum1).to(local_rank).sum()
    # ious_sum2 = torch.Tensor(ious_sum2).to(local_rank).sum()
    # sgt = torch.Tensor(sgt).to(local_rank).sum()
    # torch.distributed.all_reduce(
    #         ious_sum1, op=torch.distributed.ReduceOp.SUM)
    # torch.distributed.all_reduce(
    #         ious_sum2, op=torch.distributed.ReduceOp.SUM)
    # torch.distributed.all_reduce(
    #         sgt, op=torch.distributed.ReduceOp.SUM)

    scheduler.step()

    if local_rank == 0:
        # print(
        #     f"sum1 {ious_sum1 / sgt} " +
        #     f"sum2 {ious_sum2 / sgt}",
        #     flush=True)

        print(
            f"Epoch [{epoch+1}/{args.epochs}], " +
            f"Batch {batch_idx}/{len(train_iter)}, " +
            f"Loss: {torch.Tensor(losses).detach().mean().cpu().item():.4f}",
            flush=True)

    save_path = os.path.join(
        args.work_dir, f'checkpoints/{epoch}-last.pth')
    print(f"Save model to: {save_path}")

    utils.save_on_master({
        "model": model.module.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch
    }, save_path)

def eval_epoch(model,
               loader,
               yolowd_predictor,
               sam_predictor,
               local_rank,
               optimizer,
               epoch,
               text_embeds,
               args):
    model.eval()

    eval_iter = iter(loader)
    prev_ious1, prev_ious2 = [], []
    num_pos1, num_pos2, num_total = 0, 0, 0
    for batch_idx, batch in tqdm(enumerate(eval_iter), total=len(eval_iter), position=0, disable=not utils.is_main_process()):
        # 前向传播
        with torch.no_grad() and torch.cuda.amp.autocast(enabled=False):
            # # # timer.tick('before get embedding')

            # batch = batch_postprocess(batch)

            # from thop import profile
            # input_params = (
            #     batch,
            #     text_embeds,
            #     yolowd_predictor,
            #     sam_predictor,
            #     True,
            #     model.device
            # )
            # flops, params = profile(model, input_params)

            # st = time.time()

            outputs = get_embeddings(batch,
                                     text_embeds,
                                     yolowd_predictor,
                                     sam_predictor,
                                     use_gt=True,
                                     device=model.device)

            # ed = time.time()
            # print('get emb: ', ed - st)

            # # # timer.tick('get embedding')

            embeds1, embeds2 = outputs['all_embeds']
            debug1, debug2 = embeds1, embeds2
            text_embeds1, text_embeds2 = outputs['all_text_embeds']
            # mask_embeds1, mask_embeds2 = outputs['all_mask_embeds']

            # bs = len(embeds1)
            # if args.use_text:
            #     text_embeds1, text_embeds2 = outputs['all_text_embeds']
            #     for b in range(bs):
            #         embeds1[b] = torch.concat([
            #             embeds1[b],
            #             text_embeds1[b]
            #         ], dim=-1)
            #         embeds2[b] = torch.concat([
            #             embeds2[b],
            #             text_embeds2[b]
            #         ], dim=-1)

            # embeds1, embeds2 = model(embeds1, embeds2)

            # text_embeds1, text_embeds2 = outputs['all_text_embeds']

            # print('debug:', embeds1[0].shape, text_embeds1[0].shape)

            bs = len(embeds1)

            def remove_gt(embeds):
                embeds_wo_gt = []
                for b in range(bs):
                    num_gts = outputs['num_gts'][b]
                    embeds_wo_gt.append(embeds[b][:-num_gts])
                return embeds_wo_gt

            # from thop import profile
            # input_params = (
            #     embeds1,
            #     remove_gt(embeds2),
            #     text_embeds1,
            #     remove_gt(text_embeds2),
            #     None,
            #     None,
            #     # mask_embeds1, 
            #     # remove_gt(mask_embeds2),
            #     outputs['sparse_embeddings'][0],
            #     remove_gt(outputs['sparse_embeddings'][1]),
            #     outputs['intermediate_data'],
            #     sam_predictor,
            # )
            # flops, params = profile(model, input_params)

            # print('flops', flops)
            # print('params', params)

            embeds1_ego, embeds2_ego = model(
                embeds1,
                remove_gt(embeds2),
                text_embeds1,
                remove_gt(text_embeds2),
                None,
                None,
                # mask_embeds1, 
                # remove_gt(mask_embeds2),
                outputs['sparse_embeddings'][0],
                remove_gt(outputs['sparse_embeddings'][1]),
                intermediate_data=outputs['intermediate_data'],
                sam_predictor=sam_predictor,
            )

            # ed = time.time()
            # print('tot: ', ed - st)

            embeds1_exo, embeds2_exo = model(
                remove_gt(embeds1),
                embeds2,
                remove_gt(text_embeds1),
                text_embeds2,
                None,
                None,
                # remove_gt(mask_embeds1), 
                # mask_embeds2,
                remove_gt(outputs['sparse_embeddings'][0]),
                outputs['sparse_embeddings'][1],
                intermediate_data=outputs['intermediate_data'],
                sam_predictor=sam_predictor
            )

            # # # timer.tick('forward')

            for b in range(bs):
                sim_matrix_ego = model.module.get_sim_matrix(
                    embeds1_ego[b],
                    embeds2_ego[b],
                )
                sim_matrix_exo = model.module.get_sim_matrix(
                    embeds1_exo[b],
                    embeds2_exo[b],
                )
                if args.use_mlp_sim:
                    sim_matrix_ego = sim_matrix_ego.sigmoid()
                    sim_matrix_exo = sim_matrix_exo.sigmoid()
                sim_matrix_ego = sim_matrix_ego.softmax(dim=0) * sim_matrix_ego.softmax(dim=1)
                sim_matrix_exo = sim_matrix_exo.softmax(dim=0) * sim_matrix_exo.softmax(dim=1)

                num_gts = outputs['num_gts'][b]
                num_objs1 = outputs['all_embeds'][0][b].shape[0]
                num_objs2 = outputs['all_embeds'][1][b].shape[0]

                # calculate iou1
                max_sim_indices1 = torch.argmax(
                    sim_matrix_ego[
                        num_objs1 - num_gts: num_objs1,
                        :
                    ], dim=1).cpu()
                target_masks1 = torch.Tensor(outputs['all_masks'][1][b]).bool()[
                    max_sim_indices1]
                ious1 = torch.Tensor(compute_iou_matrix(
                    target_masks1.cpu(),
                    torch.Tensor(batch['masks2'][b]).bool(),
                    device=model.device
                )).to(model.device).diagonal()

                # calculate ious2
                max_sim_indices2 = torch.argmax(
                    sim_matrix_exo[
                        :,
                        num_objs2 - num_gts: num_objs2
                    ], dim=0).cpu()
                target_masks2 = torch.Tensor(outputs['all_masks'][0][b]).bool()[
                    max_sim_indices2]
                ious2 = torch.Tensor(compute_iou_matrix(
                    target_masks2.cpu(),
                    torch.Tensor(batch['masks1'][b]).bool(),
                    device=model.device
                )).to(model.device).diagonal()

                ious1_gather = ious1.sum()
                torch.distributed.all_reduce(
                    ious1_gather, op=torch.distributed.ReduceOp.SUM)

                ious2_gather = ious2.sum()
                torch.distributed.all_reduce(
                    ious2_gather, op=torch.distributed.ReduceOp.SUM)

                # ious1_gather = ious1_gather / torch.distributed.get_world_size()

                # if local_rank == 0:
                #     print('ious: ', ious1, flush=True)
                #     print('matched ious: ', outputs['all_ious'][1][b][np.arange(num_gts), outputs['max_indices'][1][b]], flush=True)

                # print(max_sim_indices1)
                # print(outputs['max_indices'][1][b])

                # if (max_sim_indices1.numpy().shape[0] == 2 and outputs['max_indices'][1][b].shape[0] == 3):
                #     print(batch['img_path1'][b])
                #     print(debug1[b].shape, debug2[b].shape)
                #     print('sim', sim_matrix.shape)
                #     print(num_objs1 - num_gts, num_objs1,)

                #     print(max_sim_indices1.numpy().shape)
                #     print(outputs['max_indices'][1][b].shape)
                #     print(num_gts, num_objs1, num_objs2)

                #     print(text_embeds1[b].shape)
                #     print(text_embeds2[b].shape)
                #     print(embeds1[b].shape)
                #     print(embeds2[b].shape)

                # test match acc
                pos1 = (max_sim_indices1.numpy() ==
                        outputs['max_indices'][1][b]).sum()
                pos2 = (max_sim_indices2.numpy() ==
                        outputs['max_indices'][0][b]).sum()
                num_pos1 += pos1.item()
                num_pos2 += pos2.item()

                num_total += num_gts

                # print('match', pos1, pos2, num_gts)

                prev_ious1.append(ious1_gather)
                prev_ious2.append(ious2_gather)
                # print('ious', ious1_gather)
                # print('match total', num_pos, num_total)

                # print('pred idx', max_sim_indices)
                # print('real idx', outputs['max_indices'][1][b])
                # print(sim_matrix[
                #         num_objs1 - num_gts: num_objs1,
                #         :num_objs2])
                # print(outputs['all_ious'][1])

            # # # timer.tick('get loss')

    num_pos1 = torch.Tensor([num_pos1]).to(model.device)
    num_pos2 = torch.Tensor([num_pos2]).to(model.device)
    num_total = torch.Tensor([num_total]).to(model.device)
    torch.distributed.all_reduce(num_pos1, op=torch.distributed.ReduceOp.SUM)
    torch.distributed.all_reduce(num_pos2, op=torch.distributed.ReduceOp.SUM)
    torch.distributed.all_reduce(num_total, op=torch.distributed.ReduceOp.SUM)

    if local_rank == 0:
        miou1 = torch.Tensor(prev_ious1).sum() / num_total
        miou2 = torch.Tensor(prev_ious2).sum() / num_total
        print(
            f"Eval [{epoch+1}/{args.epochs}], " +
            f"Batch {batch_idx}/{len(eval_iter)}, " +
            f"ego->exo mIoU: {miou1.detach().cpu().item():.4f}, " +
            f"exo->ego mIoU: {miou2.detach().cpu().item():.4f}",
            flush=True)
        print(
            f"ego->exo match: {num_pos1.detach().cpu().item():.4f}", flush=True)
        print(
            f"exo->ego match: {num_pos2.detach().cpu().item():.4f}", flush=True)
        print(f"total: {num_total.detach().cpu().item():.4f}", flush=True)

def main():
    # 解析参数
    args = parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # 分布式训练设置
    args.local_rank = args.local_rank \
        if args.local_rank != -1 \
        else int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend="nccl")

    dist.barrier()
    utils.setup_for_distributed(args.local_rank == 0)

    args.work_dir = os.path.join(args.work_dir, args.exp_name)
    ckpt_dir = os.path.join(args.work_dir, 'checkpoints')
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    print('args: ', args)
    print('work_dir: ', args.work_dir)
    # print(args.use_intermediate)

    # 准备
    # DEBUG:
    yolowd_predictor, sam_predictor, trainloader, valloader, text_embeds, valloader_full = prepare(
        args)
    # yolowd_predictor, sam_predictor, train_iter, val_iter = prepare(args)

    # 初始化模型
    model = AttentionModel(
        dim_mask=args.dim_mask,
        dim_text=args.dim_text,
        dim_fuse=args.dim_fuse,
        dim_mask_feat=args.dim_mask_feat,
        use_text=args.use_text,
        use_mask_feat=args.use_mask_feat,
        n_heads=args.n_heads,
        num_layers=args.num_layers,
        use_mlp_sim=args.use_mlp_sim,
        use_bce_loss=args.use_bce_loss,
        not_use_sam_pe=args.not_use_sam_pe,
    ).to(args.local_rank)
    model = DDP(model, device_ids=[args.local_rank])

    if args.resume:
        model.module._load_ckpt(args.resume)

    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if len(args.lr_drops) == 0:
        # lr_scheduler = torch.optim.lr_scheduler.StepLR(
        #     optimizer, args.lr_drop, gamma=0.1)
        args.lr_drops = [args.lr_drop]
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=args.lr_drops, gamma=0.1)
    print(f'use MultiStepLR: {args.lr_drops}')

    # print('dom: ', sum(p.numel() for p in model.parameters()))
    # print('yolowd_predictor: ', sum(p.numel() for p in yolowd_predictor.parameters()))
    # print('sam_predictor: ', sum(p.numel() for p in sam_predictor.parameters()))

    if args.eval:
        eval_epoch(model=model,
                   loader=valloader_full,
                   yolowd_predictor=yolowd_predictor,
                   sam_predictor=sam_predictor,
                   local_rank=args.local_rank,
                   optimizer=optimizer,
                   epoch=0,
                   text_embeds=text_embeds,
                   args=args)
        return

    # 训练循环
    for epoch in range(args.epochs):
        trainloader.batch_sampler.sampler.set_epoch(epoch)
        train_epoch(model=model,
                    loader=trainloader,
                    yolowd_predictor=yolowd_predictor,
                    sam_predictor=sam_predictor,
                    local_rank=args.local_rank,
                    optimizer=optimizer,
                    scheduler=lr_scheduler,
                    epoch=epoch,
                    max_norm=args.clip_max_norm,
                    text_embeds=text_embeds,
                    args=args)

        eval_epoch(model=model,
                   loader=valloader,
                   yolowd_predictor=yolowd_predictor,
                   sam_predictor=sam_predictor,
                   local_rank=args.local_rank,
                   optimizer=optimizer,
                   epoch=epoch,
                   text_embeds=text_embeds,
                   args=args)

    eval_epoch(model=model,
               loader=valloader_full,
               yolowd_predictor=yolowd_predictor,
               sam_predictor=sam_predictor,
               local_rank=args.local_rank,
               optimizer=optimizer,
               epoch=0,
               text_embeds=text_embeds,
               args=args)

if __name__ == "__main__":
    main()
