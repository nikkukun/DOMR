# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import List, Optional, Tuple, Type

import torch
from torch import nn

from sam2.modeling.sam2_utils import LayerNorm2d, MLP
from collections import OrderedDict

class MaskPredictorEnhanced(nn.Module):
    def __init__(
        self,
        transformer_dim: int,
        transformer: nn.Module,
        num_multimask_outputs: int = 0,
        activation: Type[nn.Module] = nn.GELU,
        use_high_res_features: bool = False,
        topk: int = 1,
        use_both_images: bool = False,
        use_image_pe_from_saca: bool = False,
    ) -> None:
        """
        Predicts masks given an image and prompt embeddings, using a
        transformer architecture.

        Arguments:
          transformer_dim (int): the channel dimension of the transformer
          transformer (nn.Module): the transformer used to predict masks
          num_multimask_outputs (int): the number of masks to predict
            when disambiguating masks
          activation (nn.Module): the type of activation to use when
            upscaling masks
          iou_head_depth (int): the depth of the MLP used to predict
            mask quality
          iou_head_hidden_dim (int): the hidden dimension of the MLP
            used to predict mask quality
        """
        super().__init__()
        self.transformer_dim = transformer_dim
        self.transformer = transformer

        self.num_multimask_outputs = num_multimask_outputs

        self.num_mask_tokens = num_multimask_outputs + 1
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, transformer_dim)

        self.use_both_images = use_both_images
        self.ego_query_pe = nn.Embedding(1, transformer_dim)
        self.exo_query_pe = nn.Embedding(1, transformer_dim)

        self.use_image_pe_from_saca = use_image_pe_from_saca
        if not use_image_pe_from_saca:
            if use_both_images:
                self.ego_image_pe = nn.Embedding(1, transformer_dim)
            self.exo_image_pe = nn.Embedding(1, transformer_dim)

        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(
                transformer_dim, transformer_dim // 4, kernel_size=2, stride=2
            ),
            LayerNorm2d(transformer_dim // 4),
            activation(),
            nn.ConvTranspose2d(
                transformer_dim // 4, transformer_dim // 8, kernel_size=2, stride=2
            ),
            activation(),
        )
        self.use_high_res_features = use_high_res_features
        # if use_high_res_features:
        #     self.conv_s0 = nn.Conv2d(
        #         transformer_dim, transformer_dim // 8, kernel_size=1, stride=1
        #     )
        #     self.conv_s1 = nn.Conv2d(
        #         transformer_dim, transformer_dim // 4, kernel_size=1, stride=1
        #     )

        self.output_hypernetworks_mlps = nn.ModuleList(
            [
                MLP(transformer_dim, transformer_dim, transformer_dim // 8, 3)
                for i in range(self.num_mask_tokens)
            ]
        )

    def forward(
        self,
        ego_embeds, # 1, 1, dim
        exo_embeds,
        ego_image_embeddings, # 1, 256, 64, 64
        exo_image_embeddings,
        high_res_features, # 1, 32, 256, 256; 1, 64, 128, 128
        sam_predictor,
        exo_orig_hw, # (H, W)
        sparse_embeddings=None, # (batch, 1, N+1, dim)
        ego_image_pe=None,
        exo_image_pe=None,
        return_logits=True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        '''
        Args:
            - embeds: (batch, num_embeds, dim)
        '''
        if self.use_both_images:
            ego_image_embeddings = ego_image_embeddings.float().clone().cuda()
        exo_image_embeddings = exo_image_embeddings.float().clone().cuda()

        high_res_features = [
            feat_level[0].unsqueeze(0).float().clone().cuda()
            for feat_level in high_res_features
        ]

        # (batch, num_embeds, dim)
        fuse_embed = torch.concat([
            ego_embeds + self.ego_query_pe.weight.view(1, 1, -1),
            exo_embeds + self.exo_query_pe.weight.view(1, 1, -1),
        ], dim=1)

        if sparse_embeddings is not None:
            # (batch, 1, 3, dim) -> (batch, 2, dim)
            sparse_embeddings = sparse_embeddings[:, 0, :2, :]
            fuse_embed = torch.concat([
                fuse_embed,
                sparse_embeddings
            ], dim=1)

        # (batch, dim, num_embeds)
        # fuse_embed = fuse_embed.permute(0, 2, 1)
        
        # image_pe = sam_predictor.model.sam_prompt_encoder.pe_layer((h, w))
        # (1, dim=256, h=64, w=64)
        image_pe = sam_predictor.model.sam_prompt_encoder.get_dense_pe()
        exo_start_w = 0
        if self.use_both_images:
            # (1, dim=256, h=64, w=64) -> (1, dim, h, w + w)
            image_embeddings = torch.concat([
                ego_image_embeddings,
                exo_image_embeddings
            ], dim=-1)
            # (1, dim=256, h=64, w=64) -> (1, dim, h, w + w)

            if not self.use_image_pe_from_saca:
                ego_image_pe = self.ego_image_pe
                exo_image_pe = self.exo_image_pe
            image_pe = torch.concat([
                image_pe + ego_image_pe.weight.view(1, -1, 1, 1),
                image_pe + exo_image_pe.weight.view(1, -1, 1, 1),
            ], dim=-1)
            exo_start_w = ego_image_embeddings.shape[-1]
        else:
            if not self.use_image_pe_from_saca:
                exo_image_pe = self.exo_image_pe
            image_embeddings = exo_image_embeddings
            image_pe = image_pe + exo_image_pe.weight.view(1, -1, 1, 1)

        low_res_masks = self.predict_masks(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=fuse_embed,
            repeat_image=True,
            high_res_features=high_res_features,
            exo_start_w=exo_start_w,
        )

        # Upscale the masks to the original image resolution
        masks = sam_predictor._transforms.postprocess_masks(
            low_res_masks, exo_orig_hw
        )
        # low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
        if not return_logits:
            masks = masks > sam_predictor.mask_threshold

        # (b, c=1, h, w) -> (b, h, w)
        masks = masks.squeeze(1)

        return masks

    def _load_ckpt(self, ckpt_path):
        """
        加载预训练权重。
        Args:
            ckpt_path (str): 权重文件路径。
        """
        print(f'LOADING mask decoder: {ckpt_path}')
        ckpt = torch.load(ckpt_path, map_location='cpu')  # 加载到 CPU
        state_dict = ckpt['model']

        # 如果模型是 DDP 包装的，去掉 state_dict 中的 'module.' 前缀
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if k.startswith('sam_mask_decoder.'):
                k = k[len('sam_mask_decoder.'):]
                if k not in self.state_dict():
                    continue
                print(f'load parameter in MaskPredictor: {k}')
                if k == 'mask_tokens.weight':
                    v = v[0:1]
                new_state_dict[k] = v
        state_dict = new_state_dict

        self.load_state_dict(state_dict, strict=False)
        print(f"Successfully loaded checkpoint from {ckpt_path}")

    def predict_masks(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        repeat_image: bool,
        high_res_features: Optional[List[torch.Tensor]] = None,
        exo_start_w: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predicts masks. See 'forward' for more details."""
        # Concatenate output tokens
        output_tokens = self.mask_tokens.weight
        output_tokens = output_tokens.unsqueeze(0).expand(
            sparse_prompt_embeddings.size(0), -1, -1
        )
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

        # Expand per-image data in batch direction to be per-mask
        if repeat_image:
            src = torch.repeat_interleave(
                image_embeddings, tokens.shape[0], dim=0)
        else:
            assert image_embeddings.shape[0] == tokens.shape[0]
            src = image_embeddings
        assert (
            image_pe.size(0) == 1
        ), "image_pe should have size 1 in batch dim (from `get_dense_pe()`)"
        pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
        b, c, h, w = src.shape

        # Run the transformer
        hs, src = self.transformer(src, pos_src, tokens)
        mask_tokens_out = hs[:, 0: self.num_mask_tokens, :]

        # Upscale mask embeddings and predict masks using the mask tokens
        src = src.transpose(1, 2).view(b, c, h, w)

        # split exo image only
        src = src[:, :, :, exo_start_w:]
        b, c, h, w = src.shape

        if not self.use_high_res_features:
            upscaled_embedding = self.output_upscaling(src)
        else:
            dc1, ln1, act1, dc2, act2 = self.output_upscaling
            feat_s0, feat_s1 = high_res_features
            upscaled_embedding = act1(ln1(dc1(src) + feat_s1))
            upscaled_embedding = act2(dc2(upscaled_embedding) + feat_s0)

        hyper_in_list: List[torch.Tensor] = []
        for i in range(self.num_mask_tokens):
            hyper_in_list.append(
                self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
            )
        hyper_in = torch.stack(hyper_in_list, dim=1)
        b, c, h, w = upscaled_embedding.shape
        masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)
                 ).view(b, -1, h, w)

        return masks
