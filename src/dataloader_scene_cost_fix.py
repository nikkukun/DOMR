import samplers
from torch.utils.data.distributed import DistributedSampler
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import torchvision
import cv2
import PIL.Image as Image
import os
import random
import numpy as np
import torch.nn.functional as F
import json

from pycocotools import mask as mask_utils

import warnings
warnings.filterwarnings("ignore")


def LoadImg(path):
    return Image.open(path).convert('RGB')


def reshape_img_war(img, size=(480, 480), resize=False):
    if resize:
        C = 1
        if len(img.shape) == 2:
            H, W = img.shape
            img = img[..., None]
        else:
            H, W, C = img.shape

        temp = np.zeros((max(H, W), max(H, W), C), dtype=np.uint8)

        if H > W:
            L = (H - W) // 2
            temp[:, L:-L] = img
        elif W > H:
            L = (W - H) // 2
            temp[L:-L] = img
        else:
            temp = img

        temp = cv2.resize(temp, size, interpolation=cv2.INTER_NEAREST)

        return temp
    else:
        C = 1
        if len(img.shape) == 2:
            H, W = img.shape
            img = img[..., None]
        else:
            H, W, C = img.shape

        # size = (704, 704)
        # if H != W:
        #     size = (960, 540)

        temp = cv2.resize(img, size, interpolation=cv2.INTER_NEAREST)

        return temp


def scale_mask(mask, resolution, stride_net=16):
    width, height = resolution
    width = int(width / stride_net)
    height = int(height / stride_net)
    scaled_mask = cv2.resize(mask, (width, height),
                             interpolation=cv2.INTER_NEAREST)

    return scaled_mask


class ImageFolderTrain(Dataset):

    def __init__(self, data_dir, transform, prob_style, prob_dir, tps_grid, img_size=(480, 480),
                 reverse=False, num_pairs=-1, train=True, mini=False, num_proposals=160):
        # each image directory should contain the same number of pairs

        self.data_dir = data_dir
        self.train = train
        self.reverse = reverse

        self.max_padding = 16
        self.num_proposals = num_proposals

        self.scenes = self._load_all_scenes(
            data_dir, num_pairs=num_pairs, mini=mini)
        self.mask_annotations = self._load_mask_annotations(data_dir)

        self.nb_scene = len(self.scenes)
        self.transform = transform
        self.prob_style = prob_style
        self.prob_dir = prob_dir

        self.stride_net = 16
        self.nb_feat_w = img_size[0] // self.stride_net
        self.nb_feat_h = img_size[1] // self.stride_net

    def _load_all_scenes(self, data_dir, num_pairs, mini):

        if self.train:
            scenes_json = 'train_egoexo_scenes.json'
        else:
            scenes_json = 'val_egoexo_scenes.json'

        if mini:
            scenes_json = scenes_json.replace('.json', '_mini.json')

        print('LOADING: ', scenes_json)

        scenes = []
        for d in data_dir:
            with open(os.path.join(d, scenes_json), 'r') as fp:
                scenes.extend(json.load(fp))

        print(f'load {len(scenes)} scenes from {scenes_json}')

        if num_pairs > 0:
            scenes = scenes[:num_pairs]

        return scenes

    def _load_mask_annotations(self, data_dir):

        d = data_dir[0]
        with open(f'{d}/split.json', 'r') as fp:
            splits = json.load(fp)
        valid_takes = splits['train'] + splits['val']

        annotations = {}
        for take in valid_takes:
            # DEBUG:
            if os.path.exists(f'{d}/{take}/annotation.json'):
                with open(f'{d}/{take}/annotation.json', 'r') as fp:
                    annotations[take] = json.load(fp)

        return annotations

    def _split_img_path(self, img_p):
        root, take_id, cam, obj, _type, idx = img_p.split('//')
        take_id = take_id.strip('//')
        return root, take_id, cam, obj, idx

    def _get_mask(self, rle_obj):
        return mask_utils.decode(rle_obj)

    def load_scene(self, idx):
        root_dir = self.data_dir[0]
        scene = self.scenes[idx]

        img1, img2 = None, None
        masks1, masks2 = [], []

        for pair in scene:
            if self.reverse:
                img_pth2, mask_pth2 = pair[0][0], pair[0][1]
                img_pth1, mask_pth1 = pair[1][0], pair[1][1]
            else:
                img_pth1, mask_pth1 = pair[0][0], pair[0][1]
                img_pth2, mask_pth2 = pair[1][0], pair[1][1]

            root, take_id, cam, obj, idx = self._split_img_path(img_pth1)
            root2, take_id2, cam2, obj2, idx2 = self._split_img_path(img_pth2)
            vid_idx = int(idx)
            vid_idx2 = int(idx2)

            if img1 is None:
                img1 = cv2.imread(
                    f"{root_dir}/{take_id}/{cam}/{vid_idx}.jpg")[..., ::-1]
                # img1 = Image.fromarray(reshape_img_war(img1))
                img1 = Image.fromarray(img1)
                img1_shape = img1.size

            if img2 is None:
                img2 = cv2.imread(
                    f"{root_dir}/{take_id2}/{cam2}/{vid_idx2}.jpg")[..., ::-1]
                # img2 = Image.fromarray(reshape_img_war(img2))
                img2 = Image.fromarray(img2)
                img2_shape = img2.size

            mask_annotation1 = self.mask_annotations[take_id]
            mask_annotation2 = self.mask_annotations[take_id2]

            img_pth1 = f"{root_dir}/{take_id}/{cam}/{vid_idx}.jpg"
            img_pth2 = f"{root_dir}/{take_id2}/{cam2}/{vid_idx2}.jpg"

            mask1 = self._get_mask(mask_annotation1['masks'][obj][cam][idx])
            mask1 = reshape_img_war(mask1, size=img1_shape)
            
            mask2 = self._get_mask(mask_annotation2['masks'][obj2][cam2][idx])
            mask2 = reshape_img_war(mask2, size=img2_shape)

            masks1.append(mask1)
            masks2.append(mask2)
            


        # num_masks1 = len(masks1)
        # num_masks2 = len(masks2)
        # assert num_masks1 <= self.max_padding
        # assert num_masks2 <= self.max_padding

        # def pad_mask(masks, num_masks):
        #     pad_size = self.max_padding - num_masks
        #     masks = np.concatenate(masks1, axis=0)
        #     pad = np.zeros((pad_size, masks.shape[1], masks.shape[2]), dtype=masks.dtype)
        #     masks = np.concatenate([masks, pad], axis=0)
        #     return masks

        # masks1 = pad_mask(masks1)
        # masks2 = pad_mask(masks2)

        masks1 = np.stack(masks1, axis=0)
        masks2 = np.stack(masks2, axis=0)

        return img1, masks1, img2, masks2, img_pth1, img_pth2

    def __getitem__(self, idx):
        # load image
        img1, masks1, img2, masks2, img_pth1, img_pth2 = self.load_scene(idx)

        # masks1 = torch.Tensor(masks1)
        # masks2 = torch.Tensor(masks2)

        # Scale masks
        # scaled_masks1 = [scale_mask(mask, mask.shape[:2]) for mask in masks1]
        # scaled_masks2 = [scale_mask(mask, mask.shape[:2]) for mask in masks2]

        # Convert to tensors
        img1 = np.array(img1)
        img2 = np.array(img2)

        num_gts = masks1.shape[0]

        # img1 = self.transform(img1)
        # img2 = self.transform(img2)

        # scaled_masks1 = [torch.from_numpy(mask).unsqueeze(
        #     0).type(torch.BoolTensor) for mask in scaled_masks1]
        # scaled_masks2 = [torch.from_numpy(mask).unsqueeze(
        #     0).type(torch.BoolTensor) for mask in scaled_masks2]

        # target1 = [torch.from_numpy(mask).unsqueeze(0).type(torch.FloatTensor) for mask in ego_masks]
        # target2 = [torch.from_numpy(mask).unsqueeze(0).type(torch.FloatTensor) for mask in exo_masks]

        # mask_indices1 = np.zeros((self.max_padding, )).bool()
        # mask_indices2 = np.zeros((self.max_padding, )).bool()
        # mask_indices1[:num_masks1] = True
        # mask_indices2[:num_masks2] = True

        def load_cache_data(path):
            path = path.replace('/', '=')
            
            path = './data/extracted_data_80/' + path  # please update to your local extracted data path
            path = path[:-4] + '.pt'
            from utils import timer
            # timer.tick()
            cache_data = None
            try:
                # print('load path:', path)
                if os.path.exists(path):
                    cache_data = torch.load(path, map_location='cpu')
                    # timer.tick('read')
                    cache_data['masks'] = mask_utils.decode(cache_data['masks'])
                    if type(cache_data['bboxes']) is list:
                        # print('unpack')
                        cache_data['bboxes'] = cache_data['bboxes'][0]
                    # cache_data_label = torch.load(label_path, map_location='cpu')

                    # timer.tick('unpack')
                    # np
                    cache_data['labels'] = cache_data['labels'][:self.num_proposals]
                    # np
                    cache_data['bboxes'] = cache_data['bboxes'][:self.num_proposals]
                    # np
                    cache_data['masks'] = cache_data['masks'][:self.num_proposals]
                    cache_data['masks'] = np.ascontiguousarray(cache_data['masks'])
                    # torch
                    cache_data['intermediate_data']['mask_tokens_out'] = cache_data['intermediate_data']['mask_tokens_out'][:self.num_proposals]

            except Exception as e:
                print(f'load error: path = {path}, error: {e}')
                cache_data = None

            # if cache_data is None:
            #     print('cache is none!', force=True)
            
            # timer.tick('get data')
            
            return cache_data

        def load_cache_data_val(path, idx, cam_type):
            path = './data/extracted_data_val_80/' + f'{idx}_{cam_type}.pt'  # please update to your local extracted data path

            cache_data = None
            try:
                # print('load path:', path)
                if os.path.exists(path):
                    cache_data = torch.load(path, map_location='cpu')
                    from utils import timer
                    # timer.tick()
                    cache_data['masks'] = mask_utils.decode(cache_data['masks'])
                    # # timer.tick('decode finish')
                    if type(cache_data['bboxes']) is list:
                        # print('unpack')
                        cache_data['bboxes'] = cache_data['bboxes'][0]
                    # cache_data_label = torch.load(label_path, map_location='cpu')

                    # np
                    cache_data['labels'] = np.concatenate([
                        cache_data['labels'][:-num_gts][:self.num_proposals],
                        cache_data['labels'][-num_gts:],
                    ], axis=0)
                    # np
                    cache_data['bboxes'] = np.concatenate([
                        cache_data['bboxes'][:-num_gts][:self.num_proposals],
                        cache_data['bboxes'][-num_gts:],
                    ], axis=0)
                    # np
                    cache_data['masks'] = np.concatenate([
                        cache_data['masks'][:-num_gts][:self.num_proposals],
                        cache_data['masks'][-num_gts:],
                    ], axis=0)
                    cache_data['masks'] = np.ascontiguousarray(cache_data['masks'])

                    # torch
                    cache_data['intermediate_data']['mask_tokens_out'] = torch.concat([
                        cache_data['intermediate_data']['mask_tokens_out'][:-num_gts][:self.num_proposals],
                        cache_data['intermediate_data']['mask_tokens_out'][-num_gts:]
                    ], dim=0)

                    # timer.tick('finish load')

            except Exception as e:
                print(f'load error: path = {path}, error: {e}')
                cache_data = None
            
            # if cache_data is None:
            #     print('cache is none!', force=True)
            
            return cache_data

        # cache_data1 = load_cache_data(img_pth1)
        # cache_data2 = load_cache_data(img_pth2)
        # cache_data1 = None
        # cache_data2 = None

        if self.train:
            cache_data1 = load_cache_data(img_pth1)
            cache_data2 = load_cache_data(img_pth2)
        else:
            cache_data1 = load_cache_data_val(img_pth1, idx, 'ego')
            cache_data2 = load_cache_data_val(img_pth2, idx, 'exo')

        return {
            'img1': img1,
            'img2': img2,
            'masks1': masks1,
            'masks2': masks2,
            'img_path1': img_pth1,
            'img_path2': img_pth2,
            'cache_data1': cache_data1,
            'cache_data2': cache_data2,
            # 'mask_indices1': mask_indices1,
            # 'mask_indices2': mask_indices2,
            'idx': idx,
        }

    def __len__(self):
        return self.nb_scene

from typing import List

def custom_collate_fn(batch):
    # process cache data
    # def flatten_numpy(data_list: List[np.ndarray]):
    #     flatten_data = []
    #     for data in data_list:
    #         flatten_data.append(data.flatten())
    #     flatten_data = np.concatenate(flatten_data)
    #     return flatten_data

    # def flatten_masks(cache_datas):
    #     masks = []
    #     shapes = []
    #     for cache_data in cache_datas:
    #         if cache_data is not None:
    #             masks.append(cache_data['masks'])
    #             shapes.append(cache_data['masks'].shape)
    #         else:
    #             shapes.append(None)
    #     masks = flatten_numpy(masks)
    #     masks = torch.from_numpy(masks)
    #     return masks, shapes

    def flatten_masks(cache_datas):
        masks = []
        shapes = []
        for cache_data in cache_datas:
            if cache_data is not None:
                mask = torch.from_numpy(cache_data['masks'])
                masks.append(mask.contiguous().view(-1))
                shapes.append(mask.shape)
            else:
                shapes.append(None)
        return torch.cat(masks) if masks else torch.empty(0), shapes

    masks1 = [item['masks1'] for item in batch]
    masks2 = [item['masks2'] for item in batch]

    # item['cache_data1']['masks'] = flatten_numpy(item['cache_data1']['masks'])
    # item['cache_data2']['masks'] = flatten_numpy(item['cache_data2']['masks'])

    cache_data1 = [item['cache_data1'] for item in batch]
    cache_data2 = [item['cache_data2'] for item in batch]

    # from utils import timer
    # timer.tick('before flatten')

    cache_masks1, cache_shapes1 = flatten_masks(cache_data1)
    cache_masks2, cache_shapes2 = flatten_masks(cache_data2)

    # timer.tick('after flatten')

    # 自定义 collate_fn，处理不定长的 masks
    collated_batch = {
        'img1': [torch.from_numpy(item['img1']) for item in batch],
        'img2': [torch.from_numpy(item['img2']) for item in batch],
        'masks1': masks1,  # 保持 masks1 为列表
        'masks2': masks2,  # 保持 masks2 为列表
        'img_path1': [item['img_path1'] for item in batch],
        'img_path2': [item['img_path2'] for item in batch],
        'cache_data1': cache_data1,
        'cache_data2': cache_data2,
        'cache_masks1': cache_masks1,
        'cache_masks2': cache_masks2,
        'cache_shapes1': cache_shapes1,
        'cache_shapes2': cache_shapes2,
        'idx': torch.tensor([item['idx'] for item in batch]),
    }
    return collated_batch


# Train Data loader


def TrainDataLoader(img_dir_list, transform, batch_size, prob_style, prob_dir, tps_grid,  img_size=(480, 480), reverse=False, num_pairs=-1, mini=False, sampler=None,
    num_proposals=160):

    trainSet = ImageFolderTrain(img_dir_list, transform, prob_style,
                                prob_dir, tps_grid, img_size, reverse=reverse, train=True,
                                num_pairs=num_pairs,
                                mini=mini,
                                num_proposals=num_proposals)
    sampler_train = samplers.DistributedSampler(trainSet)
    batch_sampler_train = torch.utils.data.BatchSampler(
        sampler_train,
        batch_size,
        drop_last=True
    )
    trainLoader = DataLoader(
        trainSet,
        batch_sampler=batch_sampler_train,
        collate_fn=custom_collate_fn,
        num_workers=8,
        prefetch_factor=2,
        # persistent_workers=True,
        pin_memory=True,
    )

    return trainLoader


def ValDataLoader(img_dir_list, transform, batch_size, prob_style, prob_dir, tps_grid,  img_size=(480, 480), reverse=False, num_pairs=-1, mini=False, sampler=None,
    num_proposals=160):

    valSet = ImageFolderTrain(img_dir_list, transform, prob_style,
                              prob_dir, tps_grid, img_size, reverse=reverse, train=False,
                              num_pairs=num_pairs,
                              mini=mini,
                              num_proposals=num_proposals)
    sampler_val = samplers.DistributedSampler(valSet, shuffle=False)
    valLoader = DataLoader(
        valSet,
        batch_size,
        sampler=sampler_val,
        drop_last=False,
        collate_fn=custom_collate_fn,
        num_workers=8,
        prefetch_factor=2,
        # persistent_workers=True,
        pin_memory=True,
    )

    return valLoader


def getDataloader(train_dir_list, batch_size, prob_style=None, prob_dir=None, tps_grid=None,
                  img_size=(480, 480), reverse=False, mini=False,
                  local_rank=-1,
                  num_val=-1, return_valloader_full=False,
                  num_proposals=160,
                  ):
    print(f'use num_proposal = {num_proposals}')
    norm_mean, norm_std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    transformINet = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)])

    trainLoader = None
    # trainLoader = ValDataLoader(train_dir_list, transformINet, batch_size, prob_style,
    # prob_dir, tps_grid, img_size, reverse=reverse, num_pairs=10)
    trainLoader = TrainDataLoader(train_dir_list, transformINet, batch_size,
                                  prob_style, prob_dir, tps_grid, img_size, reverse=reverse,
                                  num_pairs=-1, mini=mini,
                                  num_proposals=num_proposals)

    valLoader = None
    valLoader = ValDataLoader(train_dir_list, transformINet, 1,
                              prob_style, prob_dir, tps_grid, img_size, reverse=reverse,
                              num_pairs=num_val, mini=mini,
                              num_proposals=num_proposals)
    # valLoader = TrainDataLoader(train_dir_list, transformINet, batch_size,
    #                         prob_style, prob_dir, tps_grid, img_size, reverse=reverse,
    #                         num_pairs=200)

    if return_valloader_full:
        valLoader_full = ValDataLoader(train_dir_list, transformINet, 1,
                                prob_style, prob_dir, tps_grid, img_size, reverse=reverse,
                                num_pairs=-1, mini=mini,
                                num_proposals=num_proposals)
        return trainLoader, valLoader, valLoader_full
    else:
        return trainLoader, valLoader
