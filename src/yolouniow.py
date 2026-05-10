# Copyright (c) Tencent Inc. All rights reserved.
import os
import cv2
import argparse
import os.path as osp

import torch
from mmengine.config import Config, DictAction
from mmengine.runner.amp import autocast
from mmengine.dataset import Compose
from mmengine.utils import ProgressBar
from mmdet.apis import init_detector
from mmdet.utils import get_test_pipeline_cfg

from torchvision.ops import nms
import supervision as sv

BOUNDING_BOX_ANNOTATOR = sv.BoundingBoxAnnotator(thickness=1)
MASK_ANNOTATOR = sv.MaskAnnotator()

class LabelAnnotator(sv.LabelAnnotator):

    @staticmethod
    def resolve_text_background_xyxy(
        center_coordinates,
        text_wh,
        position,
    ):
        center_x, center_y = center_coordinates
        text_w, text_h = text_wh
        return center_x, center_y, center_x + text_w, center_y + text_h

LABEL_ANNOTATOR = LabelAnnotator(text_padding=4,
                                 text_scale=0.5,
                                 text_thickness=1)

def parse_args():
    parser = argparse.ArgumentParser(description='YOLO-World Demo')
    # parser.add_argument('config', help='test config file path')
    # parser.add_argument('checkpoint', help='checkpoint file')
    # parser.add_argument('image', help='image path, include image file or dir.')
    # parser.add_argument(
    #     'text',
    #     help=
    #     'text prompts, including categories separated by a comma or a txt file with each line as a prompt.'
    # )
    parser.add_argument('--topk',
                        default=40,
                        type=int,
                        help='keep topk predictions.')
    parser.add_argument('--threshold',
                        default=0.01,
                        type=float,
                        help='confidence score threshold for predictions.')
    parser.add_argument('--device',
                        default='cuda:0',
                        help='device used for inference.')
    parser.add_argument('--show',
                        action='store_true',
                        help='show the detection results.')
    parser.add_argument(
        '--annotation',
        action='store_true',
        help='save the annotated detection results as yolo text format.')
    parser.add_argument('--amp',
                        action='store_true',
                        help='use mixed precision for inference.')
    parser.add_argument('--output-dir',
                        default='demo_outputs',
                        help='the directory to save outputs')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    args = parser.parse_args()
    return args

def inference_detector(model,
                       image,
                       texts,
                       test_pipeline,
                       max_dets=100,
                       score_thr=0.3,
                       output_dir='./work_dir',
                       use_amp=False,
                       show=False,
                       save_image=False,
                       save_image_path=None,
                       annotation=False):
    # data_info = dict(img_id=0, img_path=image)
    data_info = dict(img_id=0, img_path=image, texts=texts)
    data_info = test_pipeline(data_info)
    data_batch = dict(inputs=data_info['inputs'].unsqueeze(0),
                      data_samples=[data_info['data_samples']])

    with autocast(enabled=use_amp), torch.no_grad():
        output = model.test_step(data_batch)[0]
        pred_instances = output.pred_instances
        keep = nms(pred_instances.bboxes,
                   pred_instances.scores,
                   iou_threshold=0.6)
        pred_instances = pred_instances[keep]
        pred_instances = pred_instances[pred_instances.scores.float() >
                                        score_thr]

    if len(pred_instances.scores) > max_dets:
        indices = pred_instances.scores.float().topk(max_dets)[1]
        pred_instances = pred_instances[indices]

    pred_instances = pred_instances.cpu().numpy()

    if 'masks' in pred_instances:
        masks = pred_instances['masks']
    else:
        masks = None

    if save_image:
        detections = sv.Detections(xyxy=pred_instances['bboxes'],
                                   class_id=pred_instances['labels'],
                                   confidence=pred_instances['scores'],
                                   mask=masks)

        labels = [
            f"{texts[class_id][0]} {confidence:0.2f}" for class_id, confidence in
            zip(detections.class_id, detections.confidence)
        ]

        # label images
        image = cv2.imread(image)
        anno_image = image.copy()
        image = BOUNDING_BOX_ANNOTATOR.annotate(image, detections)
        image = LABEL_ANNOTATOR.annotate(image, detections, labels=labels)
        if masks is not None:
            image = MASK_ANNOTATOR.annotate(image, detections)
        cv2.imwrite(save_image_path, image)

    return pred_instances

config = "YOLO-UniOW-main/configs/pretrain/yolo_uniow_s_lora_bn_5e-4_100e_8gpus_obj365v1_goldg_train_lvis_minival.py"  # please update to your local path
checkpoint = "YOLO-UniOW-main/checkpoints/yolo_uniow_s_lora_bn_5e-4_100e_8gpus_obj365v1_goldg_train_lvis_minival.pth"  # please update to your local path

# image = 'path/to/image'  # 默认图像路径，可以是文件或目录

# 文本提示，可以是用逗号分隔的类别或每行一个提示的文本文件
# text = 'text prompts, including categories separated by a comma or a txt file with each line as a prompt.'

# 其他参数
topk = 160  # 保留的 topk 预测结果
threshold = 0.01  # 预测结果的置信度分数阈值
device = 'cuda:0'  # 用于推理的设备
show = False  # 是否显示检测结果
annotation = False  # 是否将注释的检测结果保存为 yolo 文本格式
amp = False  # 是否使用混合精度进行推理
output_dir = 'demo_outputs'  # 保存输出结果的目录
texts = []
test_pipeline = None

# 配置选项，覆盖配置文件中的一些设置
cfg_options = None  # 默认不覆盖任何配置

def get_predictor(device):
    global config, checkpoint, topk, threshold, show, annotation, amp, output_dir, texts, test_pipeline, cfg_options
    # args = parse_args()

    # load config
    cfg = Config.fromfile(config)
    if cfg_options is not None:
        cfg.merge_from_dict(cfg_options)

    cfg.work_dir = osp.join('./work_dirs',
                            osp.splitext(osp.basename(config))[0])
    # init model
    cfg.load_from = checkpoint
    model = init_detector(cfg, checkpoint=checkpoint, device=device)
    print(f'load yolouniow to device: {device}')

    # init test pipeline
    test_pipeline_cfg = get_test_pipeline_cfg(cfg=cfg)
    # test_pipeline[0].type = 'mmdet.LoadImageFromNDArray'
    test_pipeline = Compose(test_pipeline_cfg)

    # if text.endswith('.txt'):
    #     with open(text) as f:
    #         lines = f.readlines()
    #     texts = [[t.rstrip('\r\n')] for t in lines] + [[' ']]
    # else:
    #     texts = [[t.strip()] for t in text.split(',')] + [[' ']]

    if not osp.exists(output_dir):
        os.mkdir(output_dir)

    # # load images
    # if not osp.isfile(image):
    #     images = [
    #         osp.join(image, img) for img in os.listdir(image)
    #         if img.endswith('.png') or img.endswith('.jpg')
    #     ]
    # else:
    #     images = [image]

    # texts = [[t.strip()] for t in text.split(',')] + [[' ']]

    egoexo_vocab_path = 'data/egoexo/vocab.txt'  # please update to your local path
    egoexo_texts = []
    # with open(egoexo_vocab_path, 'r') as f:
    #     egoexo_texts = list(f.readlines())
    #     egoexo_texts = [[x] for x in egoexo_texts]

    from mmdet.datasets import CocoDataset, LVISDataset
    # texts = [[x] for x in CocoDataset.METAINFO['classes']] + [[' ']]
    texts = egoexo_texts + [[x] for x in LVISDataset.METAINFO['classes']] + [[' ']]
    # texts = egoexo_texts + [[' ']]

    print(f'vocab size: {len(texts)}')

    # reparameterize texts
    model.reparameterize(texts)

    return model

import numpy as np

def inference(model, images, save_image=False, save_image_path=None):

    preds, labels = [], []
    for image_path in images:
        with torch.no_grad():
            pred = inference_detector(model,
                                    image_path,
                                    texts,
                                    test_pipeline,
                                    topk,
                                    threshold,
                                    output_dir=output_dir,
                                    use_amp=amp,
                                    show=show,
                                    annotation=annotation,
                                    save_image=save_image,
                                    save_image_path=save_image_path)  
            preds.append(pred.bboxes)
            labels.append(pred.labels)

    return preds, labels
