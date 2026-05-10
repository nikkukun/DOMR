import random
from yolouniow import get_predictor, inference
from dataloader import getDataloader
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator, SAM2ImagePredictor
from sam2.build_sam import build_sam2
from PIL import Image
import matplotlib.pyplot as plt
import torch
import numpy as np
import os
# if using Apple MPS, fall back to CPU for unsupported ops
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(42)

# select the device for computation
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"using device: {device}")

if device.type == "cuda":
    # use bfloat16 for the entire notebook
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
elif device.type == "mps":
    print(
        "\nSupport for MPS devices is preliminary. SAM 2 is trained with CUDA and might "
        "give numerically different outputs and sometimes degraded performance on MPS. "
        "See e.g. https://github.com/pytorch/pytorch/issues/84936 for a discussion."
    )

np.random.seed(3)

def show_anns(anns, borders=True):
    if len(anns) == 0:
        return
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    ax = plt.gca()
    ax.set_autoscale_on(False)

    img = np.ones((sorted_anns[0]['segmentation'].shape[0],
                  sorted_anns[0]['segmentation'].shape[1], 4))
    img[:, :, 3] = 0
    for ann in sorted_anns:
        m = ann['segmentation']
        color_mask = np.concatenate([np.random.random(3), [0.5]])
        img[m] = color_mask
        if borders:
            import cv2
            contours, _ = cv2.findContours(
                m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            # Try to smooth contours
            contours = [cv2.approxPolyDP(
                contour, epsilon=0.01, closed=True) for contour in contours]
            cv2.drawContours(img, contours, -1, (0, 0, 1, 0.4), thickness=1)

    ax.imshow(img)

# sam2_checkpoint = "../checkpoints/sam2.1_hiera_base_plus.pt"
# model_cfg = "../sam2/configs/sam2.1/sam2.1_hiera_b+.yaml"

# sam2_checkpoint = "../checkpoints/sam2.1_hiera_small.pt"
# model_cfg = "../sam2/configs/sam2.1/sam2.1_hiera_s.yaml"

# sam2_checkpoint = "../checkpoints/sam2.1_hiera_tiny.pt"
# model_cfg = "../sam2/configs/sam2.1/sam2.1_hiera_t.yaml"

# sam2 = build_sam2(model_cfg, sam2_checkpoint,
#                   device=device, apply_postprocessing=False)

# mask_generator = SAM2AutomaticMaskGenerator(
#     sam2,
#     points_per_side=24,
#     points_per_batch=64,
#     pred_iou_thresh=0.7,
#     stability_score_thresh=0.92,
#     stability_score_offset=0.7,
#     # crop_n_layers=1,
#     box_nms_thresh=0.7,
#     crop_n_points_downscale_factor=2,
#     min_mask_region_area=25,
#     # use_m2m=True,
# )

# predictor = SAM2ImagePredictor(sam2)

def mask_iou(mask1, mask2):
    bs = mask1.shape[0]
    mask1 = mask1.reshape(bs, -1)
    mask2 = mask2.reshape(1, -1)

    i = (mask1 & mask2).sum(-1)
    u = (mask1 | mask2).sum(-1)

    return i / u

def save_mask_with_image(image, mask, save_path):
    # image = Image.fromarray(image)
    # image.save('1.png')
    image = image.numpy()[0]
    image = image.astype(np.uint8)

    plt.figure(figsize=(20, 20))
    plt.imshow(image)
    plt.axis('off')
    # plt.show()

    ax = plt.gca()
    ax.set_autoscale_on(False)

    mask = mask[0]

    img = np.ones((mask.shape[0], mask.shape[1], 4))
    img[:, :, 3] = 0
    color_mask = np.concatenate([np.random.random(3), [0.5]])
    img[mask] = color_mask
    # if borders:
    #     import cv2
    #     contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    #     # Try to smooth contours
    #     contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
    #     cv2.drawContours(img, contours, -1, (0, 0, 1, 0.4), thickness=1)

    ax.imshow(img)
    plt.savefig(save_path)

def get_revelant_mask(mask_generator, image, mask_gt, bboxes=None):
    # image = torch.concat([image, image], dim=0)
    image = image.numpy().squeeze(0)
    image = image.astype(np.uint8)
    # image = np.transpose(image, (1, 2, 0))

    # from PIL import Image
    # i = Image.fromarray(image)
    # i.save('1.png')

    # masks = mask_generator.generate(image)

    # print(bboxes.bboxes.shape)
    if bboxes.bboxes.shape[0] == 0:
        return mask_gt, 0

    mask_generator.set_image(image)
    masks, scores, _ = mask_generator.predict(
        point_coords=None,
        point_labels=None,
        box=bboxes.bboxes,
        multimask_output=False,
    )

    # segs = np.concatenate([seg for seg in masks['segmentation']], axis=0)

    # print(masks.shape)

    masks = masks.astype(bool)
    if len(masks.shape) == 4:
        masks = masks[:, 0, :, :]

    max_ious = mask_iou(masks, mask_gt)
    # 找到最大 IoU 的索引
    max_iou_idx = np.argmax(max_ious)

    # 获取最大 IoU 和对应的掩码
    max_iou = max_ious[max_iou_idx]
    revelant_mask = masks[max_iou_idx]

    # revelant_mask = None
    # max_iou = -1
    # for mask in masks[0]:
    #     iou = mask_iou(mask, mask_gt)
    #     if iou > max_iou:
    #         max_iou = iou
    #         revelant_mask = mask

    revelant_mask = np.expand_dims(revelant_mask, 0)

    return revelant_mask, max_iou

def get_bboxes(yolowd, images, save_image, save_image_path, cache_data=None):
    if cache_data:
        bboxes, labels = [], []
        for b in range(len(images)):
            if cache_data[b]:
                bboxes.append(cache_data[b]['bboxes'])
                labels.append(cache_data[b]['labels'])
            else:
                bbox, label = inference(yolowd,
                                 images=[images[b]],
                                 save_image=save_image,
                                 save_image_path=save_image_path)
                bboxes.extend(bbox)
                labels.extend(label)
    else:
        bboxes, labels = inference(yolowd,
                           images=images,
                           save_image=save_image,
                           save_image_path=save_image_path)

    return bboxes, labels

if __name__ == '__main__':
    train_dir_list = [
        './data/downsampled_data']  # please update to your local data path
    batch_size = 1
    img_size = (480, 480)
    reverse = False

    trainLoader, valLoader = getDataloader(
        train_dir_list=train_dir_list,
        batch_size=batch_size,
        img_size=img_size,
        reverse=reverse,
    )

    yolowd = get_predictor()

    # trainLoader_iter = iter(trainLoader)
    valLoader_iter = iter(valLoader)

    ious1_list, ious2_list = [], []

    from tqdm import tqdm

    for batch_id, batch in tqdm(enumerate(valLoader_iter), total=len(valLoader_iter)):
        # put all into cuda
        I1 = batch['I1']
        I2 = batch['I2']

        T1 = batch['T1']
        T2 = batch['T2']

        RM1 = batch['RM1']
        RM2 = batch['RM2']

        M1 = batch['M1']
        M2 = batch['M2']

        FM1 = batch['FM1']
        FM2 = batch['FM2']

        img_path1 = batch['img_path1']
        img_path2 = batch['img_path2']

        def to_bool(mask2):
            mask2 = mask2.numpy()
            mask2 = mask2.astype(bool)
            mask2 = mask2.squeeze(1)
            return mask2

        FM1 = to_bool(FM1)
        FM2 = to_bool(FM2)

        Target1 = batch['target1']
        Target2 = batch['target2']

        NEG_IDX = batch['negative']
        POS_IDX = torch.logical_not(NEG_IDX)

        if NEG_IDX[0]:
            continue

        save_image = False

        import time

        time_st = time.time()

        bboxes1 = get_bboxes(yolowd, img_path1, save_image, 'ego_bbox.png')
        bboxes2 = get_bboxes(yolowd, img_path2, save_image, 'exo_bbox.png')

        time_ed = time.time()
        print('bbox', time_ed - time_st)

        time_st = time.time()

        pred_mask1, pred_iou1 = get_revelant_mask(
            predictor, I1, FM1, bboxes1)
        pred_mask2, pred_iou2 = get_revelant_mask(
            predictor, I2, FM2, bboxes2)

        time_ed = time.time()
        print('mask', time_ed - time_st)

        # print(img_path1, img_path2)

        # save_mask_with_image(I1, FM1, 'ego_gt.png')
        # save_mask_with_image(I1, pred_mask1, 'ego_pred.png')
        # save_mask_with_image(I2, FM2, 'exo_gt.png')
        # save_mask_with_image(I2, pred_mask2, 'exo_pred.png')

        print('iou', pred_iou1, pred_iou2)

        ious1_list.append(pred_iou1)
        ious2_list.append(pred_iou2)

        def calc(label, ious_list):
            ious_list = np.array(ious_list)
            print(f'{label} mean: {ious_list.mean()}')
            print(f'{label} < 0.5 mean: {ious_list[ious_list < 0.5].mean()}')
            print(f'{label} >= 0.5 mean: {ious_list[ious_list >= 0.5].mean()}')

        if batch_id % 100 == 99:
            print(f'batch: {batch_id}')
            calc('ego', ious1_list)
            calc('exo', ious2_list)
