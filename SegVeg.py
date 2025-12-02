import pytorch_lightning as pl
import torch
import segmentation_models_pytorch as smp
import numpy as np
import cv2
from segmentation_models_pytorch.encoders import get_preprocessing_fn
import matplotlib.pyplot as plt
from typing import Dict, List

# import logging
# import pathlib
# import pandas as pd
# import os
# import glob
# import numpy as np
# import PIL
# from PIL import Image, ImageCms
# import pickle
# from tqdm import tqdm
# import cv2
# from skimage import color, io
# import time
# import json
# from pathlib import Path

import ast
import glob
import logging
import os
import pickle
import warnings
from pathlib import Path


class VegAnnModel(pl.LightningModule):
    def __init__(self, arch: str, encoder_name: str, in_channels: int, out_classes: int, **kwargs):
        super().__init__()
        self.model = smp.create_model(
            arch,
            encoder_name=encoder_name,
            in_channels=in_channels,
            classes=out_classes,
            **kwargs,)

        # preprocessing parameteres for image
        params = smp.encoders.get_preprocessing_params(encoder_name)
        self.register_buffer("std", torch.tensor(params["std"]).view(1, 3, 1, 1))
        self.register_buffer("mean", torch.tensor(params["mean"]).view(1, 3, 1, 1))

        # for image segmentation dice loss could be the best first choice
        self.loss_fn = smp.losses.DiceLoss(smp.losses.BINARY_MODE, from_logits=True)
        self.train_outputs, self.val_outputs, self.test_outputs = [], [], []

    def forward(self, image: torch.Tensor):
        # normalize image here #todo
        image = (image - self.mean) / self.std
        mask = self.model(image)
        return mask

    def shared_step(self, batch: Dict, stage: str):
        image = batch["image"]

        # Shape of the image should be (batch_size, num_channels, height, width)
        # if you work with grayscale images, expand channels dim to have [batch_size, 1, height, width]
        assert image.ndim == 4

        # Check that image dimensions are divisible by 32,
        # encoder and decoder connected by `skip connections` and usually encoder have 5 stages of
        # downsampling by factor 2 (2 ^ 5 = 32); e.g. if we have image with shape 65x65 we will have
        # following shapes of features in encoder and decoder: 84, 42, 21, 10, 5 -> 5, 10, 20, 40, 80
        # and we will get an error trying to concat these features
        h, w = image.shape[2:]
        assert h % 32 == 0 and w % 32 == 0
        mask = batch["mask"]

        # Shape of the mask should be [batch_size, num_classes, height, width]
        # for binary segmentation num_classes = 1
        assert mask.ndim == 4

        # Check that mask values in between 0 and 1, NOT 0 and 255 for binary segmentation
        assert mask.max() <= 1.0 and mask.min() >= 0
        logits_mask = self.forward(image)

        # Predicted mask contains logits, and loss_fn param `from_logits` is set to True
        loss = self.loss_fn(logits_mask, mask)

        # Lets compute metrics for some threshold
        # first convert mask values to probabilities, then
        # apply thresholding
        prob_mask = logits_mask.sigmoid()
        pred_mask = (prob_mask > 0.5).float()

        # We will compute IoU metric by two ways
        #   1. dataset-wise
        #   2. image-wise
        # but for now we just compute true positive, false positive, false negative and
        # true negative 'pixels' for each image and class
        # these values will be aggregated in the end of an epoch
        tp, fp, fn, tn = smp.metrics.get_stats(pred_mask.long(), mask.long(), mode="binary")

        return {
            "loss": loss,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }

    def shared_epoch_end(self, outputs: List[Dict], stage: str):
        # aggregate step metics
        tp = torch.cat([x["tp"] for x in outputs])
        fp = torch.cat([x["fp"] for x in outputs])
        fn = torch.cat([x["fn"] for x in outputs])
        tn = torch.cat([x["tn"] for x in outputs])

        # per image IoU means that we first calculate IoU score for each image
        # and then compute mean over these scores
        per_image_iou = smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro-imagewise")
        per_image_f1 = smp.metrics.f1_score(tp, fp, fn, tn, reduction="micro-imagewise")
        per_image_acc = smp.metrics.accuracy(tp, fp, fn, tn, reduction="micro-imagewise")
        # dataset IoU means that we aggregate intersection and union over whole dataset
        # and then compute IoU score. The difference between dataset_iou and per_image_iou scores
        # in this particular case will not be much, however for dataset
        # with "empty" images (images without target class) a large gap could be observed.
        # Empty images influence a lot on per_image_iou and much less on dataset_iou.
        dataset_iou = smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro")
        dataset_f1 = smp.metrics.f1_score(tp, fp, fn, tn, reduction="micro")
        dataset_acc = smp.metrics.accuracy(tp, fp, fn, tn, reduction="micro")

        metrics = {
            f"{stage}_per_image_iou": per_image_iou,
            f"{stage}_dataset_iou": dataset_iou,
            f"{stage}_per_image_f1": per_image_f1,
            f"{stage}_dataset_f1": dataset_f1,
            f"{stage}_per_image_acc": per_image_acc,
            f"{stage}_dataset_acc": dataset_acc,
        }

        self.log_dict(metrics, prog_bar=True, sync_dist=True, rank_zero_only=True)

    def training_step(self, batch: Dict, batch_idx: int):
        step_outputs = self.shared_step(batch, "train")
        self.train_outputs.append(step_outputs)
        return step_outputs

    def on_train_epoch_end(self):
        self.shared_epoch_end(self.train_outputs, "train")
        self.train_outputs = []

    def validation_step(self, batch: Dict, batch_idx: int):
        step_outputs = self.shared_step(batch, "valid")
        self.val_outputs.append(step_outputs)
        return step_outputs

    def on_validation_epoch_end(self, *args, **kwargs):
        self.shared_epoch_end(self.val_outputs, "valid")
        self.val_outputs = []

    def test_step(self, batch: Dict, batch_idx: int):
        step_outputs = self.shared_step(batch, "test")
        self.test_outputs.append(step_outputs)
        return step_outputs

    def on_test_epoch_end(self):
        self.shared_epoch_end(self.test_outputs, "test")
        self.test_outputs = []

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=0.0001)


def colorTransform_VegGround(im,X_true,alpha_vert,alpha_g):
    alpha = alpha_vert
    color = [97,65,38]
    # color = [x / 255 for x in color]
    image=np.copy(im)
    for c in range(3):
        image[:, :, c] =np.where(X_true == 0,image[:, :, c] *(1 - alpha) + alpha * color[c] ,image[:, :, c])
    alpha = alpha_g
    color = [34,139,34]
    # color = [x / 255 for x in color]
    for c in range(3):
        image[:, :, c] =np.where(X_true == 1,image[:, :, c] *(1 - alpha) + alpha * color[c] ,image[:, :, c])
    return image

print("VegAnn Class built ✅")

ckt_path = "./content/VegAnn.ckpt"

checkpoint = torch.load(ckt_path, map_location=torch.device('cpu'))
model = VegAnnModel("Unet","resnet34",in_channels = 3, out_classes=1 )
model.load_state_dict(checkpoint["state_dict"])
preprocess_fn = smp.encoders.get_preprocessing_fn("resnet34", pretrained= "imagenet")
model.eval(); # Remove ';' if raised issue, it just avoids printing model summary

print("VegAnn model loaded ✅")

# Function that add mirrored border
# Adding Context/Features helps to better segmentate borders and avoiding artefacts due to patchification
# The mirrored image is not plotted
def add_miror_offset(image: np.ndarray, offset: int):
    """
    create a border around the image
    The border will be mirror reflection of the border elements.
    """
    img = cv2.copyMakeBorder(
        image,
        top=offset,
        bottom=offset,
        left=offset,
        right=offset,
        borderType=cv2.BORDER_REFLECT,)
    return img

# Obviously, you have to remove this artificially created border
def remove_offset(img: np.ndarray, offset: int) -> np.ndarray:
    """
    remove offset from top, both, left, right
    """
    if len(img.shape) == 2:
        height, width = img.shape
        processed_image = img[offset : height - offset, offset : width - offset]
    elif len(img.shape) == 3:
        height, width, _ = img.shape
        processed_image = img[offset : height - offset, offset : width - offset, :]
    else:
        raise ValueError("img must be a 2d or a 3d array")
    return processed_image


def rgb_replacement(
        image: np.ndarray,
        index_mask: np.ndarray,
        mask_value: int,
        channels_values: tuple[int]):
    """
    allow channel attribution for 3 channels masks
    """
    c1, c2, c3 = cv2.split(image)
    v1, v2, v3 = channels_values
    c1[index_mask == mask_value] = v1
    c2[index_mask == mask_value] = v2
    c3[index_mask == mask_value] = v3
    img = cv2.merge((c1, c2, c3))

    return img


def visualization(
        img: np.ndarray, mask: np.ndarray, ignore_classes: list[int] = [0]) -> tuple[np.ndarray, list, list]:
    """
    take an image and corresponding mask and output 3 channel
    rgb visualisation with class color & transparency
    """
    color_vizu = []
    index_class = []
    mask3c = img.copy()
    classes = list(np.unique(mask))
    for c in classes:
        if c not in ignore_classes:
            mask3c = rgb_replacement(mask3c, mask, c, __COLORS[c])
            color_vizu.append(__COLORS[c])
            index_class.append(c)

    mask3c, img = mask3c.astype("uint8"), img.astype("uint8")
    visualization_image = cv2.addWeighted(img, 0.5, mask3c, 0.5, 0)

    return visualization_image, index_class, color_vizu


def Text_Image(
        rgb_image: np.ndarray, text: str, Stg: str, index_class: int, color_vizu: np.ndarray
) -> np.ndarray:
    """
    Add some text and colors to a Visualisation image
    """
    font = cv2.FONT_HERSHEY_DUPLEX
    Pos_txt = (15, 40)
    fontScale = 0.75
    fontColor = (255, 255, 255)
    thickness = 2
    lineType = 0

    cv2.putText(
        rgb_image, text, Pos_txt, font, fontScale, fontColor, thickness, lineType
    )

    Pos_rect = (15, 50)
    if Stg == "VegAnn":
        for c in color_vizu:
            cv2.rectangle(
                rgb_image, Pos_rect, (Pos_rect[0] + 20, Pos_rect[1] + 20), c, -1
            )
            cv2.putText(
                rgb_image,
                "Whole Vegetation",
                (Pos_rect[0] + 35, Pos_rect[1] + 18),
                font,
                fontScale,
                c,
                thickness,
                lineType,
            )

    if Stg == "SegVeg_XG_SVM":
        labels = ["Sol", "Healthy", "Chlorosis (Senescent)"]
        id2label = {idx: c for idx, c in enumerate(labels)}
        idx = 0
        for c in index_class:
            cv2.rectangle(
                rgb_image,
                Pos_rect,
                (Pos_rect[0] + 20, Pos_rect[1] + 20),
                color_vizu[idx],
                -1,
            )
            cv2.putText(
                rgb_image,
                str(id2label[int(c)]),
                (Pos_rect[0] + 35, Pos_rect[1] + 18),
                font,
                fontScale,
                color_vizu[idx],
                thickness,
                lineType,
            )

            idx = idx + 1
            Pos_rect = (Pos_rect[0], Pos_rect[1] + 25)

    if Stg == "SegVeg_Necrosis":
        labels = ["Sol", "Healthy", "Necrosis (Dead)", "Chlorosis (Senescent)"]
        id2label = {idx: c for idx, c in enumerate(labels)}
        idx = 0
        for c in index_class:
            cv2.rectangle(
                rgb_image,
                Pos_rect,
                (Pos_rect[0] + 20, Pos_rect[1] + 20),
                color_vizu[idx],
                -1,
            )
            cv2.putText(
                rgb_image,
                str(id2label[int(c)]),
                (Pos_rect[0] + 35, Pos_rect[1] + 18),
                font,
                fontScale,
                color_vizu[idx],
                thickness,
                lineType,
            )

            idx = idx + 1
            Pos_rect = (Pos_rect[0], Pos_rect[1] + 25)

    return rgb_image


# Custom cmap
__COLORS = [(245, 0, 177),
            (0, 255, 244),
            (245, 232, 0),
            (136, 0, 209)]

# image = cv2.cvtColor(cv2.imread("./content/DJI_20251122094235_0023_V.jpeg"), cv2.COLOR_BGR2RGB)
# image_mirorred = add_miror_offset(image, 50)
#
# preprocess_input = get_preprocessing_fn('resnet34', pretrained='imagenet')
# image_prcd = preprocess_input(image_mirorred)
# image_prcd = image_prcd.astype('float32')
#
# inputs = torch.tensor(image_prcd)
# inputs = inputs.permute(2, 0, 1)
# inputs = inputs[None,:,:,:]
# logits = model(inputs)
# pr_mask = logits.sigmoid()
#
# pred = (pr_mask > 0.5).numpy().astype(np.uint8)
# pred = np.squeeze(pred)
# pred = remove_offset(pred, 50)
#
# visualisation_image_Stg1, index_class, color_vizu = visualization(
#     image, pred
# )
#
# visualisation_image_Stg1 = Text_Image(
#     visualisation_image_Stg1,
#     "VegAnn Whole Vegetation Segmentation",
#     "VegAnn",
#     index_class,
#     color_vizu,
# )
#
# concatenated_image = np.concatenate((image, visualisation_image_Stg1), axis=1)

def process(img, mask=None):
    image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    image_mirorred = add_miror_offset(image, 50)

    preprocess_input = get_preprocessing_fn('resnet34', pretrained='imagenet')
    image_prcd = preprocess_input(image_mirorred)
    image_prcd = image_prcd.astype('float32')

    inputs = torch.tensor(image_prcd)
    inputs = inputs.permute(2, 0, 1)
    inputs = inputs[None, :, :, :]
    logits = model(inputs)

    pr_mask = logits.sigmoid()

    pred = (pr_mask > 0.5).numpy().astype(np.uint8)
    pred = np.squeeze(pred)
    pred = remove_offset(pred, 50)
    pred = cv2.bitwise_and(pred, pred, mask=mask)
    print(pred.shape)
    result, index_class, color_vizu = visualization(
        image, pred
    )
    # 计算植被比率(植被像素/蒙版像素)
    veg_pixels = np.sum((pred == 1).astype(np.uint8))
    mask_pixels = np.sum((mask > 0).astype(np.uint8))
    veg_ratio = veg_pixels / mask_pixels if mask_pixels > 0 else 0
    result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    return image, result, veg_ratio


