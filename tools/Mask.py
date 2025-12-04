from pydantic import BaseModel
from typing import Dict, List, Union, Optional
import cv2
import numpy as np


class Shape(BaseModel):
    label: str
    points: List[List[float]]
    group_id: Optional[int] = None
    shape_type: str
    flags: Dict

    # 根据点绘制形状(填充)
    def draw(self, image, color=(0, 255, 0)):
        pts = np.array(self.points, np.int32)
        pts = pts.reshape((-1, 1, 2))
        if self.shape_type == 'polygon':
            cv2.fillPoly(image, [pts], color)
        elif self.shape_type == 'rectangle':
            cv2.rectangle(image, tuple(pts[0]), tuple(pts[1]), color, thickness=-1)
        elif self.shape_type == 'circle':
            center = tuple(map(int, pts[0][0]))
            radius = int(np.linalg.norm(pts[0] - pts[1]))
            cv2.circle(image, center, radius, color, thickness=-1)
        # 可以添加更多形状类型
        return image


class Mask(BaseModel):
    version: str
    flags: dict
    shapes: List[Shape]
    imagePath: str
    imageData: str | None
    imageHeight: int
    imageWidth: int

    def draw_all(self, color=(0, 255, 0)):
        mask_image = np.zeros((self.imageHeight, self.imageWidth, 3), dtype=np.uint8)
        for shape in self.shapes:
            mask_image = shape.draw(mask_image, color=color)
        return mask_image

if __name__ == "__main__":
    # 测试代码
    import json

    with open('../2011_000025.json', 'r') as f:
        mask_data = json.load(f)

    mask = Mask(**mask_data)
    mask_image = mask.draw_mask()
    cv2.imwrite('output_mask.png', mask_image)

