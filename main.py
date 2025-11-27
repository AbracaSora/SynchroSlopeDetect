import cv2
import numpy as np
from tools import Registration, Retinex, IlluminationChange
import bm3d
from PIL import Image
import os


def file_reader(file_path):
    file = Image.open(file_path)
    file = cv2.cvtColor(np.array(file), cv2.COLOR_RGB2BGR)
    return file


if not os.path.exists('log'):
    os.makedirs('log')

img1 = file_reader('images/弓桥05-下侧/1.jpg')
img1 = cv2.resize(img1, (640, 480))
img2 = file_reader('images/弓桥05-下侧/2.jpg')
img2 = cv2.resize(img2, (640, 480))
mask = file_reader('images/弓桥05-下侧/mask.jpg')
mask = cv2.resize(mask, (640, 480))
after = img2.copy()
ori, _, _, _ = Registration.siftImageAlignment(img2, img1)
# Retinex处理
img1 = Retinex.automatedMSRCR(img1, sigma_list=[15, 80, 250])
img2 = Retinex.automatedMSRCR(img2, sigma_list=[15, 80, 250])
# img1 = Retinex.MSRCP(img1, sigma_list=[15, 80, 250], low_clip=0.01, high_clip=0.99)
# img2 = Retinex.MSRCP(img2, sigma_list=[15, 80, 250], low_clip=0.01, high_clip=0.99)
# CLAHE增强对比度
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
lab1 = cv2.cvtColor(img1, cv2.COLOR_BGR2LAB)
l1, a1, b1 = cv2.split(lab1)
l1 = clahe.apply(l1)
lab1 = cv2.merge((l1, a1, b1))
img1 = cv2.cvtColor(lab1, cv2.COLOR_LAB2BGR)

lab2 = cv2.cvtColor(img2, cv2.COLOR_BGR2LAB)
l2, a2, b2 = cv2.split(lab2)
l2 = clahe.apply(l2)
lab2 = cv2.merge((l2, a2, b2))
img2 = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

result2 = img2.copy()
cv2.imwrite('log/mask.jpg', mask)
result1, _, _, mask = Registration.siftImageAlignment(img2, img1, mask=mask)

gaussian_kernel = cv2.getGaussianKernel(5, 1.5)
result1 = cv2.filter2D(result1, -1, gaussian_kernel)
cv2.imwrite('log/result1.jpg', result1)
result2 = cv2.filter2D(result2, -1, gaussian_kernel)
cv2.imwrite('log/result2.jpg', result2)
diff = cv2.absdiff(result1, result2)
cv2.imwrite('log/diff.jpg', diff)
# 均值去噪
diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
diff = bm3d.bm3d(diff, sigma_psd=0.15)
diff = np.uint8(diff)
_, diff = cv2.threshold(diff, 40, 255, cv2.THRESH_BINARY)

# cv2.imwrite('log/diff_blur.jpg', diff)
# 保留差距较大的区域

cv2.imwrite('log/diff_binary.jpg', diff)

if mask is not None:
    mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    _, mask_binary = cv2.threshold(mask_gray, 1, 255, cv2.THRESH_BINARY)
    diff = cv2.bitwise_and(diff, diff, mask=mask_binary)
    cv2.imwrite('log/diff_masked.jpg', diff)

# diff = bm3d.bm3d(diff, sigma_psd=0.15) * 255
# diff = np.uint8(diff)
# 中值滤波平滑
diff = cv2.medianBlur(diff, 3)
_, diff = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
# 对diff进行开运算，去除噪点
kernel = np.ones((5, 5), np.uint8)
diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, kernel)
diff = cv2.cvtColor(diff, cv2.COLOR_GRAY2BGR)
cv2.imwrite('log/diff_morphology.jpg', diff)
edge_diff = cv2.Canny(diff, 50, 150)
cv2.imwrite('log/edge_diff.jpg', edge_diff)
white_pixel = np.where(edge_diff == 255)
ori[white_pixel[0], white_pixel[1]] = [0, 0, 255]
after[white_pixel[0], white_pixel[1]] = [0, 0, 255]
# 将edge_diff转换为三通道图像以便显示
edge_diff = cv2.cvtColor(edge_diff, cv2.COLOR_GRAY2BGR)
# 显示结果
result = np.concatenate((ori, after, edge_diff), axis=1)
cv2.imwrite('log/result.jpg', result)
# result = np.concatenate((result1, result2, diff), axis=1)
cv2.imshow('Result', result)
cv2.waitKey(0)
cv2.destroyAllWindows()
