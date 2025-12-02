import cv2
import numpy as np
from tools import Registration, Retinex, IlluminationChange
import bm3d
from PIL import Image
import os


class Detector:
    def __init__(self, img_path1, img_path2, mask_path=None):
        self.origin = Detector.imread(img_path1)
        self.after = Detector.imread(img_path2)
        if mask_path:
            self.mask = Detector.imread(mask_path)
        self.new_mask = None

    @staticmethod
    def imread(file_path):
        file = Image.open(file_path)
        file = cv2.cvtColor(np.array(file), cv2.COLOR_RGB2BGR)
        return file

    def preprocess(self):
        origin_resized = cv2.resize(self.origin, (640, 480))
        after_resized = cv2.resize(self.after, (640, 480))
        mask_resized = cv2.resize(self.mask, (640, 480)) if self.mask is not None else None
        origin_resized = Retinex.automatedMSRCR(origin_resized, sigma_list=[15, 80, 250])
        after_resized = Retinex.automatedMSRCR(after_resized, sigma_list=[15, 80, 250])

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        lab1 = cv2.cvtColor(origin_resized, cv2.COLOR_BGR2LAB)
        l1, a1, b1 = cv2.split(lab1)
        l1 = clahe.apply(l1)
        lab1 = cv2.merge((l1, a1, b1))
        origin_clahe = cv2.cvtColor(lab1, cv2.COLOR_LAB2BGR)

        lab2 = cv2.cvtColor(after_resized, cv2.COLOR_BGR2LAB)
        l2, a2, b2 = cv2.split(lab2)
        l2 = clahe.apply(l2)
        lab2 = cv2.merge((l2, a2, b2))
        after_clahe = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

        origin_registered, _, _, mask_registered = Registration.siftImageAlignment(after_clahe, origin_clahe, mask=mask_resized)
        self.new_mask = mask_registered
        after_registered = after_clahe.copy()

        gaussian_kernel = cv2.getGaussianKernel(5, 1.5)
        origin_filtered = cv2.filter2D(origin_registered, -1, gaussian_kernel)
        after_filtered = cv2.filter2D(after_registered, -1, gaussian_kernel)

        diff = cv2.absdiff(origin_filtered, after_filtered)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        diff_denoised = bm3d.bm3d(diff_gray, sigma_psd=0.15)
        diff_denoised = np.uint8(diff_denoised)
        _, diff_thresholded = cv2.threshold(diff_denoised, 40, 255, cv2.THRESH_BINARY)

        if mask_registered is not None:
            mask_gray = cv2.cvtColor(mask_registered, cv2.COLOR_BGR2GRAY)
            diff_thresholded = cv2.bitwise_and(diff_thresholded, mask_gray)

        diff_flurred = cv2.medianBlur(diff_thresholded, 3)
        diff_morph = cv2.morphologyEx(diff_flurred, cv2.MORPH_OPEN,
                                      cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        diff_canny = cv2.Canny(diff_morph, 50, 150)

        diff_final = cv2.resize(diff_canny, (self.origin.shape[1], self.origin.shape[0]))

        # 将边缘图用红色叠加到原图上
        highlighted = self.after.copy()
        highlighted[diff_final != 0] = [0, 0, 255]
        return self.origin, highlighted, self.new_mask


if __name__ == "__main__":
    detector = Detector("images/弓桥05-下侧/1.jpg", "images/弓桥05-下侧/2.jpg", "images/弓桥05-下侧/mask.jpg")
    result = detector.preprocess()
    result = np.concatenate((detector.origin, result), axis=1)
    cv2.imwrite("detection_result.jpg", result)



