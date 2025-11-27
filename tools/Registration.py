import cv2
import numpy as np


def sift_kp(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT.create()
    kp, des = sift.detectAndCompute(gray_image, None)
    kp_image = cv2.drawKeypoints(gray_image, kp, None)
    return kp_image, kp, des

def get_good_match(des1, des2):
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
    return good


def siftImageAlignment(img1, img2, mask=None):
    _, kp1, des1 = sift_kp(img1)
    _, kp2, des2 = sift_kp(img2)
    goodMatch = get_good_match(des1, des2)
    if len(goodMatch) > 4:
        ptsA = np.float32([kp1[m.queryIdx].pt for m in goodMatch]).reshape(-1, 1, 2)
        ptsB = np.float32([kp2[m.trainIdx].pt for m in goodMatch]).reshape(-1, 1, 2)
        ransacReprojThreshold = 4
        H, status = cv2.findHomography(ptsA, ptsB, cv2.RANSAC, ransacReprojThreshold);
        imgOut = cv2.warpPerspective(img2, H, (img1.shape[1], img1.shape[0]),
                                     flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
        if mask is not None:
            mask = cv2.warpPerspective(mask, H, (img1.shape[1], img1.shape[0]),
                                       flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    return imgOut, H, status, mask


if __name__ == "__main__":
    img1 = cv2.imread('../1.jpeg')
    img1 = cv2.resize(img1,dsize=(640,480))
    img2 = cv2.imread('../2.jpeg')
    img2 = cv2.resize(img2,dsize=(640,480))
    result, _, _, mask_out = siftImageAlignment(img1, img2, mask=np.ones(img2.shape[:2], dtype=np.uint8) * 255)
    diff = cv2.absdiff(img1, result)
    allImg = np.concatenate((img1, result, diff), axis=1)
    if mask_out is not None:
        cv2.imshow('Mask Out', mask_out)
    cv2.namedWindow('Result', cv2.WINDOW_NORMAL)
    cv2.imshow('Result', allImg)
    cv2.waitKey(0)
