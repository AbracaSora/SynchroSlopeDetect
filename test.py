import cv2
import numpy as np

from tools import Registration


def find_feature_point_differences(img1, img2, threshold=0.7, distance_threshold=3):
    """
    Find feature points in img1 that are either:
    - Not matched in img2, or
    - Have a large discrepancy (distance) in their corresponding feature points.

    :param img1: First image
    :param img2: Second image
    :param threshold: Matching threshold (lower value means stricter matching)
    :param distance_threshold: Distance threshold to detect large discrepancies
    :return: List of feature points from img1 that meet the criteria
    """
    # Initialize SIFT detector
    sift = cv2.SIFT_create()

    # Detect keypoints and descriptors in both images
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    # Use a FLANN based matcher to find the best matches
    # FLANN parameters
    index_params = dict(algorithm=0, trees=10)
    search_params = dict(checks=50)

    # Create the FLANN matcher and find the matches
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)

    # Apply ratio test to filter out bad matches
    good_matches = []
    for m, n in matches:
        if m.distance < threshold * n.distance:
            good_matches.append(m)

    # Collect matched points
    matched_pts_img1 = [kp1[m.queryIdx].pt for m in good_matches]
    matched_pts_img2 = [kp2[m.trainIdx].pt for m in good_matches]

    # Find unmatched keypoints in img1
    unmatched_pts_img1 = []
    matched_pts_img1_set = set([tuple(pt) for pt in matched_pts_img1])

    for pt in kp1:
        if tuple(pt.pt) not in matched_pts_img1_set:
            unmatched_pts_img1.append(pt.pt)

    # Find points in img1 that have a large distance discrepancy with img2
    large_discrepancy_pts = []
    for i, m in enumerate(good_matches):
        pt_img1 = np.array(kp1[m.queryIdx].pt)
        pt_img2 = np.array(kp2[m.trainIdx].pt)
        distance = np.linalg.norm(pt_img1 - pt_img2)  # Euclidean distance between matched points

        # If the distance between points is larger than a threshold, mark it
        if distance > distance_threshold:  # You can adjust this value
            large_discrepancy_pts.append((pt_img1, pt_img2, distance))

    # Return the points that are either unmatched or have large discrepancies
    return unmatched_pts_img1, large_discrepancy_pts, kp1

def draw_feature_points(img1, unmatched_pts, large_discrepancy_pts, kp1):
    """
    Draw the unmatched and large discrepancy feature points on img1.

    :param img1: The image where the points will be drawn
    :param unmatched_pts: List of unmatched feature points in img1
    :param large_discrepancy_pts: List of points with large discrepancy
    :param kp1: Keypoints from img1 to draw
    :return: The image with points drawn
    """
    # Convert img1 to color (if it's grayscale) for easier visualization
    img1_color = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR) if len(img1.shape) == 2 else img1.copy()

    # Draw unmatched points as red circles
    # for pt in unmatched_pts:
        # cv2.circle(img1_color, tuple(np.int32(pt)), 5, (0, 0, 255), -1)

    # Draw points with large discrepancy as green circles
    for pt_img1, pt_img2, distance in large_discrepancy_pts:
        cv2.circle(img1_color, tuple(np.int32(pt_img1)), 5, (0, 255, 0), -1)

    # Draw the original keypoints on img1 as blue circles
    # img1_color = cv2.drawKeypoints(img1_color, kp1, None, (255, 0, 0), flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)

    return img1_color

# Example usage:
img1 = cv2.imread('1.jpeg')
img1 = cv2.resize(img1, (640, 480))
img2 = cv2.imread('2.jpg')
img2 = cv2.resize(img2, (640, 480))
# 图像对齐
img2, _, _ = Registration.siftImageAlignment(img1, img2)
# 高斯模糊降噪
# gaussian_kernel = cv2.getGaussianKernel(5, 1.5)
# img1 = cv2.filter2D(img1, -1, gaussian_kernel)
# img2 = cv2.filter2D(img2, -1, gaussian_kernel)
# Find feature point differences
unmatched_pts, large_discrepancy_pts, kp1 = find_feature_point_differences(img1, img2)

# Draw the feature points on img1
img1_with_points = draw_feature_points(img1, unmatched_pts, large_discrepancy_pts, kp1)

# Show the result
result = np.concatenate((img1, img2, img1_with_points), axis=1)
cv2.imshow('Feature Points', result)
cv2.waitKey(0)
cv2.destroyAllWindows()
