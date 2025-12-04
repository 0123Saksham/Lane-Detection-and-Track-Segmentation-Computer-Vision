import numpy as np
import cv2
import os
import sys
import math
import matplotlib.pyplot as plt
import csv
DETECTION_MODE = "straight"
def color_segmentation_lab(image):
    hsv = my_bgr_to_hsv(image)
    h, s, v = my_split(hsv)
    v_enhanced = my_CLAHE(v,clipLimit=4.0, tileGridSize=(6,6))
    hsv_enhanced = my_merge([h, s, v_enhanced])
    bgr_enhanced = my_hsv_to_bgr(hsv_enhanced)
    # plt.figure(figsize=(6,6))
    # plt.imshow(cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2RGB))
    # plt.title("Enhanced LAB Image")
    # plt.axis("off")
    # plt.show()
    lab = my_bgr_to_lab(bgr_enhanced)
    L, A, B = my_split(lab)    
    L_enhanced = my_CLAHE(L,clipLimit=2.0, tileGridSize=(8,8))
    lab_enhanced = my_merge([L_enhanced, A, B])
    lower_bound = np.array([230,100,-10])
    upper_bound = np.array([255, 130, 270])
    
    mask = my_inRange(lab_enhanced, lower_bound, upper_bound) 
    # Visualize the mask
    # plt.figure(figsize=(6,6))
    # plt.imshow(mask, cmap='gray')
    # plt.title("LAB-based Segmentation Mask")
    # plt.axis("off")
    # plt.show()
    
    return mask

def process_image(image_path, output_path):
    grass= False
    image = cv2.imread(image_path)
    if is_green_dominant(image):
        grass= True
        # print("Image is green-dominant. Applying track segmentation pipeline.")
        track_mask = color_segmentation_lab(image)
        # plt.figure(figsize=(6,6))
        # plt.imshow(track_mask, cmap='gray')
        # plt.title("Track Segmentation Mask")
        # plt.axis("off")
        # plt.show()
        mask_resized = cv2.resize(track_mask, (500, 500))
        edges = canny_edge_detection_grasstype(mask_resized)
        edges[:int(0.10 * edges.shape[0]), :] = 0
    else:
        grass=False
        # print("Image is not green-dominant. Using standard preprocessing.")
        preprocessed = preprocess_image(image, new_width=500, new_height=500)
        edges = canny_edge_detection_nongrasstype(preprocessed)
        edges[:int(0.12 * edges.shape[0]), :] = 0
        # plt.figure(figsize=(6,6))
        # plt.imshow(edges, cmap='gray')
        # plt.title("Track Segmentation Mask")
        # plt.axis("off")
        # plt.show()
    orig_resized = cv2.resize(image, (500, 500))
    
    if DETECTION_MODE == "straight":
        if grass==True:
            lane_boundaries, detected_lines = detect_lane_boundaries_grasstype(orig_resized, edges)
        else:
            lane_boundaries = detect_lane_boundaries_nongrasstype(orig_resized, edges)

    elif DETECTION_MODE == "curved":  
        lane_boundaries = detect_curved_tracks1(orig_resized, edges)
    else:
        print("Invalid DETECTION_MODE specified. Using original image.")
        lane_boundaries = orig_resized.copy()
    
    # lane_boundaries_rgb = cv2.cvtColor(lane_boundaries, cv2.COLOR_BGR2RGB)
    # plt.figure(figsize=(6,6))
    # plt.imshow(lane_boundaries_rgb)
    # plt.title("Lane Boundary Detection (" + DETECTION_MODE.capitalize() + ")")
    # plt.axis("off")
    # plt.show()
    
    cv2.imwrite(output_path, lane_boundaries)
    print("Processed and saved:", output_path)

def canny_edge_detection_nongrasstype(img, lowThresholdRatio=0.17, highThresholdRatio=0.33):
    """
    Perform the full Canny edge detection process.
    Display intermediate results using matplotlib.
    # """
    
    # kernel = gaussian_kernel(size=5, sigma=1.2)
    # img_blur = convolve(img, kernel)
    img_blur = my_bilateral_filter(img, d=7, sigmaColor=80, sigmaSpace=30)
    # img_blur = cv2.medianBlur(img, ksize=5)
    # plt.imshow(img_blur, cmap='gray')
    # plt.title("After Gaussian Filter")
    # plt.axis("off")
    # plt.show()

    gradient, theta = sobel_filters(img_blur)
    grad_display = np.uint8(gradient)

    # print("Sobel Filter applied")
    # plt.figure(figsize=(6,6))
    # plt.imshow(grad_display, cmap='gray')
    # plt.title("After Sobel Filter (Gradient Magnitude)")
    # plt.axis("off")
    # plt.show()

    nonMaxImg = non_max_suppression(gradient, theta)
    # plt.figure(figsize=(6,6))
    # plt.imshow(nonMaxImg, cmap='gray')
    # plt.title("After Non-Maximum Suppression")
    # plt.axis("off")
    # plt.show()

    thresholdImg, weak, strong = double_threshold(nonMaxImg, lowThresholdRatio, highThresholdRatio)
    # plt.figure(figsize=(6,6))
    # plt.imshow(thresholdImg, cmap='gray')
    # plt.title("After Double Thresholding")
    # plt.axis("off")
    # plt.show()
    
    img_final = hysteresis(thresholdImg, weak, strong)
    # plt.figure(figsize=(6,6))
    # plt.imshow(img_final, cmap='gray')
    # plt.title("Final Edge Detection (Black & White)")
    # plt.axis("off")
    # plt.show()
    

    # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    # refined_edges = cv2.morphologyEx(img_final, cv2.MORPH_CLOSE, kernel)
    # plt.figure(figsize=(6,6))
    # plt.imshow(refined_edges, cmap='gray')
    # plt.title("Final Edge Detection (Black & White)")
    # plt.axis("off")
    # plt.show()

    return img_final.astype(np.uint8)

def detect_lane_boundaries_nongrasstype(orig_img, edges, vote_threshold=45, bin_size=12, best_k=1, rho_diff_threshold=0):
    """
    Detect straight lane boundaries using a manually implemented Hough Transform
    and overlay the detected lines on the original color image.
    
    Parameters:
      orig_img: the original color image (resized appropriately).
      edges: the binary edge image obtained from Canny edge detection.
      vote_threshold: the minimum number of votes required in the accumulator
                      to consider a line as detected.
    
    Returns:
      lane_img: a copy of the original image with the detected lines overlaid in red.
    """
    height, width = edges.shape

    # Theta values from 0 to 180 degrees (in radians) with 1-degree resolution.
    thetas = np.deg2rad(np.arange(0, 180, 1))
    num_thetas = len(thetas)

    # The maximum possible rho is the diagonal length of the image.
    diag_len = int(np.ceil(np.hypot(width, height)))
    rhos = np.linspace(-diag_len, diag_len, diag_len * 2 + 1)
    num_rhos = len(rhos)

    # Create the accumulator array.
    accumulator = np.zeros((num_rhos, num_thetas), dtype=np.int32)

    # (y, x) indices of edge pixels.
    y_idxs, x_idxs = np.nonzero(edges)

    # Precompute cos and sin for each theta.
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    # Voting in the accumulator.
    for i in range(len(x_idxs)):
        x = x_idxs[i]
        y = y_idxs[i]
        for t_idx in range(num_thetas):
            rho = x * cos_t[t_idx] + y * sin_t[t_idx]
            rho_idx = int(round(rho)) + diag_len  # offset for negative rhos
            accumulator[rho_idx, t_idx] += 1

    # Collect all lines that meet the vote threshold.
    detected_lines = []
    for r_idx in range(num_rhos):
        for t_idx in range(num_thetas):
            votes = accumulator[r_idx, t_idx]
            if votes >= vote_threshold:
                rho_val = rhos[r_idx]
                theta_val = thetas[t_idx]
                detected_lines.append((rho_val, theta_val, votes))

    # Group lines into angular bins.
    bins = {}
    for (rho_val, theta_val, votes) in detected_lines:
        angle_deg = np.rad2deg(theta_val)
        bin_index = int(angle_deg // bin_size)
        if bin_index not in bins:
            bins[bin_index] = []
        bins[bin_index].append((rho_val, theta_val, votes))

    # For each bin, select up to best_k lines that are distinct in rho.
    selected_lines = []
    for bin_index, lines in bins.items():
        # Sort lines in the bin by vote count descending.
        lines.sort(key=lambda x: x[2], reverse=True)
        chosen = []
        for line in lines:
            rho_val, theta_val, votes = line
            # Accept the line if it differs from all chosen lines in rho by at least rho_diff_threshold.
            if all(abs(rho_val - chosen_line[0]) > rho_diff_threshold for chosen_line in chosen):
                chosen.append(line)
            if len(chosen) >= best_k:
                break
        selected_lines.extend(chosen)
    
    
    filtered_lines = remove_lines_by_angle(selected_lines, remove_lower=80, remove_upper=105)
    filtered_lines1 = remove_lines_by_angle(filtered_lines, remove_lower=0, remove_upper=5)
    filtered_lines2 = remove_lines_by_angle(filtered_lines1, remove_lower=175, remove_upper=179)

    selected_lines1 = remove_close_rho_lines(filtered_lines2, rho_diff_threshold=20)
    # Overlay the selected lines on the original image.
    lane_img = orig_img.copy()
    for (rho, theta, votes) in selected_lines1:
        a = np.cos(theta)
        b = np.sin(theta)
        x0 = a * rho
        y0 = b * rho
        pt1 = (int(x0 + 1000 * (-b)), int(y0 + 1000 * (a)))
        pt2 = (int(x0 - 1000 * (-b)), int(y0 - 1000 * (a)))
        cv2.line(lane_img, pt1, pt2, (0, 255, 0), 2)
    
    return lane_img
def median_blur(image, ksize=5):
    """
    Apply a median blur filter to the input image.

    Parameters:
        image (numpy.ndarray): The input image. Can be grayscale (2D) or color (3D).
        ksize (int): The size of the kernel (must be an odd integer).

    Returns:
        numpy.ndarray: The median-blurred image.
    """
    if ksize % 2 == 0:
        raise ValueError("Kernel size must be odd.")

    # If image is grayscale
    if len(image.shape) == 2:
        pad_size = ksize // 2
        # Pad the image to handle borders
        padded = np.pad(image, pad_size, mode='reflect')
        blurred = np.zeros_like(image)

        # Iterate over each pixel in the image
        for i in range(image.shape[0]):
            for j in range(image.shape[1]):
                # Extract the ksize x ksize window
                window = padded[i:i+ksize, j:j+ksize]
                # Compute the median and assign it to the output image
                blurred[i, j] = np.median(window)
        return blurred

    # If image is color, process each channel separately
    elif len(image.shape) == 3:
        # Create an empty array with the same shape as the input
        blurred = np.zeros_like(image)
        for c in range(image.shape[2]):
            # Apply median_blur on each channel recursively
            blurred[:, :, c] = median_blur(image[:, :, c], ksize)
        return blurred
    
def canny_edge_detection_grasstype(img, lowThresholdRatio=0.18, highThresholdRatio=0.32):
    """
    Perform the full Canny edge detection process.
    Display intermediate results using matplotlib.
    # """
    # kernel = gaussian_kernel(size=5, sigma=2.0)
    # img_blur = convolve(img, kernel)
    # img_blur = cv2.bilateralFilter(img, d=5, sigmaColor=80, sigmaSpace=30)
    img_blur1 = median_blur(img, ksize=5)
    # plt.imshow(img_blur1, cmap='gray')
    # plt.title("After Median Filter")
    # plt.axis("off")
    # plt.show()

    gradient, theta = sobel_filters(img_blur1)
    grad_display = np.uint8(gradient)
    # print("Sobel Filter applied")
    # plt.figure(figsize=(6,6))
    # plt.imshow(grad_display, cmap='gray')
    # plt.title("After Sobel Filter (Gradient Magnitude)")
    # plt.axis("off")
    # plt.show()

    nonMaxImg = non_max_suppression(gradient, theta)
    # plt.figure(figsize=(6,6))
    # plt.imshow(nonMaxImg, cmap='gray')
    # plt.title("After Non-Maximum Suppression")
    # plt.axis("off")
    # plt.show()

    thresholdImg, weak, strong = double_threshold(nonMaxImg, lowThresholdRatio, highThresholdRatio)
    # plt.figure(figsize=(6,6))
    # plt.imshow(thresholdImg, cmap='gray')
    # plt.title("After Double Thresholding")
    # plt.axis("off")
    # plt.show()
    
    img_final = hysteresis(thresholdImg, weak, strong)
    # plt.figure(figsize=(6,6))
    # plt.imshow(img_final, cmap='gray')
    # plt.title("Final Edge Detection (Black & White)")
    # plt.axis("off")
    # plt.show()

    
    return img_final.astype(np.uint8)

def detect_lane_boundaries_grasstype(orig_img, edges, vote_threshold=53, bin_size=8, best_k=2, rho_diff_threshold=0):
    
    height, width = edges.shape

    # Theta values from 0 to 180 degrees (in radians) with 1-degree resolution.
    thetas = np.deg2rad(np.arange(0, 180, 1))
    num_thetas = len(thetas)

    # The maximum possible rho is the diagonal length of the image.
    diag_len = int(np.ceil(np.hypot(width, height)))
    rhos = np.linspace(-diag_len, diag_len, diag_len * 2 + 1)
    num_rhos = len(rhos)

    # Create the accumulator array.
    accumulator = np.zeros((num_rhos, num_thetas), dtype=np.int32)

    # (y, x) indices of edge pixels.
    y_idxs, x_idxs = np.nonzero(edges)

    # Precompute cos and sin for each theta.
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    # Voting in the accumulator.
    for i in range(len(x_idxs)):
        x = x_idxs[i]
        y = y_idxs[i]
        for t_idx in range(num_thetas):
            rho = x * cos_t[t_idx] + y * sin_t[t_idx]
            rho_idx = int(round(rho)) + diag_len  # offset for negative rhos
            accumulator[rho_idx, t_idx] += 1

    detected_lines = []
    for r_idx in range(num_rhos):
        for t_idx in range(num_thetas):
            votes = accumulator[r_idx, t_idx]
            if votes >= vote_threshold:
                rho_val = rhos[r_idx]
                theta_val = thetas[t_idx]
                detected_lines.append((rho_val, theta_val, votes))
    # for lines in detected_lines:
        # print("(" ,lines[0],",",np.rad2deg(lines[1]),",",lines[2],")")

    bins = {}
    for (rho_val, theta_val, votes) in detected_lines:
        angle_deg = np.rad2deg(theta_val)
        rho_norm, theta_norm = normalize_line(rho_val, angle_deg)

        bin_index = int(angle_deg // bin_size)
        if bin_index not in bins:
            bins[bin_index] = []
        bins[bin_index].append((rho_val, theta_val, votes))
    # for bin in bins:
        # print(bin)
    # For each bin, select up to best_k lines that are distinct in rho.
    selected_lines = []
    for bin_index, lines in bins.items():
        # Sort lines in the bin by vote count descending.
        lines.sort(key=lambda x: x[2], reverse=True)
        chosen = []
        for line in lines:
            rho_val, theta_val, votes = line
            # Accept the line if it differs from all chosen lines in rho by at least rho_diff_threshold.
            if all(abs(rho_val - chosen_line[0]) > rho_diff_threshold for chosen_line in chosen):
                # print("(-----------Selected lines" ,line[0],",",np.rad2deg(line[1]),",",line[2],")")
                chosen.append(line)
            if len(chosen) >= best_k:
                break
        selected_lines.extend(chosen)
    filtered_lines = remove_lines_by_angle(selected_lines, remove_lower=80, remove_upper=107)
    filtered_lines1 = remove_lines_by_angle(filtered_lines, remove_lower=0, remove_upper=3)

    # for lines in filtered_lines:
    #     print("(Filtered lines" ,lines[0],",",np.rad2deg(lines[1]),",",lines[2],")")
    selected_lines1 = remove_close_rho_lines(filtered_lines1, rho_diff_threshold=20)
    # for lines in selected_lines1:
    #     print("(----------Selected lines1" ,lines[0],",",np.rad2deg(lines[1]),",",lines[2],")")
    # Overlay the selected lines on the original image.
    if(len(selected_lines1) >3):
        selected_lines1.sort(key=lambda x: x[2],reverse=True)
        selected_lines1 = selected_lines1[:3]

    lane_img = orig_img.copy()
    for (rho, theta, votes) in selected_lines1:
        a = np.cos(theta)
        b = np.sin(theta)
        x0 = a * rho
        y0 = b * rho
        pt1 = (int(x0 + 1000 * (-b)), int(y0 + 1000 * (a)))
        pt2 = (int(x0 - 1000 * (-b)), int(y0 - 1000 * (a)))
        cv2.line(lane_img, pt1, pt2, (0, 255, 0), 2)
    
    return lane_img, selected_lines1
def detect_curved_tracks1(orig_img, edges):
    """
    Detect curved lane boundaries using polynomial fitting and overlay the fitted curve on the original image.
    
    Parameters:
      orig_img: The original color image (assumed resized appropriately).
      edges: The binary edge image obtained from Canny edge detection.
      
    Returns:
      lane_img: A copy of the original image with the fitted polynomial curve (lane boundary)
                overlaid in green.
    """
    # Get image dimensions.
    height, width = edges.shape

    # Use the entire image as the region of interest.
    roi = edges  # Entire image used as ROI
    
    # Extract the (row, col) coordinates of nonzero edge pixels in the ROI.
    pts = np.column_stack(np.nonzero(roi))
    
    if pts.shape[0] == 0:
        print("No edge points found for polynomial fitting.")
        return orig_img
    
    # No need to adjust row coordinates since ROI is the full image.
    ys = pts[:, 0]
    xs = pts[:, 1]

    # Fit a second-order polynomial: x = a*y^2 + b*y + c.
    poly_coeffs = np.polyfit(ys, xs, 2)
    poly = np.poly1d(poly_coeffs)

    # Generate y-values from the minimum to maximum detected edge point.
    y_vals = np.linspace(ys.min(), ys.max(), num=100).astype(np.int32)
    # Compute corresponding x-values from the fitted polynomial.
    x_vals = poly(y_vals).astype(np.int32)

    # Create a copy of the original image for overlaying the detected curve.
    lane_img = orig_img.copy()
    # Build an array of points for drawing; each point is (x, y).
    pts_curve = np.vstack((x_vals, y_vals)).T.reshape((-1, 1, 2))

    # Draw the polynomial curve on the image in green (BGR: (0, 255, 0)), thickness 3.
    cv2.polylines(lane_img, [pts_curve], isClosed=False, color=(0, 255, 0), thickness=3)
    
    return lane_img


def detect_curved_tracks(orig_img, edges, distance_threshold=10):
    """
    Detect two curved lane boundaries by performing polynomial fitting twice:
      1. Fit a polynomial to all edge points in the ROI (lower part of the image).
      2. Remove edge pixels that lie close to this curve (within a horizontal distance threshold).
      3. Fit a polynomial to the remaining edge points to detect the second lane boundary.
    
    The function then overlays both curves on a copy of the original image.
    
    Parameters:
      orig_img: The original color image (assumed resized appropriately).
      edges: A binary edge image (e.g., from Canny edge detection).
      distance_threshold: Maximum horizontal distance (in pixels) from the fitted curve
                          for an edge pixel to be considered as part of that lane boundary.
    
    Returns:
      lane_img: A copy of the original image with the two detected lane boundaries drawn.
    """
    
    height, width = edges.shape

    # Define ROI: use the lower 3/4 (or lower half) of the image. Here, we'll use the lower half.
    roi = edges[height//2:, :]
    # Get coordinates of nonzero edge pixels in the ROI. (rows, cols)
    pts = np.column_stack(np.nonzero(roi))
    if pts.shape[0] == 0:
        print("No edge points found in the ROI for polynomial fitting.")
        return orig_img

    # Adjust row indices so that they refer to full-image coordinates.
    pts[:, 0] += height // 2
    pts_y = pts[:, 0]
    pts_x = pts[:, 1]

    # First polynomial fit to all points.
    try:
        poly1_coeffs = np.polyfit(pts_y, pts_x, 2)
    except np.RankWarning:
        print("Insufficient data for polynomial fitting.")
        return orig_img
    poly1 = np.poly1d(poly1_coeffs)

    # Create a mask of points to remove: those whose x coordinate is within distance_threshold of poly1.
    removal_mask = np.abs(pts_x - poly1(pts_y)) < distance_threshold

    # Separate the points into those that are part of the first lane and those that are not.
    pts_x_remaining = pts_x[~removal_mask]
    pts_y_remaining = pts_y[~removal_mask]

    # Fit a second polynomial to the remaining points, if any.
    if pts_y_remaining.size < 10:
        print("Not enough remaining edge points for second polynomial fitting.")
        poly2 = None
    else:
        try:
            poly2_coeffs = np.polyfit(pts_y_remaining, pts_x_remaining, 2)
        except np.RankWarning:
            poly2 = None
        else:
            poly2 = np.poly1d(poly2_coeffs)

    # Create an image copy for drawing.
    lane_img = orig_img.copy()

    # Generate a series of y-values over the ROI for drawing.
    y_min = int(np.min(pts_y))
    y_max = int(np.max(pts_y))
    y_vals = np.linspace(y_min, y_max, 100).astype(np.int32)

    # Draw the first curve in green.
    x_vals1 = poly1(y_vals).astype(np.int32)
    pts_curve1 = np.vstack((x_vals1, y_vals)).T.reshape((-1, 1, 2))
    cv2.polylines(lane_img, [pts_curve1], isClosed=False, color=(0, 255, 0), thickness=2)

    # If a second curve was detected, draw it in red.
    if poly2 is not None:
        x_vals2 = poly2(y_vals).astype(np.int32)
        pts_curve2 = np.vstack((x_vals2, y_vals)).T.reshape((-1, 1, 2))
        cv2.polylines(lane_img, [pts_curve2], isClosed=False, color=(0, 255, 0), thickness=2)
    else:
        print("Second lane boundary could not be reliably detected.")

    return lane_img


def preprocess_image(image, new_width=None, new_height=None):
    """
    Convert the image to HSV, boost saturation, and create a mask that isolates red regions.
    Red in HSV appears at the low and high ends of the hue scale.
    
    Returns:
      mask: A binary mask where red areas are white and other regions are black.
    """
    gray = convert_to_grayscale(image)
    clahe = my_CLAHE(gray, clipLimit=2.0, tileGridSize=(8, 8))
    if new_width is not None and new_height is not None:
        h, w = gray.shape
        resized = np.zeros((new_height, new_width), dtype=np.uint8)
        for i in range(new_height):
            for j in range(new_width):
                orig_x = int(i * h / new_height)
                orig_y = int(j * w / new_width)
                resized[i, j] = gray[orig_x, orig_y]
        gray = resized
    enhanced_gray = enhance_contrast(clahe)
    # plt.figure(figsize=(6,6))
    # plt.imshow(enhanced_gray, cmap='gray')
    # plt.title("Grayscale Image")
    # plt.axis("off")
    # plt.show()
    return gray
    # return mask
    # return h

def main():
    if len(sys.argv) < 4:
        print("Usage:")
        print("  For Task 1: python main.py 1 <input_img_dir> <output_img_dir>")
        print("  For Task 2: python main.py 2 <input_img_dir> <output_csv>")
        sys.exit(1)
    
    task = sys.argv[1]
    input_dir = sys.argv[2]
    output_target = sys.argv[3]

    if task == "1":
        # Task 1: Process each image and save the output image.
        if not os.path.exists(output_target):
            os.makedirs(output_target)
        for filename in os.listdir(input_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                input_path = os.path.join(input_dir, filename)
                output_path = os.path.join(output_target, filename)
                process_image(input_path, output_path)
        print("Task 1 completed. Processed images are saved in:", output_target)
        
    elif task == "2":
        # Task 2: Process images and generate CSV file.
        process_images_for_task2(input_dir, output_target)
        print("Task 2 completed. Results saved to:", output_target)
    else:
        print("Invalid task specified. Use '1' for Task 1 or '2' for Task 2.")
        sys.exit(1)

def compute_intersection(line1, line2):
    """
    Compute the intersection point of two lines given in (rho, theta) form.
    Returns (x, y) if the intersection exists, else None.
    """
    rho1, theta1 = line1
    rho2, theta2 = line2

    # Convert (rho, theta) to normal line equation: Ax + By = C
    A1, B1 = np.cos(theta1), np.sin(theta1)
    A2, B2 = np.cos(theta2), np.sin(theta2)

    # Solve for intersection
    determinant = A1 * B2 - A2 * B1
    if np.abs(determinant) < 1e-10:  # Parallel lines
        return None

    x = (B2 * rho1 - B1 * rho2) / determinant
    y = (A1 * rho2 - A2 * rho1) / determinant

    return (x, y)

def compute_line_fit_quality(lines):
    """
    Computes the intersection-based line fit measure:
    1. Finds intersections between detected lines.
    2. Computes the centroid of the intersection points.
    3. Computes the sum of distances of all intersection points from the centroid.
    Returns the quantitative measure.
    """
    intersection_points = []

    # Compute all intersections
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            pt = compute_intersection(lines[i], lines[j])
            if pt is not None:
                intersection_points.append(pt)

    if len(intersection_points) < 2:
        return 0  # No valid intersections to analyze

    intersection_points = np.array(intersection_points)

    # Compute centroid
    centroid = np.mean(intersection_points, axis=0)

    # Compute sum of distances from centroid
    distances = np.linalg.norm(intersection_points - centroid, axis=1)
    fit_quality = np.sum(distances)

    return fit_quality

def process_images_for_task2(input_dir, output_csv):
    """
    Reads images from the input directory, detects lane lines using Hough Transform,
    and computes the intersection-based line fit measure. Saves results to a CSV file.
    """
    results = []
    
    for filename in os.listdir(input_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            image_path = os.path.join(input_dir, filename)

            img = cv2.imread(image_path)
            if img is None:
                print(f"Skipping {filename}: Could not load image.")
                continue
            track_mask = color_segmentation_lab(img)
            # plt.figure(figsize=(6,6))
            # plt.imshow(track_mask, cmap='gray')
            # plt.title("Track Segmentation Mask")
            # plt.axis("off")
            # plt.show()
            mask_resized = cv2.resize(track_mask, (500, 500))
            edges = canny_edge_detection_grasstype(mask_resized)
            edges[:int(0.09 * edges.shape[0]), :] = 0
        orig_resized = cv2.resize(img, (500, 500))
        lane_boundaries,detected_lines= detect_lane_boundaries_grasstype(orig_resized, edges, vote_threshold=53, bin_size=8, best_k=2, rho_diff_threshold=0)
        # lane_boundaries_rgb = cv2.cvtColor(lane_boundaries, cv2.COLOR_BGR2RGB)
        # plt.figure(figsize=(6,6))
        # plt.imshow(lane_boundaries_rgb)
        # plt.title("Lane Boundary Detection (" + DETECTION_MODE.capitalize() + ")")
        # plt.axis("off")
        # plt.show()
        if detected_lines is None:
                results.append([filename, 0])  
                continue

        lines = [(line[0], line[1]) for line in detected_lines]

        # Compute line fit quality
        fit_quality = compute_line_fit_quality(lines)

        # Save result
        results.append([filename, fit_quality])

    # Write results to CSV
    with open(output_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Image File", "Line Fit Measure"])
        writer.writerows(results)

    print(f"Task 2 results saved to {output_csv}")





def my_bilateral_filter(img, d, sigmaColor=80, sigmaSpace=30):
    """
    Apply a bilateral filter to an image without using OpenCV's built-in function.
    
    Parameters:
      img: Input image (grayscale or color) as a NumPy array (dtype=uint8).
      d: Diameter of pixel neighborhood. Must be odd.
      sigmaColor: Filter sigma in the color space (intensity difference).
      sigmaSpace: Filter sigma in the coordinate space (spatial distance).
      
    Returns:
      filtered: The filtered image (same shape and dtype as input).
    """
    # Ensure the diameter is odd.
    if d % 2 == 0:
        d += 1
    pad = d // 2
    
    # Convert image to float for processing.
    img_float = img.astype(np.float32)
    
    # Precompute the spatial kernel (Gaussian function of distance).
    spatial_kernel = np.zeros((d, d), dtype=np.float32)
    for i in range(-pad, pad+1):
        for j in range(-pad, pad+1):
            spatial_kernel[i+pad, j+pad] = np.exp(-(i**2 + j**2) / (2 * sigmaSpace**2))
    
    # Prepare output image.
    filtered = np.zeros_like(img_float)
    
    # Process grayscale image.
    if len(img.shape) == 2:
        # Loop over each pixel (ignoring border)
        for y in range(pad, img.shape[0]-pad):
            for x in range(pad, img.shape[1]-pad):
                center_val = img_float[y, x]
                # Extract neighborhood.
                window = img_float[y-pad:y+pad+1, x-pad:x+pad+1]
                # Compute intensity (color) weight.
                intensity_kernel = np.exp(-((window - center_val) ** 2) / (2 * sigmaColor**2))
                # Combined weight.
                weights = spatial_kernel * intensity_kernel
                # Weighted average.
                filtered[y, x] = np.sum(weights * window) / np.sum(weights)
    else:
        # Process color image: apply bilateral filter on each channel.
        for y in range(pad, img.shape[0]-pad):
            for x in range(pad, img.shape[1]-pad):
                for c in range(img.shape[2]):
                    center_val = img_float[y, x, c]
                    window = img_float[y-pad:y+pad+1, x-pad:x+pad+1, c]
                    intensity_kernel = np.exp(-((window - center_val) ** 2) / (2 * sigmaColor**2))
                    weights = spatial_kernel * intensity_kernel
                    filtered[y, x, c] = np.sum(weights * window) / np.sum(weights)
    
    # Clip and convert back to uint8.
    filtered = np.clip(filtered, 0, 255).astype(np.uint8)
    return filtered

def is_green_dominant(image):
    """
    Determine if an image is green-dominant by comparing the mean values of the green and red channels.
    This function assumes the image is in BGR format.
    
    Returns:
      True if mean(Green) > mean(Red); False otherwise.
    """
    # Split the channels; OpenCV loads images in BGR order.
    B, G, R = cv2.split(image)
    mean_green = np.mean(G)
    mean_red = np.mean(R)
    # print("Mean Green:", mean_green, "Mean Red:", mean_red)
    return mean_green > mean_red

def enhance_contrast(image):
    """
    Enhance contrast by normalizing image intensities to the range 0-255.
    """
    img = image.astype(np.float32)
    min_val = img.min()
    max_val = img.max()
    enhanced = (img - min_val) / (max_val - min_val + 1e-8) * 255
    return enhanced.astype(np.uint8)

def convert_to_grayscale(image):
    """
    Convert a BGR image to grayscale using manual weighted summation.
    """
    if len(image.shape) == 3:
        gray = 0.299 * image[:, :, 2] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 0]
        return gray.astype(np.uint8)
    else:
        return image

def gaussian_kernel(size, sigma):
    """
    Create a 2D Gaussian kernel.
    """
    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    s = 2 * sigma * sigma
    sum_val = 0.0
    for x in range(size):
        for y in range(size):
            dx = x - center
            dy = y - center
            kernel[x, y] = np.exp(-(dx * dx + dy * dy) / s)
            sum_val += kernel[x, y]
    # print("Kernel created")
    return kernel / sum_val

def convolve(image, kernel):
    """
    Convolve a 2D image with a kernel (with zero-padding).
    """
    iH, iW = image.shape
    kH, kW = kernel.shape
    pad_h = kH // 2
    pad_w = kW // 2
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)
    output = np.zeros_like(image)
    for i in range(iH):
        for j in range(iW):
            region = padded[i:i+kH, j:j+kW]
            output[i, j] = np.sum(region * kernel)
    return output

def sobel_filters(img):
    """
    Apply Sobel filters manually to compute the gradient magnitude and direction.
    Assumes `img` is a single-channel (grayscale) image.

    Parameters:
    - img: np.ndarray, grayscale image.

    Returns:
    - G: np.ndarray, gradient magnitude (edge intensity).
    - theta: np.ndarray, gradient direction (angle in radians).
    """

    # Define Sobel Kernels
    sobel_x = np.array([[-1, 0, 1], 
                         [-2, 0, 2], 
                         [-1, 0, 1]], dtype=np.float64)

    sobel_y = np.array([[-1, -2, -1], 
                         [ 0,  0,  0], 
                         [ 1,  2,  1]], dtype=np.float64)

    # Get image dimensions
    height, width = img.shape

    # Create empty arrays for gradients
    Ix = np.zeros_like(img, dtype=np.float64)
    Iy = np.zeros_like(img, dtype=np.float64)

    # Apply Sobel filter manually (ignoring 1-pixel border)
    for i in range(1, height - 1):
        for j in range(1, width - 1):
            # Extract 3x3 region
            region = img[i-1:i+2, j-1:j+2]
            
            # Compute gradients in X and Y directions
            Ix[i, j] = np.sum(region * sobel_x)
            Iy[i, j] = np.sum(region * sobel_y)

    # Compute gradient magnitude
    G = np.hypot(Ix, Iy)

    # Normalize G to range [0, 255]
    if G.max() != 0:
        G = (G / G.max()) * 255
    else:
        G = G * 255

    # Compute gradient direction (in radians)
    theta = np.arctan2(Iy, Ix)

    return G.astype(np.uint8), theta

def non_max_suppression(G, theta):
    """
    Apply non-maximum suppression to thin edges.
    """
    M, N = G.shape
    Z = np.zeros((M, N), dtype=np.int32)
    angle = theta * 180.0 / np.pi
    angle[angle < 0] += 180

    for i in range(1, M - 1):
        for j in range(1, N - 1):
            try:
                q = 255
                r = 255
                if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                    q = G[i, j + 1]
                    r = G[i, j - 1]
                elif 22.5 <= angle[i, j] < 67.5:
                    q = G[i + 1, j - 1]
                    r = G[i - 1, j + 1]
                elif 67.5 <= angle[i, j] < 112.5:
                    q = G[i + 1, j]
                    r = G[i - 1, j]
                elif 112.5 <= angle[i, j] < 157.5:
                    q = G[i - 1, j - 1]
                    r = G[i + 1, j + 1]

                if (G[i, j] >= q) and (G[i, j] >= r):
                    Z[i, j] = G[i, j]
                else:
                    Z[i, j] = 0
            except IndexError:
                pass
    return Z

def double_threshold(img, lowThresholdRatio, highThresholdRatio):
    """
    Apply double threshold to classify strong, weak, and non-relevant pixels.
    """
    max_pixel = img.max()
    highThreshold = max_pixel *lowThresholdRatio
    lowThreshold = max_pixel * highThresholdRatio
    M, N = img.shape
    res = np.zeros((M, N), dtype=np.int32)
    strong = 230
    weak = 80

    for i in range(M):
        for j in range(N):
            pixel = img[i, j]
            if pixel >= highThreshold:
                res[i, j] = strong
            elif pixel >= lowThreshold:
                res[i, j] = weak
            else:
                res[i, j] = 0
    return (res, weak, strong)

def hysteresis(img, weak, strong):
    """
    Track edges by hysteresis: convert weak edges connected to strong ones.
    """
    M, N = img.shape
    for i in range(1, M - 1):
        for j in range(1, N - 1):                                               
            if img[i, j] == weak:
                if ((img[i + 1, j - 1] == strong) or (img[i + 1, j] == strong) or (img[i + 1, j + 1] == strong)
                    or (img[i, j - 1] == strong) or (img[i, j + 1] == strong)
                    or (img[i - 1, j - 1] == strong) or (img[i - 1, j] == strong) or (img[i - 1, j + 1] == strong)):
                    img[i, j] = strong
                else:
                    img[i, j] = 0
    return img

def normalize_line(rho, theta):
    """
    Normalize a line (rho, theta) such that rho is non-negative and theta is in [0, 180) degrees.
    
    If rho is negative, we convert (rho, theta) to (-rho, theta + 180°).
    Theta is assumed to be in degrees.
    """
    if rho < 0:
        rho = -rho
        theta += 180
    theta = theta % 180  # Ensure theta is in [0, 180)
    return rho, theta

def remove_lines_by_angle(lines, remove_lower, remove_upper):

    filtered_lines = []
    for (rho, theta, votes) in lines:
        angle_deg = np.rad2deg(theta)
        # If the angle falls within the undesired range, skip it.
        if remove_lower <= angle_deg <= remove_upper:
            continue
        filtered_lines.append((rho, theta, votes))
    return filtered_lines

def remove_close_rho_lines(lines, rho_diff_threshold=10):
    """
    Remove lines that are too close in rho. 
    lines: list of (rho, theta, votes)
    rho_diff_threshold: minimum difference in rho to consider lines distinct.
    
    Returns:
      A new list of lines where no two lines have |rho1 - rho2| < rho_diff_threshold.
      We keep the lines with the highest votes first.
    """
    # Sort lines by vote count in descending order, so we keep the strongest lines first.
    lines_sorted = sorted(lines, key=lambda x: x[2], reverse=True)
    final_lines = []
    for (rho_val, theta_val, votes) in lines_sorted:
        # Check if this line is sufficiently distinct from all lines in final_lines
        if all(abs(rho_val - fl[0]) > rho_diff_threshold for fl in final_lines):
            final_lines.append((rho_val, theta_val, votes))
    return final_lines

def my_split(image):
    """
    Splits a multi-channel image into its separate channels.
    Equivalent to cv2.split.
    """
    # Assuming image has shape (height, width, channels)
    channels = [image[:, :, i] for i in range(image.shape[2])]
    return channels

def my_merge(channels):
    """
    Merges a list of channels into a multi-channel image.
    Equivalent to cv2.merge.
    """
    return np.stack(channels, axis=-1)

def my_CLAHE(img, clipLimit=2.0, tileGridSize=(8, 8)):
    """
    A simplified implementation of CLAHE for a single-channel image.
    Divides the image into tiles, applies histogram equalization with clipping,
    and then recombines the tiles.
    
    Parameters:
      img: 2D numpy array (grayscale image) with values in 0-255.
      clipLimit: Contrast clip limit.
      tileGridSize: Number of tiles along (rows, columns).
    
    Returns:
      The CLAHE-processed image as a uint8 numpy array.
    """
    h, w = img.shape
    n_rows, n_cols = tileGridSize
    tile_h = h // n_rows
    tile_w = w // n_cols
    output = np.zeros_like(img, dtype=np.float32)
    
    for i in range(n_rows):
        for j in range(n_cols):
            y0 = i * tile_h
            x0 = j * tile_w
            y1 = (i + 1) * tile_h if i < n_rows - 1 else h
            x1 = (j + 1) * tile_w if j < n_cols - 1 else w
            tile = img[y0:y1, x0:x1]
            # Compute histogram
            hist, bins = np.histogram(tile.flatten(), 256, [0,256])
            # Compute clip limit value: here we use clipLimit * (average histogram count)
            avg = hist.mean()
            clip_val = clipLimit * avg
            # Clip histogram and compute excess
            excess = np.sum(np.maximum(hist - clip_val, 0))
            hist = np.minimum(hist, clip_val)
            # Redistribute excess evenly
            hist = hist + excess / 256.0
            cdf = hist.cumsum()
            cdf_normalized = cdf * 255 / cdf[-1]
            # Map the tile pixels using interpolation
            tile_eq = np.interp(tile.flatten(), bins[:-1], cdf_normalized).reshape(tile.shape)
            output[y0:y1, x0:x1] = tile_eq
    return output.astype(np.uint8)

def my_bgr_to_hsv(bgr):
    """
    Convert a BGR image (uint8) to HSV.
    
    Returns an HSV image with:
      H in [0, 180], S in [0, 255], V in [0, 255]
    """
    # Normalize BGR to [0,1]
    bgr = bgr.astype(np.float32) / 255.0
    # Split channels
    B = bgr[..., 0]
    G = bgr[..., 1]
    R = bgr[..., 2]
    
    # Compute max and min per pixel
    max_val = np.maximum(np.maximum(R, G), B)
    min_val = np.minimum(np.minimum(R, G), B)
    delta = max_val - min_val
    
    # Value is the max of R, G, B.
    V = max_val
    
    # Saturation: if max is 0, then S=0, else delta/max.
    S = np.where(max_val == 0, 0, delta / max_val)
    
    # Hue calculation
    H = np.zeros_like(max_val)
    # Only compute for pixels where delta != 0
    mask = delta != 0
    # If red is max:
    mask_r = (R == max_val) & mask
    H[mask_r] = ((G[mask_r] - B[mask_r]) / delta[mask_r]) % 6
    # If green is max:
    mask_g = (G == max_val) & mask
    H[mask_g] = ((B[mask_g] - R[mask_g]) / delta[mask_g]) + 2
    # If blue is max:
    mask_b = (B == max_val) & mask
    H[mask_b] = ((R[mask_b] - G[mask_b]) / delta[mask_b]) + 4
    H = H * 60  # Convert to degrees
    H = np.where(H < 0, H + 360, H)
    # OpenCV uses H in [0,180]
    H = H / 2.0
    
    # Scale S and V to [0,255]
    hsv = np.stack([H, S*255, V*255], axis=-1).astype(np.uint8)
    return hsv

def my_lab_to_bgr(lab):
    """
    Convert a LAB image to BGR.
    This simplified implementation assumes the LAB image is in the following scale:
      L in [0, 100], a in [-128, 127], b in [-128, 127].
    (If your LAB is scaled differently, you'll need to adjust accordingly.)
    """
    lab = lab.astype(np.float32)
    L = lab[..., 0]
    A = lab[..., 1]
    B = lab[..., 2]
    
    # Convert L from [0,100] to fY:
    fy = (L + 16) / 116.0
    fx = A / 500.0 + fy
    fz = fy - B / 200.0
    
    # Constants for D65 white point
    Xn, Yn, Zn = 95.047, 100.0, 108.883
    delta = 6/29.0
    
    def f_inv(t):
        return np.where(t > delta, t**3, 3 * (delta**2) * (t - 4/29.0))
    
    X = Xn * f_inv(fx)
    Y = Yn * f_inv(fy)
    Z = Zn * f_inv(fz)
    
    # Convert XYZ to linear RGB using the inverse transformation matrix (D65)
    M = np.array([[ 3.2406, -1.5372, -0.4986],
                  [-0.9689,  1.8758,  0.0415],
                  [ 0.0557, -0.2040,  1.0570]])
    # Reshape for matrix multiplication.
    shape = X.shape
    XYZ = np.stack([X.flatten(), Y.flatten(), Z.flatten()], axis=1)
    rgb_linear = np.dot(XYZ, M.T)
    
    # Apply gamma correction to get sRGB.
    def gamma_correct(c):
        return np.where(c > 0.0031308, 1.055*(c**(1/2.4)) - 0.055, 12.92*c)
    
    rgb = gamma_correct(rgb_linear)
    rgb = np.clip(rgb, 0, 1)
    rgb = (rgb * 255).reshape((shape[0], shape[1], 3)).astype(np.uint8)
    
    # OpenCV uses BGR order.
    bgr = rgb[..., ::-1]
    return bgr

def my_hsv_to_bgr(hsv):
    """
    Convert an HSV image (with H in [0,180]) to BGR.
    """
    hsv = hsv.astype(np.float32)
    H = hsv[..., 0] * 2.0           # Scale H to [0,360]
    S = hsv[..., 1] / 255.0
    V = hsv[..., 2] / 255.0

    C = S * V
    X = C * (1 - np.abs((H / 60.0) % 2 - 1))
    m = V - C

    R = np.zeros_like(H)
    G = np.zeros_like(H)
    B = np.zeros_like(H)

    # Conditions for different hue ranges.
    cond0 = (H < 60)
    cond1 = (H >= 60) & (H < 120)
    cond2 = (H >= 120) & (H < 180)
    cond3 = (H >= 180) & (H < 240)
    cond4 = (H >= 240) & (H < 300)
    cond5 = (H >= 300)

    R[cond0] = C[cond0]
    G[cond0] = X[cond0]
    B[cond0] = 0

    R[cond1] = X[cond1]
    G[cond1] = C[cond1]
    B[cond1] = 0

    R[cond2] = 0
    G[cond2] = C[cond2]
    B[cond2] = X[cond2]

    R[cond3] = 0
    G[cond3] = X[cond3]
    B[cond3] = C[cond3]

    R[cond4] = X[cond4]
    G[cond4] = 0
    B[cond4] = C[cond4]

    R[cond5] = C[cond5]
    G[cond5] = 0
    B[cond5] = X[cond5]

    R = (R + m) * 255
    G = (G + m) * 255
    B = (B + m) * 255

    bgr = np.stack([B, G, R], axis=-1)
    return bgr.astype(np.uint8)

def my_bgr_to_lab(bgr):
    """
    Convert a BGR image (uint8) to LAB color space using a simplified sRGB to LAB conversion.
    """
    # Convert BGR to RGB
    rgb = bgr[..., ::-1].astype(np.float32) / 255.0

    # Convert sRGB to linear RGB
    mask = rgb > 0.04045
    rgb_linear = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)

    # Convert linear RGB to XYZ (using D65 white point)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    shape = rgb_linear.shape
    rgb_linear = rgb_linear.reshape(-1, 3)
    xyz = np.dot(rgb_linear, M.T)
    xyz = xyz.reshape(shape)
    # Normalize for D65 white point
    Xn, Yn, Zn = 0.95047, 1.0, 1.08883
    X = xyz[..., 0] / Xn
    Y = xyz[..., 1] / Yn
    Z = xyz[..., 2] / Zn

    # Helper function for LAB conversion
    epsilon = 0.008856
    kappa = 903.3
    def f(t):
        return np.where(t > epsilon, np.cbrt(t), (kappa * t + 16) / 116)
    
    fX = f(X)
    fY = f(Y)
    fZ = f(Z)
    
    L = (116 * fY) - 16
    a = 500 * (fX - fY)
    b = 200 * (fY - fZ)
    
    L = (L / 100.0) * 255
    a = a + 128
    b = b + 128
    lab_scaled = np.stack([L, a, b], axis=-1)
    return lab_scaled.astype(np.uint8)

def bgr_to_rgb(bgr):
    """
    Convert a BGR image to RGB.
    This is achieved by simply reversing the order of the color channels.
    """
    return bgr[..., ::-1]

def my_inRange(img, lower, upper):
    """
    A simple custom inRange function. Returns a binary mask where 255 indicates
    that all channel values of img are within the corresponding bounds.
    Assumes img, lower, and upper have the same number of channels.
    """
    mask = np.ones(img.shape[:2], dtype=bool)
    for i in range(img.shape[2]):
        mask = mask & (img[..., i] >= lower[i]) & (img[..., i] <= upper[i])
    return (mask.astype(np.uint8) * 255)

if __name__ == "__main__":
    main()
