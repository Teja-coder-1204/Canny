"""
Wire Length & Thickness Measurement
------------------------------------
Given an image containing a thin wire/curve (drawn on a plain background),
this script computes:
  1. True length of the wire (if straightened out)
  2. Average and max thickness of the wire
  3. Bounding box (width/height) as a bonus reference

Requires: opencv-python, numpy, scikit-image
    pip install opencv-python numpy scikit-image
"""


import cv2
import numpy as np
from skimage.morphology import skeletonize


def get_wire_mask(image_path, invert=True, thresh_val=127):
    """Load image and threshold to get a binary mask of the wire."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, mask = cv2.threshold(img, thresh_val, 255, flag)
    return img, mask


def get_skeleton_points(mask):
    """Skeletonize the mask down to a 1px-wide centerline."""
    skeleton = skeletonize(mask > 0)
    ys, xs = np.where(skeleton)
    return skeleton, list(zip(xs.tolist(), ys.tolist()))


def order_skeleton_path(points):
    """
    Walk the skeleton from one endpoint to the other, returning points
    in order along the wire. Works for a single open curve with no
    branches or loops.
    """
    pts_set = set(points)

    def neighbors(p):
        x, y = p
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                q = (x + dx, y + dy)
                if q in pts_set:
                    yield q

    endpoints = [p for p in points if sum(1 for _ in neighbors(p)) == 1]

    if len(endpoints) == 0:
        raise ValueError("No endpoints found — the wire may be a closed loop.")
    if len(endpoints) > 2:
        print(f"Warning: {len(endpoints)} endpoints found — wire may have "
              f"branches. Using the first two; results may be inaccurate.")

    start = endpoints[0]
    visited = {start}
    path = [start]
    current = start

    while True:
        nbrs = [n for n in neighbors(current) if n not in visited]
        if not nbrs:
            break
        nxt = nbrs[0]
        visited.add(nxt)
        path.append(nxt)
        current = nxt

    if len(path) < len(points):
        print(f"Warning: path covered {len(path)} of {len(points)} skeleton "
              f"points — some points may be on a disconnected branch.")

    return path


def compute_curve_length(path):
    """Sum euclidean distances between consecutive ordered path points."""
    length = 0.0
    for i in range(1, len(path)):
        x1, y1 = path[i - 1]
        x2, y2 = path[i]
        length += ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
    return length


def compute_thickness(mask, path):
    """
    Use a distance transform on the mask to estimate wire thickness
    at every point along the skeleton path, then report avg/max.
    Thickness = 2 * distance to nearest background pixel.
    """
    dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)

    thicknesses = []
    for x, y in path:
        d = dist_transform[y, x]
        thicknesses.append(d * 2)

    thicknesses = np.array(thicknesses)
    return {
        "avg_thickness": thicknesses.mean(),
        "max_thickness": thicknesses.max(),
        "min_thickness": thicknesses.min(),
    }


def measure_wire(image_path, invert=True, thresh_val=127, save_overlay=None):
    """Main entry point: returns a dict with all measurements."""
    img, mask = get_wire_mask(image_path, invert=invert, thresh_val=thresh_val)

    # Bounding box (bonus reference)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No contour found in image.")
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))

    # Skeleton + ordered path
    skeleton, points = get_skeleton_points(mask)
    if len(points) < 2:
        raise ValueError("Skeleton too small to measure.")
    path = order_skeleton_path(points)

    # Length + thickness
    length = compute_curve_length(path)
    thickness = compute_thickness(mask, path)

    results = {
        "bounding_box_width": w,
        "bounding_box_height": h,
        "wire_length": length,
        "avg_thickness": thickness["avg_thickness"],
        "max_thickness": thickness["max_thickness"],
        "min_thickness": thickness["min_thickness"],
    }

    if save_overlay:
        out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for px, py in points:
            out[py, px] = (255, 0, 0)  # blue skeleton
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 1)
        cv2.imwrite(save_overlay, out)

    return results


if __name__ == "__main__":
    IMAGE_PATH = r"D:\Pictures\Saved Pictures\contour_1.png"

    # results = measure_wire(
    #     IMAGE_PATH,
    #     invert=True,          # True if wire is dark on light background
    #     thresh_val=127,
    #     save_overlay="wire_overlay.png"
    # )
    #
    # print("Bounding box : {} x {} (w x h)".format(
    #     results["bounding_box_width"], results["bounding_box_height"]))
    # print("Wire length  : {:.2f} px".format(results["wire_length"]))
    # print("Avg thickness: {:.2f} px".format(results["avg_thickness"]))
    # print("Max thickness: {:.2f} px".format(results["max_thickness"]))
    # print("Min thickness: {:.2f} px".format(results["min_thickness"]))


    # Read image
    img = cv2.imread(IMAGE_PATH)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Canny edge detection
    edges = cv2.Canny(gray, 50, 150)

    cv2.imshow('im', edges)
    cv2.waitKey()
    cv2.destroyAllWindows()

    # Find contours
    # contours, hierarchy = cv2.findContours(edges, cv2.RETR_EXTERNAL,  cv2.CHAIN_APPROX_NONE)
    #
    # # combine every point from every contour
    # all_points = np.vstack(contours)
    # x, y, w, h = cv2.boundingRect(all_points)
    # print(f'Combined bounding box: width={w}, height={h}')
    #
    # out = img.copy()
    # cv2.rectangle(out, (x, y), (x+w, y+h), (0, 255, 0), 1)
    # cv2.imwrite('canny_combined_box.png', out)

    # Bridge fragmented edges before finding contours
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    largest = max(contours, key=cv2.contourArea)  # ignore noise specks
    x, y, w, h = cv2.boundingRect(largest)

    print(f"Width: {w}, Height: {h}")
