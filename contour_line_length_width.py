"""
Pipeline:
1. Select ROI on the image (cv2.selectROI)
2. Gaussian blur
3. Otsu threshold (THRESH_BINARY + THRESH_OTSU)
4. Canny edge detection
5. Find external contours (RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)
6. Merge all contour points, fit a single straight line through them,
   then measure LENGTH (along the line) and WIDTH/THICKNESS (perpendicular spread)
"""

import cv2
import numpy as np

# ---------- CONFIG ----------
IMAGE_PATH = "input.jpg"          # <-- change to your image path
GAUSSIAN_KSIZE = (5, 5)
CANNY_LOW, CANNY_HIGH = 50, 150
# -----------------------------

def main():
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {IMAGE_PATH}")

    # 1. Select ROI
    x, y, w, h = cv2.selectROI("Select ROI", img, showCrosshair=True)
    cv2.destroyWindow("Select ROI")
    if w == 0 or h == 0:
        raise ValueError("Empty ROI selected.")
    roi = img[y:y + h, x:x + w].copy()

    # 2. Gaussian blur
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, GAUSSIAN_KSIZE, 0)

    # 3. Otsu threshold
    _, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 4. Canny edge detection
    edges = cv2.Canny(thresh, CANNY_LOW, CANNY_HIGH)

    # 5. Find external contours
    contours, _ = cv2.findContours(
        edges.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        raise ValueError("No contours found. Try adjusting blur/canny thresholds.")

    # ---- 6. Merge all contour points into one array ----
    all_points = np.vstack(contours).reshape(-1, 2).astype(np.float32)

    # Fit a single straight line through all merged points
    # line = [vx, vy, x0, y0]  -> direction vector (vx,vy) and a point on the line
    line = cv2.fitLine(all_points, cv2.DIST_L2, 0, 0.01, 0.01)
    vx, vy, x0, y0 = line.flatten()
    direction = np.array([vx, vy], dtype=np.float32)
    direction /= np.linalg.norm(direction)          # unit vector along the line
    normal = np.array([-direction[1], direction[0]], dtype=np.float32)  # perpendicular unit vector

    point_on_line = np.array([x0, y0], dtype=np.float32)
    rel = all_points - point_on_line                # vectors from line point to each contour point

    # Project onto direction -> gives position along the line (length)
    proj_along = rel @ direction
    length = proj_along.max() - proj_along.min()

    # Project onto normal -> gives spread across the line (width/thickness)
    proj_perp = rel @ normal
    width = proj_perp.max() - proj_perp.min()

    print(f"Length (along fitted line): {length:.2f} px")
    print(f"Width / Thickness (perpendicular spread): {width:.2f} px")

    # ---- Visualization on the ORIGINAL image ----
    # All measurements above were computed in ROI-local coordinates.
    # To draw on the original image, offset every point/contour by the ROI's (x, y).
    offset = np.array([x, y], dtype=np.float32)

    vis = img.copy()  # <-- draw on the full original image, not the ROI crop

    # Shift contours into original-image coordinates before drawing
    shifted_contours = [c + np.array([x, y]) for c in contours]
    cv2.drawContours(vis, shifted_contours, -1, (0, 255, 0), 1)

    # Draw the fitted line across the full extent (using proj_along min/max), shifted to original coords
    p1 = point_on_line + direction * proj_along.min() + offset
    p2 = point_on_line + direction * proj_along.max() + offset
    cv2.line(vis, tuple(p1.astype(int)), tuple(p2.astype(int)), (0, 0, 255), 2)

    # Optional: minAreaRect as a cross-check (gives (w,h) directly, oriented box)
    rect = cv2.minAreaRect(all_points)
    box = cv2.boxPoints(rect) + offset          # shift box corners to original coords
    box = box.astype(int)
    cv2.drawContours(vis, [box], 0, (255, 0, 0), 1)
    (rw, rh) = rect[1]
    print(f"[Cross-check via minAreaRect] size: {max(rw, rh):.2f} x {min(rw, rh):.2f} px")

    # Optional: outline the ROI itself on the original image for reference
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 1)

    cv2.imshow("Threshold", thresh)
    cv2.imshow("Edges", edges)
    cv2.imshow("Result on Original (line=red, minAreaRect=blue, ROI=yellow)", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
