import cv2
import numpy as np
from pathlib import Path
import os
import glob
from collections import deque


def calibrate():
    Root=Path(__file__).parent.parent
    calib_path=Root/"calib_path"
    input=Root/"input"
    output=Root/"detection"

    image_file = glob.glob("input/s25/*.jpg")

    for image in image_file:
        img=cv2.imread(image)
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        binary, threshold, hist, hist_smooth, peaks = (icvBinarizationHistogramBased(gray))
        dilated = morphological_dilation(binary)
        contours, hierarchy = contour_detection(dilated)
        contour_img = cv2.cvtColor(dilated, cv2.COLOR_GRAY2BGR)
        quadrilaterals = polygon_approximation(contours,hierarchy)
        valid_quads = shape_validation(quadrilaterals)
        matched_quads, shared_corners, neighbors = (findQuadNeighbors(valid_quads, dilations=1))
        groups = findConnectedQuads(matched_quads, neighbors)
        
        corners = extract_ordered_corners(positions,ordered_quads,pattern_size=(8, 6))



        cv2.drawContours(
            contour_img,
            contours,
            -1,
            (0, 255, 0),
            2
                )
        
        polygon_img = img.copy()
        for quad in quadrilaterals:
            cv2.drawContours(
                polygon_img, [quad], -1, (0, 255, 0), 2
            )
           # Draw four vertices
            for point in quad:
                x, y = point.ravel()
                cv2.circle(
                    polygon_img, (x, y), 5, (0, 0, 255), -1
                )

        shape=img.copy()
        for quads in valid_quads:
            cv2.drawContours(
                shape, [quads], -1, (0, 255, 0), 2
            )
            # Draw four vertices
            for x, y in quads.reshape(-1, 2):
                cv2.circle(
                    shape, (x, y), 5, (0, 0, 255), -1
                )

        matched_img = img.copy()
        # Draw matched quadrilaterals
        for quad in matched_quads:
            quad = np.round(quad).astype(np.int32)
            cv2.drawContours(
                matched_img, [quad], -1, (0, 255, 0), 2
            )
        # Draw shared corners
        for x, y in shared_corners:
            cv2.circle(
                matched_img,
                (round(float(x)), round(float(y))),
                5,
                (0, 0, 255),
                -1
            )

        group_img = img.copy()
        colors = [
            (0, 255, 0),
            (255, 0, 0),
            (0, 0, 255),
            (0, 255, 255),
            (255, 0, 255)
        ]
        for group_id, group in enumerate(groups):
            color = colors[group_id % len(colors)]
            for quad_id in group:
                quad = np.round(
                    matched_quads[quad_id]
                ).astype(np.int32)
                cv2.drawContours(
                    group_img, [quad], -1, color, 2
                )
                # Draw vertices
                for x, y in quad.reshape(-1, 2):
                    cv2.circle(
                        group_img,
                        (int(x), int(y)),
                        5, color, -1
                    )
        if groups:
            largest_group = max(groups, key=len)
            # Order connected quadrilaterals
            positions, ordered_quads = orderFoundConnectedQuads(matched_quads,neighbors,largest_group)
            ordered_img = img.copy()
            for quad_id, quad in ordered_quads.items():
                row, col = positions[quad_id]
                # Draw quadrilateral
                quad_int = np.round(quad).astype(np.int32)
                cv2.drawContours(
                    ordered_img,
                    [quad_int],
                    -1,
                    (0, 255, 0),
                    2
                )
                # Calculate quadrilateral centre
                cx, cy = np.mean(quad, axis=0)
                #Display row and column index
                cv2.putText(
                    ordered_img,
                    f"({row},{col})",
                    (int(cx), int(cy)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                ) 

        corner_img = img.copy()
        cv2.drawChessboardCorners(
            corner_img,
            (8, 6),
            corners,
            True
        )  

        name=os.path.basename(image)
        binaryd=os.path.join(output/"1",name)
        dilate=os.path.join(output/"2",name)
        contourss=os.path.join(output/"3",name)
        poly=os.path.join(output/"4",name)
        shape_v=os.path.join(output/"5",name)
        corner_match=os.path.join(output/"6",name)
        groups=os.path.join(output/"7",name)
        order=os.path.join(output/"8",name)
        corner=os.path.join(output/"9",name)
        cv2.imwrite(binaryd,binary)
        cv2.imwrite(dilate,dilated)
        cv2.imwrite(contourss,contour_img)
        cv2.imwrite(poly,polygon_img)
        cv2.imwrite(shape_v,shape)
        cv2.imwrite(corner_match,matched_img)
        cv2.imwrite(groups,group_img)
        cv2.imwrite(order, ordered_img)
        cv2.imwrite(corner,corner_img)
        





def icvBinarizationHistogramBased(gray):

    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Input must be an 8-bit grayscale image")

    total_pixels = gray.size

    # Step 1: Calculate 256-bin intensity histogram
    hist = np.bincount(
        gray.ravel(), minlength=256
    ).astype(np.int64)

    # Step 2: Smooth the histogram
    hist_smooth = np.zeros(256, dtype=np.int64)

    for i in range(256):

        start = max(0, i - 1)
        end = min(255, i + 1)

        hist_smooth[i] = (
            np.sum(hist[start:end + 1])
            // (end - start + 1)
        )

    # Step 3: Calculate histogram gradient
    hist_grad = np.zeros(256, dtype=np.int64)

    prev_grad = 0

    for i in range(1, 255):

        grad = hist_smooth[i - 1] - hist_smooth[i + 1]

        if abs(grad) < 100:
            grad = -100 if prev_grad == 0 else prev_grad

        hist_grad[i] = grad
        prev_grad = grad

    # Step 4: Identify histogram peaks
    peaks = []

    for i in range(254, 2, -1):

        if hist_grad[i - 1] < 0 and hist_grad[i] > 0:

            peak_sum = (
                hist_smooth[i - 1]
                + hist_smooth[i]
                + hist_smooth[i + 1]
            )

            if not (peak_sum < total_pixels // 100 and i < 64):
                peaks.append(i)

        if len(peaks) == 20:
            break

    # Step 5: Calculate threshold
    threshold = 0

    if len(peaks) == 0:

        # Select median-like intensity
        cumulative = np.cumsum(hist)

        threshold = int(
            np.searchsorted(
                cumulative,
                total_pixels // 2,
                side="right"
            )
        )

    elif len(peaks) == 1:

        threshold = peaks[0] // 2

    elif len(peaks) == 2:

        threshold = (peaks[0] + peaks[1]) // 2

    else:

        # Identify bright intensity peak
        accumulated = 0
        bright_limit = 0

        for i in range(255, 0, -1):

            accumulated += hist[i]

            if accumulated > total_pixels // 18:
                bright_limit = i
                break

        bright_peak = peaks[0]
        dark_index = 0

        for n in range(len(peaks) - 1):

            dark_index = n + 1

            if peaks[n] < bright_limit:
                break

            bright_peak = peaks[n]

        # Identify dark intensity peak
        if (
            peaks[dark_index] >= 250
            and dark_index + 1 < len(peaks)
        ):
            dark_index += 1

        max_count = hist[peaks[dark_index]]

        for n in range(dark_index + 1, len(peaks)):

            if hist[peaks[n]] >= max_count:

                max_count = hist[peaks[n]]
                dark_index = n

        dark_peak = peaks[dark_index]

        # Calculate threshold between bright and dark peaks
        threshold = bright_peak - (
            int((bright_peak - dark_peak) / 2)
        )

    # Step 6: Convert grayscale image to binary image
    if threshold > 0:

        binary = np.where(
            gray >= threshold, 255, 0
        ).astype(np.uint8)

    else:
        binary = gray.copy()

    return binary, threshold, hist, hist_smooth, peaks


def morphological_dilation(binary, iterations=1):

    kernel = np.ones((3, 3), dtype=np.uint8)

    dilated = cv2.dilate(
        binary,
        kernel,
        iterations=iterations
    )

    return dilated


def contour_detection(dilated):

    contours, hierarchy = cv2.findContours(
        dilated.copy(),
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE
    )

    return contours, hierarchy

def polygon_approximation(contours, hierarchy):

    quadrilaterals = []

    if hierarchy is None:
        return quadrilaterals

    for contour in contours:

        # Calculate contour perimeter
        perimeter = cv2.arcLength(contour, True)

        # Approximation tolerance
        epsilon = 0.02 * perimeter

        # Ramer-Douglas-Peucker algorithm
        approx = cv2.approxPolyDP(
            contour,
            epsilon,
            True
        )

        # Consider only polygons with 4 vertices
        if len(approx) == 4:

            quadrilaterals.append(approx)

    return quadrilaterals

def shape_validation(quadrilaterals, filter_quads=True):

    valid_quads = []

    for quad in quadrilaterals:

        # Check number of vertices
        if len(quad) != 4:
            continue

        # Convexity check
        if not cv2.isContourConvex(quad):
            continue

        pts = quad.reshape(4, 2).astype(np.float32)

        if filter_quads:

            # Calculate polygon area
            area = abs(cv2.contourArea(quad))

            # Calculate perimeter
            perimeter = cv2.arcLength(quad, True)

            # Calculate diagonals
            d1 = np.linalg.norm(pts[0] - pts[2])
            d2 = np.linalg.norm(pts[1] - pts[3])

            # Calculate adjacent side lengths
            d3 = np.linalg.norm(pts[0] - pts[1])
            d4 = np.linalg.norm(pts[1] - pts[2])

            # Geometric conditions
            if not (
                d3 * 4 > d4 and
                d4 * 4 > d3 and
                d3 * d4 < area * 1.5 and
                area > 25 and
                d1 >= 0.15 * perimeter and
                d2 >= 0.15 * perimeter
            ):
                continue

        valid_quads.append(quad)

    return valid_quads

def findQuadNeighbors(valid_quads, dilations=1):

    num_quads = len(valid_quads)

    if num_quads == 0:
        return [], np.empty((0, 2), dtype=np.float32), []

    quads = np.asarray(
        valid_quads, dtype=np.float32
    ).reshape(-1, 4, 2)

    original_quads = quads.copy()

    # Store neighbouring quadrilateral indices
    neighbors = np.full((num_quads, 4), -1, dtype=int)

    shared_corners = []

    # Calculate minimum squared edge length
    edge_sqr_len = np.zeros(num_quads)

    for i, quad in enumerate(quads):

        edges = quad - np.roll(quad, -1, axis=0)

        edge_lengths = np.linalg.norm(edges, axis=1)

        min_edge = np.min(edge_lengths)

        # Compensate for morphological dilation
        edge_sqr_len[i] = (min_edge + 2 * dilations) ** 2

    def find_nearest(q_idx, c_idx, radius_sqr):

        point = original_quads[q_idx, c_idx]

        min_dist = float("inf")
        closest = None

        for j in range(num_quads):

            # Do not compare vertices of the same square
            if j == q_idx:
                continue

            # Avoid connecting the same squares twice
            if j in neighbors[q_idx]:
                continue

            for k in range(4):

                # Skip already matched vertices
                if neighbors[j, k] != -1:
                    continue

                candidate = original_quads[j, k]

                diff = point - candidate

                dist_sqr = np.dot(diff, diff)

                if (
                    dist_sqr <= radius_sqr
                    and dist_sqr < min_dist
                ):
                    min_dist = dist_sqr
                    closest = (j, k)

        return closest, min_dist

    # Search neighbouring corners
    for i in range(num_quads):

        for c in range(4):

            if neighbors[i, c] != -1:
                continue

            # OpenCV-based search radius
            max_distance = 0.20 * np.sqrt(edge_sqr_len[i])

            radius_sqr = max_distance ** 2
            # radius_sqr = 2.0 * edge_sqr_len[i] + 1

            closest, min_dist = find_nearest(
                i, c, radius_sqr
            )

            if closest is None:
                continue

            j, k = closest

            # Mutual nearest-neighbour verification
            reverse, _ = find_nearest(
                j, k, min_dist + 1
            )

            if reverse != (i, c):
                continue

            # Calculate shared corner
            p1 = original_quads[i, c]
            p2 = original_quads[j, k]

            shared = (p1 + p2) * 0.5

            # Update both quadrilateral vertices
            quads[i, c] = shared
            quads[j, k] = shared

            # Store neighbour relationships
            neighbors[i, c] = j
            neighbors[j, k] = i

            shared_corners.append(shared)

    shared_corners = np.asarray(
        shared_corners, dtype=np.float32
    ).reshape(-1, 2)

    return quads, shared_corners, neighbors

def findConnectedQuads(matched_quads, neighbors):

    num_quads = len(matched_quads)

    # Track already visited quadrilaterals
    visited = np.zeros(num_quads, dtype=bool)

    groups = []

    for i in range(num_quads):

        # Skip already grouped quadrilaterals
        if visited[i]:
            continue

        # Skip isolated quadrilaterals
        if np.all(neighbors[i] == -1):
            continue

        group = []

        # Stack for Depth-First Search
        stack = [i]

        visited[i] = True

        while stack:

            current = stack.pop()

            group.append(current)

            # Visit neighbouring quadrilaterals
            for neighbor in neighbors[current]:

                # Skip invalid neighbours
                if neighbor == -1:
                    continue

                if not visited[neighbor]:

                    visited[neighbor] = True

                    stack.append(neighbor)

        groups.append(group)
    return groups

def orderFoundConnectedQuads(matched_quads, neighbors, group):

    if len(group) == 0:
        return {}, {}

    quads = np.asarray(
        matched_quads, dtype=np.float32
    ).reshape(-1, 4, 2).copy()

    neighbors = np.asarray(neighbors).copy()
    for i in range(len(quads)):

        area = cv2.contourArea(
            quads[i], oriented=True
        )

        if area < 0:

            indices = [0, 3, 2, 1]

            quads[i] = quads[i][indices]

            # Reorder corresponding neighbors as well
            neighbors[i] = neighbors[i][indices]

    group_set = set(group)

    # Select a starting quad with maximum neighbours
    seed = max(
        group,
        key=lambda i: np.count_nonzero(neighbors[i] != -1)
        
    )

    # Grid positions of quadrilaterals
    positions = {seed: (0, 0)}

    # Track ordered quadrilaterals
    ordered = {seed}

    # Diagonal neighbour directions
    directions = [
        (-1, -1),
        (-1,  1),
        ( 1,  1),
        ( 1, -1)
    ]

    queue = deque([seed])

    while queue:

        current = queue.popleft()

        row, col = positions[current]

        for k in range(4):

            neighbor = neighbors[current, k]

            if neighbor == -1:
                continue

            if neighbor not in group_set:
                continue

            dr, dc = directions[k]

            new_position = (row + dr, col + dc)

            if neighbor in ordered:

                if positions[neighbor] != new_position:
                    raise ValueError(
                        "Inconsistent checkerboard connectivity"
                    )

                continue

            # Find shared corner in neighbouring quad
            common = np.where(
                neighbors[neighbor] == current
            )[0]

            if len(common) != 1:
                continue

            common = int(common[0])

            # Shared corner must be diagonally opposite
            expected = (k + 2) % 4

            shift = expected - common

            # Rotate corner and neighbour ordering together
            quads[neighbor] = np.roll(
                quads[neighbor], shift, axis=0
            )

            neighbors[neighbor] = np.roll(
                neighbors[neighbor], shift
            )

            # Assign grid position
            positions[neighbor] = new_position

            ordered.add(neighbor)

            queue.append(neighbor)

    # Normalize row and column indices
    min_row = min(r for r, c in positions.values())
    min_col = min(c for r, c in positions.values())

    positions = {
        i: (r - min_row, c - min_col)
        for i, (r, c) in positions.items()
    }

    ordered_quads = {
        i: quads[i] for i in positions
    }

    return positions, ordered_quads

def extract_ordered_corners(positions, ordered_quads,
                            pattern_size=(8, 6)):

    corner_grid = {}

    offsets = [
        (0, 0),
        (0, 1),
        (1, 1),
        (1, 0)
    ]

    for quad_id, quad in ordered_quads.items():

        row, col = positions[quad_id]

        for k, point in enumerate(quad):

            dr, dc = offsets[k]

            key = (row + dr, col + dc)

            corner_grid.setdefault(key, []).append(point)

    # Consider only shared internal corners
    internal_corners = {
        key: np.mean(points, axis=0)
        for key, points in corner_grid.items()
        if len(points) == 2
    }

    cols, rows = pattern_size

    row_ids = sorted({r for r, c in internal_corners})
    col_ids = sorted({c for r, c in internal_corners})

    # Correct transposed grid orientation
    if len(row_ids) == cols and len(col_ids) == rows:

        internal_corners = {
            (c, r): point
            for (r, c), point in internal_corners.items()
        }

        row_ids, col_ids = col_ids, row_ids

    if len(row_ids) != rows or len(col_ids) != cols:
        return None

    corners = []

    for r in row_ids:

        for c in col_ids:

            if (r, c) not in internal_corners:
                return None

            corners.append(internal_corners[(r, c)])

    return np.asarray(
        corners, dtype=np.float32
    ).reshape(-1, 1, 2)

def checkBoardMonotony(corners, pattern_size=(8, 6)):

    width, height = pattern_size

    if corners is None:
        return False

    corners = np.asarray(
        corners, dtype=np.float32
    ).reshape(-1, 2)

    # Validate number of corners
    if len(corners) != width * height:
        print("Incorrect number of corners:", len(corners))
        return False

    if not np.isfinite(corners).all():
        return False

    epsilon = np.finfo(np.float32).eps

    # k = 0: Check rows
    # k = 1: Check columns
    for k in range(2):

        max_i = height if k == 0 else width

        max_j = (width if k == 0 else height) - 1

        for i in range(max_i):

            # First and last corner
            if k == 0:

                a = corners[i * width]
                b = corners[(i + 1) * width - 1]

            else:

                a = corners[i]
                b = corners[(height - 1) * width + i]

            # Direction vector
            dx0 = b[0] - a[0]
            dy0 = b[1] - a[1]

            # Reject coincident endpoints
            if abs(dx0) + abs(dy0) < epsilon:
                return False

            prevt = 0.0

            # Check intermediate corners
            for j in range(1, max_j):

                if k == 0:
                    c = corners[i * width + j]
                else:
                    c = corners[j * width + i]

                # Project corner onto direction vector
                t = (
                    (c[0] - a[0]) * dx0 +
                    (c[1] - a[1]) * dy0
                ) / (dx0 * dx0 + dy0 * dy0)

                # Validate monotonicity
                if t < prevt or t > 1:

                    print("Monotonicity check failed")
                    print("Direction:", "Row" if k == 0 else "Column")
                    print("Index:", i)
                    print("Corner:", j)
                    print("Previous t:", prevt)
                    print("Current t:", t)

                    return False

                prevt = t

    return True


if __name__=="__main__":
    calibrate()