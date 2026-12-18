
import time
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def build_rotation_matrices_batch(pan_rad, tilt_rad, roll_rad):
    """Vectorized construction of (M, 3, 3) rotation matrices."""
    cp, sp = np.cos(pan_rad), np.sin(pan_rad)
    ct, st = np.cos(tilt_rad), np.sin(tilt_rad)
    cr, sr = np.cos(roll_rad), np.sin(roll_rad)

    M = len(pan_rad)
    zeros = np.zeros(M)
    ones = np.ones(M)

    Ry = np.stack([
        np.stack([cp, zeros, sp], axis=-1),
        np.stack([zeros, ones, zeros], axis=-1),
        np.stack([-sp, zeros, cp], axis=-1),
    ], axis=-2)

    Rx = np.stack([
        np.stack([ones, zeros, zeros], axis=-1),
        np.stack([zeros, ct, -st], axis=-1),
        np.stack([zeros, st, ct], axis=-1),
    ], axis=-2)

    Rz = np.stack([
        np.stack([cr, -sr, zeros], axis=-1),
        np.stack([sr, cr, zeros], axis=-1),
        np.stack([zeros, zeros, ones], axis=-1),
    ], axis=-2)

    return Rz @ Rx @ Ry


def fov_to_focal_length(fov_deg, img_width):
    """FOV = 2 * arctan(w / 2f) => f = w / (2 * tan(FOV / 2))."""
    return img_width / (2.0 * np.tan(np.radians(fov_deg) / 2.0))


def score_candidates_vectorized(candidates, midpoints, unit_dirs, lengths, img_width, img_height, batch_size=512):
    """
    Vectorized scoring for M candidates at once (Steps 2, 3, 4, 5).
    candidates: (M, 4) -> [pan_deg, tilt_deg, roll_deg, fov_deg]
    """
    M = candidates.shape[0]
    N = midpoints.shape[0]
    cx, cy = img_width / 2.0, img_height / 2.0

    # Constants from Step A
    prior_v, prior_h1, prior_h2, prior_bg = 0.45, 0.26, 0.26, 0.03
    lambda_v, lambda_h = 0.57, 1.46
    c_v = prior_v / (lambda_v * (1.0 - np.exp(-90.0 / lambda_v)))
    c_h1 = prior_h1 / (lambda_h * (1.0 - np.exp(-90.0 / lambda_h)))
    c_h2 = prior_h2 / (lambda_h * (1.0 - np.exp(-90.0 / lambda_h)))
    c_bg = prior_bg / 90.0

    # Homogeneous midpoints: (N, 3)
    m_hom = np.hstack([midpoints, np.ones((N, 1))])
    all_scores = np.empty(M, dtype=np.float64)

    for start in range(0, M, batch_size):
        end = min(start + batch_size, M)
        batch = candidates[start:end]
        B = end - start

        f = fov_to_focal_length(batch[:, 3], img_width)
        K = np.zeros((B, 3, 3))
        K[:, 0, 0] = f
        K[:, 1, 1] = f
        K[:, 0, 2] = cx
        K[:, 1, 2] = cy
        K[:, 2, 2] = 1.0

        R = build_rotation_matrices_batch(
            np.radians(batch[:, 0]),
            np.radians(batch[:, 1]),
            np.radians(batch[:, 2])
        )

        # vps: (B, 3_vps, 3_hom) -> order: [H1, V, H2]
        vps = np.transpose(K @ R, (0, 2, 1))

        # Cross product m_hom (1, 1, N, 3) x vps (B, 3, 1, 3) -> (B, 3, N, 3)
        lines = np.cross(m_hom[None, None, :, :], vps[:, :, None, :])

        # Direction vectors (-b, a): (B, 3, N, 2)
        vp_dirs = np.stack([-lines[..., 1], lines[..., 0]], axis=-1)
        norms = np.linalg.norm(vp_dirs, axis=-1, keepdims=True)
        valid = norms[..., 0] > 1e-8
        vp_dirs = np.where(norms > 1e-8, vp_dirs / np.maximum(norms, 1e-8), 0.0)

        # Acute angles in degrees: (B, 3, N)
        cos_theta = np.abs(np.sum(vp_dirs * unit_dirs[None, None, :, :], axis=-1))
        cos_theta = np.clip(cos_theta, 0.0, 1.0)
        devs = np.degrees(np.arccos(cos_theta))
        devs = np.where(valid, devs, 0.0)

        # Mixture likelihoods: devs[:, 0]=H1, devs[:, 1]=V, devs[:, 2]=H2
        probs = (
            c_h1 * np.exp(-devs[:, 0, :] / lambda_h) +
            c_v  * np.exp(-devs[:, 1, :] / lambda_v) +
            c_h2 * np.exp(-devs[:, 2, :] / lambda_h) +
            c_bg
        )

        log_probs = np.log(probs + 1e-12)
        all_scores[start:end] = log_probs @ lengths

    return all_scores


def evaluate_single_detailed(psi, midpoints, unit_dirs, lengths, img_width, img_height):
    """Detailed single-candidate evaluation for Stage 2 optimization, Step 8, and visualization."""
    pan_deg, tilt_deg, roll_deg, fov_deg = psi
    f = fov_to_focal_length(fov_deg, img_width)
    cx, cy = img_width / 2.0, img_height / 2.0

    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
    R = build_rotation_matrices_batch(
        np.array([np.radians(pan_deg)]),
        np.array([np.radians(tilt_deg)]),
        np.array([np.radians(roll_deg)])
    )[0]

    vps_hom = (K @ R).T
    m_hom = np.hstack([midpoints, np.ones((len(midpoints), 1))])

    devs = []
    for vp in vps_hom:
        lines = np.cross(m_hom, vp)
        vp_dirs = np.stack([-lines[:, 1], lines[:, 0]], axis=1)
        norms = np.linalg.norm(vp_dirs, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-8
        vp_dirs[valid] /= norms[valid]
        cos_t = np.clip(np.abs(np.sum(unit_dirs * vp_dirs, axis=1)), 0.0, 1.0)
        ang = np.degrees(np.arccos(cos_t))
        ang[~valid] = 0.0
        devs.append(ang)

    prior_v, prior_h1, prior_h2, prior_bg = 0.45, 0.26, 0.26, 0.03
    lambda_v, lambda_h = 0.57, 1.46
    comp_h1 = (prior_h1 / (lambda_h * (1.0 - np.exp(-90.0 / lambda_h)))) * np.exp(-devs[0] / lambda_h)
    comp_v  = (prior_v  / (lambda_v * (1.0 - np.exp(-90.0 / lambda_v)))) * np.exp(-devs[1] / lambda_v)
    comp_h2 = (prior_h2 / (lambda_h * (1.0 - np.exp(-90.0 / lambda_h)))) * np.exp(-devs[2] / lambda_h)
    comp_bg = np.full_like(comp_v, prior_bg / 90.0)

    probs = comp_v + comp_h1 + comp_h2 + comp_bg
    log_probs = np.log(probs + 1e-12)
    weighted_score = float(np.sum(lengths * log_probs))

    # Assignments: 0 = Vertical, 1 = Horizontal-1, 2 = Horizontal-2, 3 = Background
    assignments = np.argmax(np.vstack([comp_v, comp_h1, comp_h2, comp_bg]), axis=0)
    return weighted_score, assignments, float(np.mean(log_probs)), K, R, vps_hom


def visualize_calibration(color_img, segments, assignments, vps_hom, output_path):
    """
    Draws detected segments color-coded by Manhattan process and displays VP locations/directions.
    Colors (BGR): Green = Vertical, Red = Horizontal-1, Blue = Horizontal-2, Gray = Background
    """
    vis = (color_img.copy() * 0.55).astype(np.uint8)
    h, w = vis.shape[:2]

    colors = {
        0: (0, 255, 0),      # Green: Vertical
        1: (0, 60, 255),     # Red: Horizontal-1
        2: (255, 160, 0),    # Blue/Cyan: Horizontal-2
        3: (130, 130, 130),  # Gray: Background clutter
    }
    labels = ["Vertical (V)", "Horizontal-1 (H1)", "Horizontal-2 (H2)", "Background (BG)"]

    # Draw background first (3), then Manhattan segments (0, 1, 2) on top
    draw_order = (3, 0, 1, 2)
    for proc_id in draw_order:
        mask = (assignments == proc_id)
        thickness = 1 if proc_id == 3 else 2
        for x1, y1, x2, y2 in segments[mask]:
            cv2.line(
                vis,
                (int(round(x1)), int(round(y1))),
                (int(round(x2)), int(round(y2))),
                colors[proc_id],
                thickness,
                lineType=cv2.LINE_AA
            )

    # Mark any vanishing points that fall inside (or near) the image frame
    vp_map = (
        (vps_hom[1], colors[0], "VP_V"),
        (vps_hom[0], colors[1], "VP_H1"),
        (vps_hom[2], colors[2], "VP_H2"),
    )
    for vp, col, name in vp_map:
        if abs(vp[2]) > 1e-6:
            vx, vy = vp[0] / vp[2], vp[1] / vp[2]
            if -0.2 * w <= vx <= 1.2 * w and -0.2 * h <= vy <= 1.2 * h:
                pt = (int(round(vx)), int(round(vy)))
                cv2.circle(vis, pt, 12, (255, 255, 255), -1)
                cv2.circle(vis, pt, 9, col, -1)
                # cv2.putText(vis, name, (pt[0] + 14, pt[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Draw legend box in top-left corner
    # cv2.rectangle(vis, (15, 15), (320, 145), (20, 20, 20), -1)
    # cv2.rectangle(vis, (15, 15), (320, 145), (200, 200, 200), 1)
    for idx, proc_id in enumerate((0, 1, 2, 3)):
        y_pos = 42 + idx * 28
        count = int(np.sum(assignments == proc_id))
        cv2.line(vis, (28, y_pos - 5), (58, y_pos - 5), colors[proc_id], 3)
        # cv2.putText(vis, f"{labels[idx]}: {count}", (68, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)

    cv2.imwrite(output_path, vis)
    print(f"Saved visual verification image to: {output_path}")


def run_fR_pipeline(image_path, vis_output_path="calibration_verification.png"):
    t0 = time.perf_counter()

    # Step 1: Detect line segments
    color_img = cv2.imread(image_path)
    if color_img is None:
        raise FileNotFoundError(f"Could not load image at {image_path}")
    gray_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)
    img_height, img_width = gray_img.shape

    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, _, _, _ = lsd.detect(gray_img)
    segments = lines.reshape(-1, 4)

    p1, p2 = segments[:, 0:2], segments[:, 2:4]
    midpoints = 0.5 * (p1 + p2)
    diffs = p2 - p1
    lengths = np.linalg.norm(diffs, axis=1)

    valid = lengths > 20 #1e-6
    segments = segments[valid]
    midpoints = midpoints[valid]
    unit_dirs = diffs[valid] / lengths[valid, None]
    lengths = lengths[valid]

    # Step 6, Stage 1: Vectorized 4,096-point coarse grid search
    bounds = ((-45.0, 45.0), (-35.0, 35.0), (-15.0, 15.0), (50.0, 130.0))
    grids = [np.linspace(low, high, 8) for (low, high) in bounds]
    mesh = np.meshgrid(*grids, indexing="ij")
    candidates = np.column_stack([m.ravel() for m in mesh])

    t1 = time.perf_counter()
    grid_scores = score_candidates_vectorized(candidates, midpoints, unit_dirs, lengths, img_width, img_height)
    t2 = time.perf_counter()

    # Step 6, Stage 2: Refine top 4 grid candidates
    top4_candidates = candidates[np.argsort(grid_scores)[::-1][:4]]
    best_psi, best_score = None, -np.inf

    for init_psi in top4_candidates:
        res = minimize(
            fun=lambda x: -evaluate_single_detailed(x, midpoints, unit_dirs, lengths, img_width, img_height)[0],
            x0=init_psi,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-7, "maxiter": 200}
            )
        if -res.fun > best_score:
            best_score = -res.fun
            best_psi = res.x
            # Steps 7 & 8: Final K, R, assignments, and reliability cues
            best_score, assignments, mean_ll, K, R, vps_hom = evaluate_single_detailed(
            best_psi, midpoints, unit_dirs, lengths, img_width, img_height
            )
        manhattan_counts = [int(np.sum(assignments == k)) for k in (0, 1, 2)]
        log_probs_grid = grid_scores - logsumexp(grid_scores)
        grid_entropy = float(-np.sum(np.exp(log_probs_grid) * log_probs_grid))
        t3 = time.perf_counter()
        print(f"Timing -> Stage 1 (4,096 vectorized): {t2 - t1:.3f}s | Total pipeline: {t3 - t0:.3f}s")
        # Visualize assignments & vanishing points
        visualize_calibration(color_img, segments, assignments, vps_hom, vis_output_path)
        return {
        "psi_deg": {
        "pan": float(best_psi[0]),
        "tilt": float(best_psi[1]),
        "roll": float(best_psi[2]),
        "fov": float(best_psi[3]),
        },
        "focal_length_px": float(K[0, 0]),
        "K": K,
        "R": R,
        "reliability_cues": {
        "min_manhattan_segment_count": min(manhattan_counts),
        "manhattan_counts_V_H1_H2": manhattan_counts,
        "grid_entropy": grid_entropy,
        "mean_log_likelihood": mean_ll,
        }
        }
if __name__ == "__main__":
    img_path = "/home/mandara/Documents/Pentagraph/checkerboard_cctv/1010.jpg"
    out_vis = "/home/mandara/Documents/Git/Pentagraph/pentagraph_ROI/calibration/process/calibration_verification2.png"
    result = run_fR_pipeline(img_path, out_vis)
    print("\nEstimated Angles & FOV (deg):", {k: round(v, 3) for k, v in result["psi_deg"].items()})
    print(f"Estimated Focal Length (px): {result['focal_length_px']:.2f}")
    print("Intrinsic Matrix K:\n", np.round(result["K"], 2))
    print("Rotation Matrix R:\n", np.round(result["R"], 4))
    print("Reliability Cues:", result["reliability_cues"])
