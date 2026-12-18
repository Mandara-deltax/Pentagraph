"""Standalone RANSAC/DLT/RQ + robust bundle adjustment (RadTan pinhole).
Usage: python standalone_robust_calibration.py '/path/to/images/*.jpg'
Dependencies: numpy scipy opencv-python
"""
import argparse
import glob
import cv2
import numpy as np
from scipy.linalg import rq
from scipy.optimize import least_squares

BOARD = (8, 6)
SQUARE_SIZE = 24.0  # mm


def detect(pattern):
    obj = np.zeros((BOARD[0] * BOARD[1], 3), np.float64)
    obj[:, :2] = np.mgrid[:BOARD[0], :BOARD[1]].T.reshape(-1, 2) * SQUARE_SIZE
    X, uv, names = [], [], []
    size = None
    for name in sorted(glob.glob(pattern)):
        gray = cv2.imread(name, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        wh = gray.shape[::-1]
        if size is not None and wh != size:
            raise ValueError('Mixed image resolutions')
        size = wh
        ok, corners = cv2.findChessboardCornersSB(gray, BOARD)
        if ok:
            X.append(obj.copy())
            uv.append(corners.reshape(-1, 2).astype(float))
            names.append(name)
        print('Detected' if ok else 'Skipped', name)
    if len(X) < 3:
        raise ValueError('Need at least 3 detected views; use diverse tilted views.')
    return X, uv, size, names


def coplanar(X):
    s = np.linalg.svd(X - X.mean(0), compute_uv=False)
    return len(s) < 3 or s[-1] <= 1e-3 * max(s[0], 1e-12)


def normalize(points):
    n = points.shape[1]
    c = points.mean(0)
    s = np.sqrt(n) / max(np.linalg.norm(points - c, axis=1).mean(), 1e-12)
    T = np.eye(n + 1)
    T[:n, :n] *= s
    T[:n, n] = -s * c
    return T, np.c_[points, np.ones(len(points))] @ T.T


def dlt_projection(X, uv):
    if len(X) < 6 or coplanar(X):
        raise ValueError('DLT requires noncoplanar points')
    U, Xh = normalize(X)
    T, q = normalize(uv)
    A = np.zeros((2 * len(X), 12))
    A[0::2, :4] = -Xh
    A[1::2, 4:8] = -Xh
    A[0::2, 8:] = q[:, 0:1] * Xh
    A[1::2, 8:] = q[:, 1:2] * Xh
    _, s, Vt = np.linalg.svd(A, full_matrices=False)
    if s[-2] <= 1e-10 * s[0]:
        raise ValueError('Degenerate DLT sample')
    return np.linalg.inv(T) @ Vt[-1].reshape(3, 4) @ U


def projection_errors(P, X, uv):
    q = np.c_[X, np.ones(len(X))] @ P.T
    if np.median(q[:, 2]) < 0:
        q = -q
    with np.errstate(divide='ignore', invalid='ignore'):
        e = np.linalg.norm(q[:, :2] / q[:, 2:3] - uv, axis=1)
    e[(q[:, 2] <= 0) | ~np.isfinite(e)] = np.inf
    return e


def ransac_resection(X, uv, seed=0, threshold=3., iterations=300):
    if len(X) < 6 or coplanar(X):
        return None
    rng = np.random.default_rng(seed)
    best = np.zeros(len(X), bool)
    Pbest = None
    for _ in range(iterations):
        ids = rng.choice(len(X), 6, replace=False)
        try:
            P = dlt_projection(X[ids], uv[ids])
        except (ValueError, np.linalg.LinAlgError):
            continue
        mask = projection_errors(P, X, uv) < threshold
        if mask.sum() > best.sum():
            best, Pbest = mask, P
        if best.all():
            break
    if best.sum() < 6:
        return None
    try:
        P = dlt_projection(X[best], uv[best])
        if (projection_errors(P, X, uv) < threshold).sum() >= best.sum():
            Pbest = P
    except (ValueError, np.linalg.LinAlgError):
        pass
    return Pbest


def decompose_P(P):
    K, R = rq(P[:, :3])
    signs = np.diag(np.where(np.diag(K) >= 0, 1., -1.))
    K, R = K @ signs, signs @ R
    scale = K[2, 2]
    if abs(scale) < 1e-12:
        raise ValueError('Singular projection matrix')
    K, Pn = K / scale, P / scale
    if np.linalg.det(R) < 0:
        R, Pn = -R, -Pn
    t = np.linalg.solve(K, Pn[:, 3])
    return K, R, t


def intrinsics_seed(Xs, uvs, w, h):
    votes = []
    diag = np.hypot(w, h)
    for i, (X, uv) in enumerate(zip(Xs, uvs)):
        if coplanar(X):
            print(f'View {i+1}: planar; skipping 3D DLT')
            continue
        P = ransac_resection(X, uv, seed=i)
        if P is None:
            continue
        try:
            K, _, _ = decompose_P(P)
        except (ValueError, np.linalg.LinAlgError):
            continue
        p = K[[0, 1, 0, 1], [0, 1, 2, 2]]
        if np.isfinite(p).all() and np.all((p[:2] > .2*diag) & (p[:2] < 5*diag)):
            votes.append(p)
    if votes:
        fx, fy, cx, cy = np.median(votes, axis=0)
        print('Initialization: DLT + RANSAC + RQ')
    else:
        fx = fy = float(w)
        cx, cy = w / 2., h / 2.
        print('Initialization: image dimensions (NOT calibrated)')
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])


def seed_poses(Xs, uvs, K, D):
    poses = []
    for X, uv in zip(Xs, uvs):
        candidates = []
        if coplanar(X):
            try:
                n, rs, ts, _ = cv2.solvePnPGeneric(X, uv, K, D, flags=cv2.SOLVEPNP_IPPE)
                candidates.extend(zip(rs, ts))
            except cv2.error:
                pass
        if not candidates:
            ok, r, t = cv2.solvePnP(X, uv, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                candidates.append((r, t))
        scored = []
        for r, t in candidates:
            R = cv2.Rodrigues(r)[0]
            if np.any((X @ R.T + t.ravel())[:, 2] <= 0):
                continue
            q = cv2.projectPoints(X, r, t, K, D)[0].reshape(-1, 2)
            score = np.linalg.norm(q - uv, axis=1).mean()
            if np.isfinite(score):
                scored.append((score, np.r_[r.ravel(), t.ravel()]))
        if not scored:
            raise RuntimeError('No physically valid initial pose')
        poses.append(min(scored, key=lambda item: item[0])[1])
    return np.concatenate(poses)


def unpack(p):
    fx, fy = np.exp(p[:2])
    cx, cy = p[2:4]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]), p[4:9]


class Bundle:
    def __init__(self, Xs, uvs):
        self.Xs, self.uvs = Xs, uvs
        self.n = sum(map(len, Xs))

    def evaluate(self, p, jac=False):
        K, D = unpack(p)
        errors = np.empty((self.n, 2))
        J = np.zeros((2*self.n, len(p))) if jac else None
        offset = 0
        for i, (X, uv) in enumerate(zip(self.Xs, self.uvs)):
            start = 9 + 6*i
            r, t = p[start:start+3], p[start+3:start+6]
            pred, jp = cv2.projectPoints(X, r, t, K, D)
            n = len(X)
            errors[offset:offset+n] = pred.reshape(-1, 2) - uv
            if jac:
                rows = slice(2*offset, 2*(offset+n))
                # OpenCV order: r(3), t(3), fx, fy, cx, cy, D(5).
                J[rows, :9] = jp[:, 6:15]
                J[rows, 0] *= K[0, 0]  # derivative wrt log(fx)
                J[rows, 1] *= K[1, 1]  # derivative wrt log(fy)
                J[rows, start:start+6] = jp[:, :6]
            offset += n
        return errors, J

    def physical(self, p):
        if not np.isfinite(p).all() or np.any(np.abs(p[:2]) > 30):
            return False
        for i, X in enumerate(self.Xs):
            a = 9 + 6*i
            R = cv2.Rodrigues(p[a:a+3])[0]
            if np.any((X @ R.T + p[a+3:a+6])[:, 2] <= 0):
                return False
        return True

    def fit(self, p, outer=15, inner=15):
        p = p.copy()
        converged = False
        for _ in range(outer):
            e = self.evaluate(p)[0]
            mag = np.linalg.norm(e, axis=1)
            # MAD on signed residual components; floor avoids near-zero scale.
            flat = e.ravel()
            scale = max(.5, 2.5*1.4826*np.median(np.abs(flat-np.median(flat))))
            weights = np.sqrt(1. / (1. + (mag/scale)**2)).repeat(2)
            def fun(q):
                return self.evaluate(q)[0].ravel()*weights
            def jac(q):
                return self.evaluate(q, True)[1]*weights[:, None]
            result = least_squares(fun, p, jac=jac, method='lm',
                                   x_scale='jac', max_nfev=inner,
                                   ftol=1e-8, xtol=1e-8, gtol=1e-8)
            q = result.x
            if not self.physical(q):
                break
            newmag = np.linalg.norm(self.evaluate(q)[0], axis=1)
            # Compare the same fixed-scale Cauchy objective before/after.
            oldcost = np.log1p((mag/scale)**2).sum()
            newcost = np.log1p((newmag/scale)**2).sum()
            if not np.isfinite(newcost) or newcost > oldcost + 1e-10:
                break
            change = np.max(np.abs(q-p)/(1+np.abs(p)))
            p = q
            if change < 1e-7 and abs(oldcost-newcost) <= 1e-7*(1+oldcost):
                converged = True
                break
        return p, converged


def calibrate(Xs, uvs, size, restarts=4):
    w, h = size
    K0 = intrinsics_seed(Xs, uvs, w, h)
    print('Initial K:\n', K0)
    ba = Bundle(Xs, uvs)
    rng = np.random.default_rng(0)
    seeds = [np.zeros(5)]
    # Moderate illustrative RadTan seed ranges, not repository model bounds.
    for _ in range(restarts):
        seeds.append(rng.uniform([-.2, -.05, -.003, -.003, -.02],
                                 [.2, .05, .003, .003, .02]))
    best, best_score = None, np.inf
    for i, D0 in enumerate(seeds):
        try:
            p0 = np.r_[np.log([K0[0,0], K0[1,1]]), K0[0,2], K0[1,2],
                       D0, seed_poses(Xs, uvs, K0, D0)]
            p, _ = ba.fit(p0, outer=4, inner=12)
            score = np.median(np.linalg.norm(ba.evaluate(p)[0], axis=1))
            if ba.physical(p) and np.isfinite(score) and score < best_score:
                best, best_score = p0.copy(), score
            print(f'Seed {i}: median pixel error = {score:.6f}')
        except (cv2.error, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            print(f'Seed {i} failed: {exc}')
    if best is None:
        raise RuntimeError('All initializations failed')
    p, success = ba.fit(best, outer=60, inner=30)
    K, D = unpack(p)
    e = np.linalg.norm(ba.evaluate(p)[0], axis=1)
    poses = p[9:].reshape(-1, 6)
    stats = dict(rms=np.sqrt(np.mean(e**2)), mean=e.mean(), median=np.median(e),
                 p95=np.percentile(e, 95), max=e.max())
    return K0, K, D, poses, stats, success


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('images', help='Quoted image glob, e.g. "images/*.jpg"')
    parser.add_argument('--output', default='robust_calibration.npz')
    parser.add_argument('--restarts', type=int, default=4)
    args = parser.parse_args()
    Xs, uvs, size, names = detect(args.images)
    K0, K, D, poses, stats, success = calibrate(Xs, uvs, size, args.restarts)
    print('\nInitial K:\n', K0, '\nFinal K:\n', K)
    print('D [k1,k2,p1,p2,k3]:', D)
    print('Converged:', success)
    print('Pixel errors:', stats)
    for name, X, uv, pose in zip(names, Xs, uvs, poses):
        pred = cv2.projectPoints(X, pose[:3], pose[3:], K, D)[0].reshape(-1,2)
        print(name, 'RMS:', np.sqrt(np.mean(np.sum((pred-uv)**2, axis=1))))
    if not success:
        print('WARNING: convergence not confirmed; saving diagnostic result only.')
    np.savez(args.output, K_initial=K0, K=K, D=D, rvecs=poses[:,:3],
             tvecs=poses[:,3:], image_size=size, filenames=names, success=success, **stats)


if __name__ == '__main__':
    main()
