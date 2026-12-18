import numpy as np
cols, rows = (6,8)

objp = np.zeros(
    (cols * rows, 3),
    dtype=np.float64
)


objp[:, :2] = np.mgrid[
    0:cols, 0:rows
].T.reshape(-1, 2)
print(objp)

objp *= 24
