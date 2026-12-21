"""
geomtactics.py
Linear-algebra toolkit for the IF2123 paper:
  - Homography estimation with the normalized Direct Linear Transform (DLT) solved by SVD
  - Covariance matrix and closed-form 2x2 eigen-decomposition
  - Delaunay triangulation (Bowyer-Watson) and triangle areas from determinants
Author: Sulthan Dhiyazka Suwandi (13525124)
"""
import numpy as np

# ----------------------------------------------------------------------------------
# 1. Homography (DLT + SVD)
# ----------------------------------------------------------------------------------

def _normalize(pts):
    """Hartley normalization: translate centroid to origin, scale mean distance to sqrt(2)."""
    pts = np.asarray(pts, float)
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / d
    T = np.array([[s, 0, -s * c[0]],
                  [0, s, -s * c[1]],
                  [0, 0, 1.0]])
    ph = np.c_[pts, np.ones(len(pts))] @ T.T
    return ph, T


def build_dlt_matrix(src_h, dst_h):
    """Each correspondence (x,y)->(u,v) contributes two rows to A, so that A h = 0."""
    rows = []
    for (x, y, _), (u, v, _) in zip(src_h, dst_h):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    return np.array(rows)


def fit_homography(src, dst, normalize=True):
    """Return H (3x3, H[2,2]=1) and the singular values of A."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    if normalize:
        sh, Ts = _normalize(src)
        dh, Td = _normalize(dst)
    else:
        sh = np.c_[src, np.ones(len(src))]
        dh = np.c_[dst, np.ones(len(dst))]
        Ts = Td = np.eye(3)
    A = build_dlt_matrix(sh, dh)
    U, S, Vt = np.linalg.svd(A)
    h = Vt[-1]                      # right singular vector of the smallest singular value
    Hn = h.reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts  # de-normalize
    H = H / H[2, 2]
    return H, S


def apply_homography(H, pts):
    pts = np.asarray(pts, float)
    ph = np.c_[pts, np.ones(len(pts))] @ H.T
    return ph[:, :2] / ph[:, 2:3]


# ----------------------------------------------------------------------------------
# 2. Covariance and eigen-decomposition
# ----------------------------------------------------------------------------------

def covariance(P):
    """Population covariance matrix (divide by n) of an n x 2 point set."""
    P = np.asarray(P, float)
    D = P - P.mean(axis=0)
    return D.T @ D / len(P)


def eig2x2_symmetric(S):
    """Closed form eigen-decomposition of a symmetric 2x2 matrix via the characteristic polynomial
       lambda^2 - tr(S) lambda + det(S) = 0.  Returns (l1 >= l2, v1, v2)."""
    a, b, c = S[0, 0], S[0, 1], S[1, 1]
    tr = a + c
    det = a * c - b * b
    disc = np.sqrt(max(tr * tr / 4 - det, 0.0))
    l1, l2 = tr / 2 + disc, tr / 2 - disc
    # eigenvector for l1: (S - l1 I) v = 0  ->  v = (b, l1 - a) or (l1 - c, b)
    if abs(b) > 1e-12:
        v1 = np.array([b, l1 - a])
    else:
        v1 = np.array([1.0, 0.0]) if a >= c else np.array([0.0, 1.0])
    v1 = v1 / np.linalg.norm(v1)
    v2 = np.array([-v1[1], v1[0]])
    return l1, l2, v1, v2


# ----------------------------------------------------------------------------------
# 3. Delaunay triangulation (Bowyer-Watson) and determinant areas
# ----------------------------------------------------------------------------------

def orient(a, b, c):
    """det [[bx-ax, cx-ax],[by-ay, cy-ay]]  (twice the signed area)."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def in_circumcircle(a, b, c, d):
    """Sign of the 3x3 in-circle determinant (positive -> d lies inside circle abc when abc is CCW)."""
    m = np.array([
        [a[0] - d[0], a[1] - d[1], (a[0] - d[0]) ** 2 + (a[1] - d[1]) ** 2],
        [b[0] - d[0], b[1] - d[1], (b[0] - d[0]) ** 2 + (b[1] - d[1]) ** 2],
        [c[0] - d[0], c[1] - d[1], (c[0] - d[0]) ** 2 + (c[1] - d[1]) ** 2],
    ])
    return np.linalg.det(m)


def bowyer_watson(points):
    """Return list of triangles (i, j, k) with CCW orientation."""
    pts = [tuple(p) for p in np.asarray(points, float)]
    n = len(pts)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    mx, my = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    dm = max(max(xs) - min(xs), max(ys) - min(ys)) * 20
    allp = pts + [(mx - dm, my - dm), (mx + dm, my - dm), (mx, my + dm)]
    tris = [(n, n + 1, n + 2)]
    for i in range(n):
        p = allp[i]
        bad = []
        for t in tris:
            a, b, c = (allp[k] for k in t)
            if orient(a, b, c) < 0:
                a, c = c, a
            if in_circumcircle(a, b, c, p) > 0:
                bad.append(t)
        edges = {}
        for t in bad:
            for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                key = tuple(sorted(e))
                edges[key] = edges.get(key, 0) + 1
        boundary = [e for e, cnt in edges.items() if cnt == 1]
        tris = [t for t in tris if t not in bad]
        for e in boundary:
            tris.append((e[0], e[1], i))
    out = []
    for t in tris:
        if max(t) >= n:
            continue
        a, b, c = (allp[k] for k in t)
        out.append(t if orient(a, b, c) > 0 else (t[0], t[2], t[1]))
    return out


def triangle_area(a, b, c):
    return 0.5 * abs(orient(a, b, c))


def shoelace_hull_area(P):
    """Convex hull (monotone chain) area via the shoelace formula."""
    P = sorted(map(tuple, np.asarray(P, float)))
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lower, upper = [], []
    for p in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(P):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    A = 0.0
    for i in range(len(hull)):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % len(hull)]
        A += x1 * y2 - x2 * y1
    return abs(A) / 2, hull


# ----------------------------------------------------------------------------------
# 4. Shape descriptors for one configuration of players
# ----------------------------------------------------------------------------------

def shape_metrics(P):
    P = np.asarray(P, float)
    S = covariance(P)
    l1, l2, v1, v2 = eig2x2_symmetric(S)
    # angle of the major axis measured from the pitch length (x) axis, folded to [0, 90]
    ang = np.degrees(np.arctan2(abs(v1[1]), abs(v1[0])))
    tris = bowyer_watson(P)
    areas = np.array([triangle_area(*P[list(t)]) for t in tris])
    hull_area, hull = shoelace_hull_area(P)
    edges = set()
    for t in tris:
        for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edges.add(tuple(sorted(e)))
    elen = np.array([np.linalg.norm(P[i] - P[j]) for i, j in edges])
    return dict(
        n=len(P), cx=P[:, 0].mean(), cy=P[:, 1].mean(),
        sxx=S[0, 0], syy=S[1, 1], sxy=S[0, 1],
        l1=l1, l2=l2, sd1=np.sqrt(l1), sd2=np.sqrt(l2), ratio=l1 / l2, angle=ang,
        trace=S[0, 0] + S[1, 1], det=np.linalg.det(S), ellipse=np.pi * np.sqrt(l1 * l2),
        ntri=len(tris), tri_mean=areas.mean(), tri_max=areas.max(), tri_sum=areas.sum(),
        hull=hull_area, edge_mean=elen.mean(), nedges=len(edges),
        width=P[:, 1].max() - P[:, 1].min(), depth=P[:, 0].max() - P[:, 0].min(),
        tris=tris, areas=areas, v1=v1, v2=v2, S=S, hullpts=hull)
