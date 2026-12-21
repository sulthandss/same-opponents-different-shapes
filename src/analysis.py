"""
analysis.py - runs every experiment reported in the paper.

Usage (from the repository root):
    python src/analysis.py

Reads  data/raw/*.txt, data/raw/*.csv
Writes results/results.json, results/extended.json, results/worked_bar_mou.json, figures/*.png
"""
import json, os, re
import numpy as np
from scipy import stats
from scipy.spatial import Delaunay
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle, Arc, Circle
from geomtactics import (fit_homography, apply_homography, covariance, eig2x2_symmetric,
                         bowyer_watson, shape_metrics, triangle_area)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 300})
C_ARB = "#2f6db5"   # Arbeloa
C_MOU = "#c8553d"   # Mourinho
GRASS = "#f4f6f1"

# ----------------------------------------------------------------------------------
# 1. Homography: provider (Opta, 0-100 x 0-100) frame  ->  metric pitch (105 m x 68 m)
# ----------------------------------------------------------------------------------
L, W = 105.0, 68.0
PA_D, PA_W = 16.5, 40.32       # penalty area depth/width (Laws of the Game)
GA_D, GA_W = 5.5, 18.32        # goal area
GOAL = 7.32; SPOT = 11.0
pa_lo, pa_hi = (W - PA_W) / 2, (W + PA_W) / 2
ga_lo, ga_hi = (W - GA_W) / 2, (W + GA_W) / 2
g_lo, g_hi = (W - GOAL) / 2, (W + GOAL) / 2
corr = [  # (opta_x, opta_y) -> (X m, Y m)
    ((0, 0), (0, 0)), ((100, 0), (L, 0)), ((0, 100), (0, W)), ((100, 100), (L, W)),
    ((50, 0), (L/2, 0)), ((50, 100), (L/2, W)), ((50, 50), (L/2, W/2)),
    ((17, 21.1), (PA_D, pa_lo)), ((17, 78.9), (PA_D, pa_hi)),
    ((0, 21.1), (0, pa_lo)), ((0, 78.9), (0, pa_hi)),
    ((83, 21.1), (L-PA_D, pa_lo)), ((83, 78.9), (L-PA_D, pa_hi)),
    ((100, 21.1), (L, pa_lo)), ((100, 78.9), (L, pa_hi)),
    ((5.8, 36.8), (GA_D, ga_lo)), ((5.8, 63.2), (GA_D, ga_hi)),
    ((94.2, 36.8), (L-GA_D, ga_lo)), ((94.2, 63.2), (L-GA_D, ga_hi)),
    ((11.5, 50), (SPOT, W/2)), ((88.5, 50), (L-SPOT, W/2)),
    ((0, 45.2), (0, g_lo)), ((0, 54.8), (0, g_hi)), ((100, 45.2), (L, g_lo)), ((100, 54.8), (L, g_hi)),
]
src = np.array([c[0] for c in corr], float)
dst = np.array([c[1] for c in corr], float)
H, sv = fit_homography(src, dst)
pred_h = apply_homography(H, src)
pred_n = src * np.array([L / 100, W / 100])
rmse_h = float(np.sqrt(((pred_h - dst) ** 2).sum(1).mean()))
rmse_n = float(np.sqrt(((pred_n - dst) ** 2).sum(1).mean()))
max_h = float(np.sqrt(((pred_h - dst) ** 2).sum(1)).max())
max_n = float(np.sqrt(((pred_n - dst) ** 2).sum(1)).max())
# leave-one-out check of the homography
loo = []
for k in range(len(src)):
    m = np.ones(len(src), bool); m[k] = False
    Hk, _ = fit_homography(src[m], dst[m])
    loo.append(np.linalg.norm(apply_homography(Hk, src[k:k+1])[0] - dst[k]))
# minimal 4-point case (corners) without normalization, to show the A matrix explicitly
H4, sv4 = fit_homography(src[:4], dst[:4], normalize=False)
homog = dict(H=H.tolist(), singular_values=sv.tolist(), rmse_h=rmse_h, rmse_naive=rmse_n,
             max_h=max_h, max_naive=max_n, loo_rmse=float(np.sqrt(np.mean(np.square(loo)))),
             n_corr=len(src), H4=H4.tolist(), sv4=sv4.tolist(),
             resid_h=np.sqrt(((pred_h - dst) ** 2).sum(1)).tolist(),
             resid_n=np.sqrt(((pred_n - dst) ** 2).sum(1)).tolist())

def to_metric(xy):
    return apply_homography(H, np.atleast_2d(xy))

# ----------------------------------------------------------------------------------
# 1b. Validation of the same DLT on a simulated broadcast camera (perspective view)
# ----------------------------------------------------------------------------------
def camera_homography():
    f = 1400.0; cx, cy = 960, 540
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    C = np.array([52.5, -38.0, 24.0])           # camera centre (m): behind the near touchline, 24 m high
    target = np.array([52.5, 30.0, 0.0])
    z = target - C; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z]); t = -R @ C
    P = K @ np.c_[R, t]
    return P[:, [0, 1, 3]]                    # plane Z=0 -> image : columns 1, 2, 4
Hcam = camera_homography(); Hcam = Hcam / Hcam[2, 2]
rng = np.random.default_rng(7)
img_pts = apply_homography(Hcam, dst)
vis = (img_pts[:, 0] > 0) & (img_pts[:, 0] < 1920) & (img_pts[:, 1] > 0) & (img_pts[:, 1] < 1080)
sim = {}
for sigma in (0.0, 1.0, 2.0):
    errs = []
    for rep in range(200):
        noisy = img_pts[vis] + rng.normal(0, sigma, img_pts[vis].shape)
        Hinv_est, _ = fit_homography(noisy, dst[vis])
        grid = np.array([[x, y] for x in np.linspace(0, L, 22) for y in np.linspace(0, W, 15)])
        gimg = apply_homography(Hcam, grid)
        back = apply_homography(Hinv_est, gimg)
        errs.append(np.sqrt(((back - grid) ** 2).sum(1)).mean())
    sim[str(sigma)] = dict(mean=float(np.mean(errs)), p95=float(np.percentile(errs, 95)))
homog["sim"] = sim; homog["sim_visible"] = int(vis.sum())

# ----------------------------------------------------------------------------------
# 2. Load event aggregates
# ----------------------------------------------------------------------------------
MATCHES = [("bar_arb", "Barcelona", "Arbeloa"), ("bar_mou", "Barcelona", "Mourinho"),
           ("rso_arb", "Real Sociedad", "Arbeloa"), ("rso_mou", "Real Sociedad", "Mourinho"),
           ("bet_arb", "Real Betis", "Arbeloa"), ("bet_mou", "Real Betis", "Mourinho")]

def load(key):
    meta, players = {}, []
    for line in open(os.path.join(RAW, f"m_{key}.txt"), encoding="utf8"):
        line = line.rstrip("\n")
        if not line or line.startswith("#"): continue
        f = line.split("|")
        if f[0] == "META":
            meta = dict(date=f[1], home=f[2], away=f[3], score=f[4], side=f[5], ws_id=f[6], coach=f[7], opp=f[8])
            continue
        if f[0] in ("FORMS", "OPFORMS"):
            meta[f[0].lower()] = f[1]; continue
        cells = {}
        for c in f[6].split("/"):
            k, v = c.split(":")
            n, x, y = v.split(",")
            cells[(int(k[0]), k[1])] = (int(n), float(x), float(y))
        players.append(dict(id=f[0], name=f[1], pos=f[2], start=f[3] == "1",
                            sub_in=f[4], sub_out=f[5], cells=cells))
    return meta, players

def avg(cells, keys):
    n = sum(cells[k][0] for k in keys if k in cells)
    if n == 0: return 0, None
    x = sum(cells[k][0] * cells[k][1] for k in keys if k in cells) / n
    y = sum(cells[k][0] * cells[k][2] for k in keys if k in cells) / n
    return n, (x, y)

ALLK = [(w, p) for w in range(6) for p in "PD"]
team = {r.split(",")[0]: list(map(float, r.split(",")[1:]))
        for r in open(os.path.join(RAW, "team_stats.csv")).read().strip().split("\n")[1:]}

results = {"homography": homog, "matches": {}, "windows": [], "phase": {}}
configs = {}
for key, opp, coach in MATCHES:
    meta, players = load(key)
    out = [p for p in players if p["start"] and p["pos"] != "GK"]
    pts_opta, names, pos, counts = [], [], [], []
    for p in out:
        n, xy = avg(p["cells"], ALLK)
        pts_opta.append(xy); names.append(p["name"]); pos.append(p["pos"]); counts.append(n)
    P = to_metric(np.array(pts_opta))
    m = shape_metrics(P)
    ts = team[key]
    poss = ts[0] / (ts[0] + ts[2])
    ppda = ts[5] / ts[6]
    configs[key] = dict(P=P, names=names, pos=pos, m=m, meta=meta, coach=coach, opp=opp)
    results["matches"][key] = dict(
        meta=meta, coach=coach, opp=opp, n_events=int(sum(counts)),
        players=[dict(name=nm, pos=ps, n=int(c), x=float(xy[0]), y=float(xy[1]),
                      ox=float(o[0]), oy=float(o[1])) for nm, ps, c, xy, o in zip(names, pos, counts, P, pts_opta)],
        metrics={k: (float(v) if np.isscalar(v) else None) for k, v in m.items() if np.isscalar(v)},
        S=m["S"].tolist(), v1=m["v1"].tolist(), tris=[list(map(int, t)) for t in m["tris"]],
        areas=m["areas"].tolist(), poss_pass_share=poss, ppda=ppda,
        def_actions=ts[3], def_mean_x_m=float(to_metric([[ts[4], 50]])[0, 0]),
        pass_acc=ts[1] / ts[0])
    # agreement of own Bowyer-Watson with scipy's Qhull Delaunay
    tri_sc = {tuple(sorted(t)) for t in Delaunay(P).simplices}
    tri_bw = {tuple(sorted(t)) for t in m["tris"]}
    results["matches"][key]["delaunay_agrees_scipy"] = tri_sc == tri_bw
    # eigen check against numpy
    ev = np.linalg.eigvalsh(m["S"])
    results["matches"][key]["eig_check_maxdiff"] = float(np.abs(np.sort(ev)[::-1] - [m["l1"], m["l2"]]).max())

    # --- 15-minute windows (on-ball + defensive events), players with >= 3 events
    for w in range(6):
        pts = []
        for p in players:
            if p["pos"] == "GK": continue
            n, xy = avg(p["cells"], [(w, "P"), (w, "D")])
            if n >= 3: pts.append(xy)
        if len(pts) >= 8:
            mm = shape_metrics(to_metric(np.array(pts)))
            results["windows"].append(dict(key=key, coach=coach, opp=opp, w=w, n=len(pts),
                **{k: float(mm[k]) for k in ("cx", "l1", "l2", "sd1", "sd2", "ratio", "angle", "hull",
                                             "tri_mean", "tri_max", "edge_mean", "width", "depth", "det")}))
    # --- phase split: on-ball (P) vs defensive (D) average positions of starters
    ph = {}
    for phase in "PD":
        pts = []
        for p in out:
            n, xy = avg(p["cells"], [(w, phase) for w in range(6)])
            if n >= (5 if phase == "P" else 3): pts.append(xy)
        if len(pts) >= 7:
            mm = shape_metrics(to_metric(np.array(pts)))
            ph[phase] = dict(n=len(pts), **{k: float(mm[k]) for k in ("cx", "l1", "l2", "sd1", "sd2", "hull", "tri_mean", "edge_mean")})
    results["phase"][key] = ph

# ----------------------------------------------------------------------------------
# 3. Comparison statistics
# ----------------------------------------------------------------------------------
W_ = results["windows"]
comp = {}
for k in ("cx", "l1", "l2", "sd1", "sd2", "ratio", "angle", "hull", "tri_mean", "tri_max", "edge_mean", "width", "depth"):
    a = np.array([r[k] for r in W_ if r["coach"] == "Arbeloa"])
    b = np.array([r[k] for r in W_ if r["coach"] == "Mourinho"])
    t, p = stats.ttest_ind(b, a, equal_var=False)
    u, pu = stats.mannwhitneyu(b, a, alternative="two-sided")
    comp[k] = dict(arb_mean=float(a.mean()), arb_sd=float(a.std(ddof=1)), mou_mean=float(b.mean()),
                   mou_sd=float(b.std(ddof=1)), n_arb=len(a), n_mou=len(b), t=float(t), p=float(p), p_mw=float(pu))
results["window_comparison"] = comp
pairs = {}
for k in ("cx", "l1", "l2", "sd1", "sd2", "ratio", "hull", "tri_mean", "tri_max", "edge_mean", "width", "depth"):
    d = []
    for opp in ("bar", "rso", "bet"):
        d.append(results["matches"][f"{opp}_mou"]["metrics"][k] - results["matches"][f"{opp}_arb"]["metrics"][k])
    pairs[k] = d
results["paired_diffs"] = pairs

json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)

# ----------------------------------------------------------------------------------
# 4. Figures
# ----------------------------------------------------------------------------------
def draw_pitch(ax, lw=0.6, col="#9aa39a"):
    ax.add_patch(Rectangle((0, 0), L, W, fill=True, fc=GRASS, ec=col, lw=lw, zorder=0))
    ax.plot([L/2, L/2], [0, W], color=col, lw=lw, zorder=0)
    ax.add_patch(Circle((L/2, W/2), 9.15, fill=False, ec=col, lw=lw, zorder=0))
    for x0, s in ((0, 1), (L, -1)):
        ax.add_patch(Rectangle((x0 if s == 1 else x0 - PA_D, pa_lo), PA_D, PA_W, fill=False, ec=col, lw=lw, zorder=0))
        ax.add_patch(Rectangle((x0 if s == 1 else x0 - GA_D, ga_lo), GA_D, GA_W, fill=False, ec=col, lw=lw, zorder=0))
    ax.set_xlim(-2, L + 2); ax.set_ylim(-2, W + 2); ax.set_aspect("equal"); ax.axis("off")

def ellipse(ax, m, color, nsd=1.0):
    ang = np.degrees(np.arctan2(m["v1"][1], m["v1"][0]))
    ax.add_patch(Ellipse((m["cx"], m["cy"]), 2*nsd*m["sd1"], 2*nsd*m["sd2"], angle=ang,
                         fill=False, ec=color, lw=1.2, ls="--", zorder=3))
    for v, s in ((m["v1"], m["sd1"]), (m["v2"], m["sd2"])):
        ax.annotate("", xy=(m["cx"] + v[0]*s, m["cy"] + v[1]*s), xytext=(m["cx"], m["cy"]),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0), zorder=4)

SHORT = {"Trent Alexander-Arnold": "Alex.-Arnold", "Aurélien Tchouaméni": "Tchouaméni", "Vinícius Júnior": "Vinícius",
         "Fran García": "F. García", "Gonzalo García": "G. García", "Bernardo Silva": "B. Silva", "Brahim Díaz": "Brahim"}
fig, axes = plt.subplots(3, 2, figsize=(3.5, 3.55))
for r, opp in enumerate(("bar", "rso", "bet")):
    for c, co in enumerate(("arb", "mou")):
        key = f"{opp}_{co}"; cf = configs[key]; ax = axes[r, c]; m = cf["m"]
        col = C_ARB if co == "arb" else C_MOU
        draw_pitch(ax, lw=0.35)
        P = cf["P"]
        for t in m["tris"]:
            tri = P[list(t) + [t[0]]]
            ax.fill(tri[:, 0], tri[:, 1], color=col, alpha=0.07, zorder=1)
            ax.plot(tri[:, 0], tri[:, 1], color=col, lw=0.35, alpha=0.85, zorder=2)
        ang = np.degrees(np.arctan2(m["v1"][1], m["v1"][0]))
        ax.add_patch(Ellipse((m["cx"], m["cy"]), 2*m["sd1"], 2*m["sd2"], angle=ang, fill=False, ec="#222", lw=0.6, ls="--", zorder=3))
        for v, sd in ((m["v1"], m["sd1"]), (m["v2"], m["sd2"])):
            ax.annotate("", xy=(m["cx"] + v[0]*sd, m["cy"] + v[1]*sd), xytext=(m["cx"], m["cy"]),
                        arrowprops=dict(arrowstyle="-|>", color="#222", lw=0.6, mutation_scale=4), zorder=4)
        ax.scatter(P[:, 0], P[:, 1], s=5, c=col, ec="white", lw=0.25, zorder=5)
        for (x, y), nm in zip(P, cf["names"]):
            ax.text(x, y - 1.6, SHORT.get(nm, nm.split()[-1]), ha="center", va="top", fontsize=3.4, zorder=6)
        meta = cf["meta"]
        ttl = f"{'Arbeloa' if co=='arb' else 'Mourinho'}: {meta['home']} {meta['score'].replace(' ','')} {meta['away']}"
        ax.set_title(ttl, fontsize=5.2, pad=1)
fig.tight_layout(pad=0.1, h_pad=0.25, w_pad=0.15)
fig.savefig(os.path.join(FIG, "fig_shapes.png")); plt.close(fig)

# Homography figure: residuals of naive scaling vs homography on landmarks
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.75))
for ax, pred, ttl in ((axs[0], pred_n, f"naive scaling\nRMSE {rmse_n:.2f} m"), (axs[1], pred_h, f"DLT homography\nRMSE {rmse_h:.2f} m")):
    draw_pitch(ax, lw=0.4)
    ax.scatter(dst[:, 0], dst[:, 1], s=8, c="k", zorder=3, label="true landmark")
    ax.scatter(pred[:, 0], pred[:, 1], s=8, facecolors="none", ec="#c8553d", lw=0.7, zorder=4, label="mapped")
    for a, b in zip(dst, pred):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#c8553d", lw=0.6, zorder=3)
    ax.set_title(ttl, fontsize=7, pad=1)
axs[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.02), ncol=2, fontsize=6, frameon=False)
fig.tight_layout(pad=0.2, w_pad=0.3)
fig.savefig(os.path.join(FIG, "fig_homography.png"), bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# Simulated broadcast view and its rectification
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.55), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]
def seg(p, q, n=40):
    return np.linspace(p, q, n)
lines = [seg((0, 0), (L, 0)), seg((L, 0), (L, W)), seg((L, W), (0, W)), seg((0, W), (0, 0)), seg((L/2, 0), (L/2, W)),
         seg((0, pa_lo), (PA_D, pa_lo)), seg((PA_D, pa_lo), (PA_D, pa_hi)), seg((PA_D, pa_hi), (0, pa_hi)),
         seg((L, pa_lo), (L-PA_D, pa_lo)), seg((L-PA_D, pa_lo), (L-PA_D, pa_hi)), seg((L-PA_D, pa_hi), (L, pa_hi))]
th = np.linspace(0, 2*np.pi, 80)
lines.append(np.c_[L/2 + 9.15*np.cos(th), W/2 + 9.15*np.sin(th)])
for ln in lines:
    im = apply_homography(Hcam, ln)
    ax.plot(im[:, 0], im[:, 1], color="#6b8f5e", lw=0.6)
demo = configs["bar_mou"]["P"]
imd = apply_homography(Hcam, demo)
ax.scatter(imd[:, 0], imd[:, 1], s=7, c=C_MOU, zorder=3)
ax.scatter(img_pts[vis, 0], img_pts[vis, 1], s=5, marker="x", c="k", lw=0.5, zorder=4)
ax.set_xlim(0, 1920); ax.set_ylim(1080, 0); ax.set_aspect("equal")
ax.set_xticks([]); ax.set_yticks([]); ax.set_title("simulated camera image (px)", fontsize=7, pad=1)
ax = axs[1]
draw_pitch(ax, lw=0.4)
Hrec, _ = fit_homography(img_pts[vis] + rng.normal(0, 1.0, img_pts[vis].shape), dst[vis])
rec = apply_homography(Hrec, imd)
ax.scatter(rec[:, 0], rec[:, 1], s=7, c=C_MOU, zorder=3)
ax.set_title("rectified with DLT (m)", fontsize=7, pad=1)
fig.tight_layout(pad=0.2, w_pad=0.3)
fig.savefig(os.path.join(FIG, "fig_camera.png"), bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# Window metrics figure
fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.9))
for ax, k, lab in ((axs[0], "cx", "centroid $\\bar{X}$ (m)"), (axs[1], "sd1", "$\\sqrt{\\lambda_1}$ (m)"),
                   (axs[2], "tri_mean", "mean Delaunay triangle area (m$^2$)")):
    for i, opp in enumerate(("bar", "rso", "bet")):
        for co, col, off in (("arb", C_ARB, -0.12), ("mou", C_MOU, 0.12)):
            v = [r[k] for r in W_ if r["key"] == f"{opp}_{co}"]
            ax.scatter(np.full(len(v), i + off) + rng.uniform(-0.05, 0.05, len(v)), v, s=9, c=col, alpha=0.75,
                       label=("Arbeloa" if co == "arb" else "Mourinho") if i == 0 else None)
            ax.plot([i + off - 0.09, i + off + 0.09], [np.mean(v)] * 2, color=col, lw=1.6)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Barcelona (A)", "R. Sociedad (H)", "R. Betis (A)"], fontsize=7)
    ax.set_ylabel(lab); ax.grid(axis="y", lw=0.3, alpha=0.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].legend(frameon=False, fontsize=7, loc="best")
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig(os.path.join(FIG, "fig_windows.png")); plt.close(fig)


# Phase figure: convex-hull (= total Delaunay) area on-ball vs defensive configuration
fig, ax = plt.subplots(figsize=(3.5, 1.65))
labels = ["Barcelona (A)", "R. Sociedad (H)", "R. Betis (A)"]
xs = np.arange(3)
for j, (co, col) in enumerate((("arb", C_ARB), ("mou", C_MOU))):
    for k, (ph, hatch, a) in enumerate((("P", None, 0.9), ("D", "////", 0.35))):
        vals = [results["phase"][f"{o}_{co}"][ph]["hull"] for o in ("bar", "rso", "bet")]
        off = -0.3 + 0.2 * (2 * j + k)
        ax.bar(xs + off, vals, width=0.19, color=col, alpha=a, hatch=hatch, ec=col, lw=0.5,
               label=f"{'Arbeloa' if co=='arb' else 'Mourinho'}, {'on-ball' if ph=='P' else 'defensive'}")
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7)
ax.set_ylabel("Delaunay area (m$^2$)")
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.grid(axis="y", lw=0.3, alpha=0.5); ax.set_ylim(0, 1900)
ax.legend(ncol=2, fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(FIG, "fig_phase.png")); plt.close(fig)

# Worked example numbers (bar_mou)
cf = configs["bar_mou"]; P = cf["P"]; m = cf["m"]
t0 = m["tris"][int(np.argmax(m["areas"]))]
worked = dict(players=[(nm, ps, float(x), float(y)) for nm, ps, (x, y) in zip(cf["names"], cf["pos"], P)],
              mean=P.mean(0).tolist(), S=m["S"].tolist(), tr=float(m["trace"]), det=float(m["det"]),
              l1=float(m["l1"]), l2=float(m["l2"]), v1=m["v1"].tolist(), v2=m["v2"].tolist(),
              tri=[cf["names"][i] for i in t0], tri_pts=P[list(t0)].tolist(), tri_area=float(m["areas"].max()),
              ntri=len(m["tris"]), hull=float(m["hull"]), tri_sum=float(m["tri_sum"]),
              nhull=len(m["hullpts"]))
json.dump(worked, open(os.path.join(OUT, "worked_bar_mou.json"), "w"), indent=1)

# ==================================================================================
# 5. Extended analyses (lines, Delaunay graph Laplacian, game state, robustness)
# ==================================================================================
ext = {}
def role(pos):
    if pos.startswith("D") and pos != "DMC": return "def"
    if pos.startswith("AM") or pos == "FW": return "att"
    return "mid"

# 5a. Line structure of the starters
lines = {}
for key, *_ in MATCHES:
    cf = configs[key]; P = cf["P"]; rl = [role(p) for p in cf["pos"]]
    get = lambda r: P[[i for i, x in enumerate(rl) if x == r]]
    D_, M_, A_ = get("def"), get("mid"), get("att")
    fb = P[[i for i, p in enumerate(cf["pos"]) if p in ("DR", "DL")]]
    cb = P[[i for i, p in enumerate(cf["pos"]) if p == "DC"]]
    lines[key] = dict(def_x=D_[:, 0].mean(), mid_x=M_[:, 0].mean(), att_x=A_[:, 0].mean(),
                      gap_dm=M_[:, 0].mean() - D_[:, 0].mean(), gap_ma=A_[:, 0].mean() - M_[:, 0].mean(),
                      length=A_[:, 0].mean() - D_[:, 0].mean(), back_width=D_[:, 1].max() - D_[:, 1].min(),
                      fb_adv=fb[:, 0].mean() - cb[:, 0].mean(), att_width=A_[:, 1].max() - A_[:, 1].min(),
                      n=(len(D_), len(M_), len(A_)))
ext["lines"] = lines

# 5b. Weighted Laplacian of the Delaunay graph: L = Deg - W, W_ij = 10 / d_ij on Delaunay edges
def laplacian_info(P, tris):
    n = len(P); W = np.zeros((n, n))
    for t in tris:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            w = 10.0 / np.linalg.norm(P[a] - P[b]); W[a, b] = W[b, a] = w
    Lp = np.diag(W.sum(1)) - W
    ev, V = np.linalg.eigh(Lp)
    deg = (W > 0).sum(1)
    fied = V[:, 1]
    return dict(fiedler=float(ev[1]), lam_max=float(ev[-1]), eig=ev.tolist(), deg=deg.tolist(),
                fvec=fied.tolist(), split=[int(x) for x in (fied > 0)])
lap = {}
for key, *_ in MATCHES:
    cf = configs[key]
    li = laplacian_info(cf["P"], cf["m"]["tris"])
    li["names"] = cf["names"]; li["pos"] = cf["pos"]
    lap[key] = li
ext["laplacian"] = lap

# 5c. Game state: Madrid pass share per window, goals; OLS width ~ share + coach (normal equations)
gs = {}
for r in open(os.path.join(RAW, "game_state.csv"), encoding="utf8").read().strip().split("\n")[1:]:
    k, goals, share = r.split(",")
    gs[k] = dict(goals=goals.split(), share=[float(x) for x in share.split(";")])
ext["game_state"] = gs
rows = []
for r in W_:
    rows.append((r["width"], r["sd2"], r["hull"], gs[r["key"]]["share"][r["w"]], 1.0 if r["coach"] == "Mourinho" else 0.0, r["key"], r["w"]))
y = np.array([x[0] for x in rows]); share = np.array([x[3] for x in rows]); mou = np.array([x[4] for x in rows])
X = np.c_[np.ones(len(y)), share, mou]
XtX = X.T @ X; Xty = X.T @ y
beta = np.linalg.solve(XtX, Xty)                       # normal equations
res = y - X @ beta; s2 = res @ res / (len(y) - 3)
se = np.sqrt(np.diag(s2 * np.linalg.inv(XtX)))
tval = beta / se; pval = 2 * stats.t.sf(np.abs(tval), len(y) - 3)
Q, R = np.linalg.qr(X); beta_qr = np.linalg.solve(R, Q.T @ y)   # same solution through QR
r_ws = stats.pearsonr(share, y)
ext["ols_width"] = dict(beta=beta.tolist(), se=se.tolist(), p=pval.tolist(), beta_qr=beta_qr.tolist(),
                        r2=float(1 - res @ res / ((y - y.mean()) @ (y - y.mean()))), n=len(y),
                        corr_share_width=float(r_ws[0]), corr_p=float(r_ws[1]),
                        share_mean_arb=float(share[mou == 0].mean()), share_mean_mou=float(share[mou == 1].mean()))

# 5d. Robustness of the window-width result and of the defensive compactness result
def window_widths(min_ev=3, min_pl=8, phases=("P", "D"), mapping="H", drop=None):
    a, b = [], []
    for key, opp, coach in MATCHES:
        if drop and key.startswith(drop): continue
        meta, players = load(key)
        for w in range(6):
            pts = []
            for p in players:
                if p["pos"] == "GK": continue
                n, xy = avg(p["cells"], [(w, ph) for ph in phases])
                if n >= min_ev: pts.append(xy)
            if len(pts) >= min_pl:
                Pm = to_metric(np.array(pts)) if mapping == "H" else np.array(pts) * np.array([L / 100, W / 100])
                wd = Pm[:, 1].max() - Pm[:, 1].min()
                (a if coach == "Arbeloa" else b).append(wd)
    a, b = np.array(a), np.array(b)
    return dict(n_a=len(a), n_b=len(b), arb=float(a.mean()), mou=float(b.mean()), diff=float(b.mean() - a.mean()),
                p=float(stats.ttest_ind(b, a, equal_var=False).pvalue))
rob = {"baseline": window_widths(), "naive_scaling": window_widths(mapping="N"),
       "min_events_2": window_widths(min_ev=2), "min_events_5": window_widths(min_ev=5),
       "min_players_7": window_widths(min_pl=7), "min_players_9": window_widths(min_pl=9),
       "onball_only": window_widths(phases=("P",)), "without_barcelona": window_widths(drop="bar"),
       "without_sociedad": window_widths(drop="rso"), "without_betis": window_widths(drop="bet")}
ext["robust_width"] = rob
def def_hull(min_ev):
    out = {}
    for key, *_ in MATCHES:
        meta, players = load(key)
        pts = []
        for p in players:
            if not p["start"] or p["pos"] == "GK": continue
            n, xy = avg(p["cells"], [(w, "D") for w in range(6)])
            if n >= min_ev: pts.append(xy)
        out[key] = float(shape_metrics(to_metric(np.array(pts)))["hull"]) if len(pts) >= 6 else None
    return out
ext["robust_def_hull"] = {str(k): def_hull(k) for k in (2, 3, 4)}
json.dump(ext, open(os.path.join(OUT, "extended.json"), "w"), indent=1, default=float)

# Figure 6: width per window through each match, with goals
fig, axs = plt.subplots(3, 1, figsize=(3.5, 3.3), sharex=True)
for ax, opp, ttl in zip(axs, ("bar", "rso", "bet"), ("Barcelona (A)", "Real Sociedad (H)", "Real Betis (A)")):
    for co, col, mk in (("arb", C_ARB, "o"), ("mou", C_MOU, "s")):
        key = f"{opp}_{co}"
        ws = [(r["w"], r["width"]) for r in W_ if r["key"] == key]
        ax.plot([7.5 + 15 * w for w, _ in ws], [v for _, v in ws], marker=mk, ms=3.5, lw=1.1, color=col,
                label="Arbeloa" if co == "arb" else "Mourinho")
        for g in gs[key]["goals"]:
            mnt, side = int(g[:-1]), g[-1]
            ax.axvline(mnt, color=col, lw=0.9, alpha=0.8, ls="-" if side == "R" else (0, (2, 2)), zorder=0)
    ax.set_title(ttl, fontsize=7.5, pad=1.5); ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_xlim(0, 100); ax.set_ylim(30, 58); ax.grid(lw=0.3, alpha=0.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_ylabel("width (m)", fontsize=7)
axs[-1].set_xlabel("match minute", fontsize=7)
axs[0].legend(frameon=False, fontsize=6.5, loc="lower left", ncol=2)
fig.tight_layout(pad=0.3, h_pad=0.4)
fig.savefig(os.path.join(FIG, "fig_timeline.png")); plt.close(fig)

# Figure 7: Fiedler vector split of the weighted Delaunay graph for the Sociedad pair
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.45))
for ax, key in zip(axs, ("rso_arb", "rso_mou")):
    cf = configs[key]; P = cf["P"]; li = lap[key]
    draw_pitch(ax, lw=0.4)
    for t in cf["m"]["tris"]:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            ax.plot(P[[a, b], 0], P[[a, b], 1], color="#888", lw=0.5, zorder=2)
    cols = ["#e09f3e" if s else "#335c67" for s in li["split"]]
    ax.scatter(P[:, 0], P[:, 1], s=12, c=cols, ec="white", lw=0.4, zorder=4)
    ax.set_title(f"{'Arbeloa' if key.endswith('arb') else 'Mourinho'}: $\\mu_2$ = {li['fiedler']:.2f}", fontsize=7, pad=1)
fig.tight_layout(pad=0.2, w_pad=0.3)
fig.savefig(os.path.join(FIG, "fig_fiedler.png"), bbox_inches="tight", pad_inches=0.02); plt.close(fig)



# ----------------------------------------------------------------------------------
# 6. Console summary
# ----------------------------------------------------------------------------------
def line(t=""):
    print(t)

line("=" * 78)
line("Same Opponents, Different Shapes - summary")
line("=" * 78)
line(f"Homography (DLT + SVD, {homog['n_corr']} landmarks): RMSE {rmse_h:.2f} m (naive scaling {rmse_n:.2f} m), "
     f"leave-one-out {homog['loo_rmse']:.2f} m")
line(f"Smallest singular value of A: {sv[-1]:.3f} (next {sv[-2]:.2f})")
line(f"Simulated broadcast camera, 1 px noise: mean back-projection error {sim['1.0']['mean']:.2f} m")
line("")
line(f"{'match':8s} {'coach':9s} {'score':6s} {'Xbar':>6s} {'lam1':>7s} {'lam2':>7s} {'theta':>6s} {'hull':>6s} {'Amax':>6s} {'mu2':>5s} ok")
for key, opp, coach in MATCHES:
    mm = results["matches"][key]; mt = mm["metrics"]
    ok = "yes" if mm["delaunay_agrees_scipy"] and mm["eig_check_maxdiff"] < 1e-9 else "NO"
    line(f"{key:8s} {coach:9s} {mm['meta']['score'].replace(' ', ''):6s} {mt['cx']:6.1f} {mt['l1']:7.1f} {mt['l2']:7.1f} "
         f"{mt['angle']:6.1f} {mt['hull']:6.0f} {mt['tri_max']:6.1f} {lap[key]['fiedler']:5.2f} {ok}")
line("")
c = comp["width"]
line(f"Window width: Arbeloa {c['arb_mean']:.1f} +/- {c['arb_sd']:.1f} m (n={c['n_arb']}), "
     f"Mourinho {c['mou_mean']:.1f} +/- {c['mou_sd']:.1f} m (n={c['n_mou']}), Welch p = {c['p']:.3f}")
o = ext["ols_width"]
line(f"OLS width ~ pass share + coach: coach effect {o['beta'][2]:.2f} m (SE {o['se'][2]:.2f}, p = {o['p'][2]:.3f}), R^2 = {o['r2']:.2f}")
line("Defensive convex hull (m^2), Arbeloa -> Mourinho:")
for opp in ("bar", "rso", "bet"):
    a = results["phase"][f"{opp}_arb"]["D"]["hull"]; b = results["phase"][f"{opp}_mou"]["D"]["hull"]
    line(f"  {opp}: {a:7.0f} -> {b:7.0f}  ({100 * (b - a) / a:+.0f}%)")
line("")
line(f"Results written to {os.path.relpath(OUT, ROOT)}/ and figures to {os.path.relpath(FIG, ROOT)}/")
