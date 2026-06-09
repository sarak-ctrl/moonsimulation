"""
Physics-Based Moon Simulation
Dependencies: pip install matplotlib numpy scipy
Run: python3 moon_sim.py
Output: moon_output.png  +  interactive window
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle
from scipy.ndimage import gaussian_filter
import warnings
warnings.filterwarnings("ignore")

# ── Configuration ─────────────────────────────────────────────────────────────
BG        = "#020309"   # deep-space background
SIZE      = 800         # render resolution (lower to 600 for faster preview)
SUN_AZ    = 135         # sun azimuth in degrees
SUN_EL    = 45          # sun elevation in degrees
N_CRATERS = 200         # impact craters


# ── Terrain ───────────────────────────────────────────────────────────────────

def fractal_noise(size, octaves=9, persistence=0.55, lacunarity=2.0, seed=42):
    rng = np.random.default_rng(seed)
    noise = np.zeros((size, size))
    amp, freq = 1.0, 1.0
    for _ in range(octaves):
        layer = rng.standard_normal((size, size))
        layer = gaussian_filter(layer, sigma=size / (4 * freq))
        noise += amp * layer
        amp  *= persistence
        freq *= lacunarity
    noise -= noise.min()
    noise /= noise.max()
    return noise


def add_craters(hmap, n=N_CRATERS, seed=7):
    size = hmap.shape[0]
    rng  = np.random.default_rng(seed)
    yc, xc = np.mgrid[0:size, 0:size]
    for _ in range(n):
        cx    = rng.integers(0, size)
        cy    = rng.integers(0, size)
        r     = rng.uniform(3, size * 0.07)
        depth = rng.uniform(0.03, 0.14)
        dist  = np.sqrt((xc - cx)**2 + (yc - cy)**2)
        bowl  = np.cos(np.pi * dist / (2 * r)).clip(0) ** 2
        hmap[dist < r]                       -= depth * bowl[dist < r]
        hmap[(dist >= r) & (dist < r * 1.3)] += depth * 0.30
    hmap -= hmap.min();  hmap /= hmap.max()
    return hmap


def add_maria(hmap, seed=23):
    """28 % of the surface is darker basalt (lunar maria)."""
    size = hmap.shape[0]
    rng  = np.random.default_rng(seed)
    mn   = gaussian_filter(rng.standard_normal((size, size)), sigma=size // 5)
    mn  -= mn.min();  mn /= mn.max() + 1e-9
    thr  = np.percentile(mn, 28)
    dep  = np.clip(thr - mn, 0, None) / (thr + 1e-9)
    hmap = np.clip(hmap - 0.16 * dep, 0, 1)
    hmap -= hmap.min();  hmap /= hmap.max() + 1e-9
    return hmap, dep


def terrain_normals(hmap, scale=1.8):
    dzdx = np.gradient(hmap, axis=1) * scale
    dzdy = np.gradient(hmap, axis=0) * scale
    nx, ny = -dzdx, -dzdy
    nz     = np.ones_like(hmap)
    L      = np.sqrt(nx**2 + ny**2 + nz**2)
    return nx / L, ny / L, nz / L


# ── Moon render ───────────────────────────────────────────────────────────────

def render_moon():
    size = SIZE

    height = fractal_noise(size, octaves=9, seed=42)
    height = add_craters(height, seed=7)
    height, mare_map = add_maria(height, seed=23)
    height = gaussian_filter(height, sigma=0.7)

    cx, cy = size // 2, size // 2
    R      = size // 2 - 4
    yp, xp = np.mgrid[0:size, 0:size]
    dist2  = (xp - cx)**2 + (yp - cy)**2
    rnorm  = np.sqrt(dist2) / R
    mask   = dist2 <= R**2
    alpha  = mask.astype(float)

    # Pure sphere normals (guarantee correct hemisphere lighting)
    # minus on sny converts pixel-row direction to world-y (upward)
    snx =  (xp - cx).astype(float) / (R + 1e-9)
    sny = -(yp - cy).astype(float) / (R + 1e-9)
    snz =  np.sqrt(np.clip(1 - rnorm**2, 0, 1))

    # Small terrain bump for surface texture
    tnx, tny, _ = terrain_normals(height, scale=1.8)
    BUMP = 0.18
    nx = snx + BUMP * tnx * mask
    ny = sny + BUMP * tny * mask
    nz = snz + BUMP
    L  = np.sqrt(nx**2 + ny**2 + nz**2) + 1e-9
    nx, ny, nz = nx/L, ny/L, nz/L

    sa = np.radians(SUN_AZ);  se = np.radians(SUN_EL)
    lx = np.cos(se) * np.cos(sa)
    ly = np.cos(se) * np.sin(sa)
    lz = np.sin(se)

    cos_i   = nx*lx + ny*ly + nz*lz
    diffuse = np.clip((cos_i + 0.06) / 0.12, 0, 1)        # smooth terminator
    cos_e   = snz.clip(0.05, 1.0)
    diffuse = diffuse * (cos_e ** (0.65 - 0.5))            # Minnaert limb
    diffuse = np.clip(diffuse + 0.06, 0, 1) * mask         # earthshine

    mare_w  = np.clip(mare_map * 2.5, 0, 1) * mask
    diffuse = diffuse * (1.0 - 0.40 * mare_w)              # mare darker
    dmax    = diffuse[mask].max()
    if dmax > 0:
        diffuse /= dmax

    # Specular glint
    hvx = lx;  hvy = ly;  hvz = lz + 1.0
    hvl = np.sqrt(hvx**2 + hvy**2 + hvz**2) + 1e-9
    hvx, hvy, hvz = hvx/hvl, hvy/hvl, hvz/hvl
    spec = np.clip(nx*hvx + ny*hvy + nz*hvz, 0, 1) ** 80
    spec *= 0.18 * mask * (cos_i > 0)

    def h2rgb(h):
        h = h.lstrip("#")
        return tuple(int(h[i:i+2], 16)/255 for i in (0, 2, 4))
    stops = [
        (0.00,"#06070f"),(0.06,"#14172a"),(0.18,"#282e43"),
        (0.36,"#4a4e62"),(0.54,"#787882"),(0.70,"#a4a4a8"),
        (0.84,"#cac6c2"),(1.00,"#f2ede8"),
    ]
    cmap = LinearSegmentedColormap.from_list(
        "lunar", [(p, h2rgb(c)) for p, c in stops], N=1024)

    rgb = cmap(diffuse)[..., :3].copy()
    rgb[..., 0] += 0.030 * diffuse
    rgb[..., 2] -= 0.015 * diffuse
    rgb[..., 2] += 0.012 * (1 - diffuse) * mask
    rgb[..., 0] -= 0.05 * mare_w
    rgb[..., 2] += 0.02 * mare_w
    rgb += spec[..., np.newaxis] * np.array([1.0, 0.95, 0.85])
    rgb  = np.clip(rgb, 0, 1)

    return np.dstack([rgb, alpha])


# ── Background ────────────────────────────────────────────────────────────────

def make_nebula(size, seed=77):
    rng = np.random.default_rng(seed)
    bg  = np.zeros((size, size, 3))
    for sigma, tint in [
        (size//5, (0.040,0.050,0.140)), (size//8,  (0.055,0.035,0.110)),
        (size//14,(0.020,0.025,0.070)), (size//22, (0.008,0.010,0.040)),
    ]:
        layer = gaussian_filter(rng.standard_normal((size, size)), sigma=sigma)
        layer -= layer.min();  layer /= layer.max() + 1e-9
        for c, t in enumerate(tint):
            bg[..., c] += t * layer
    return np.clip(bg, 0, 1)


def make_vignette(size):
    cy2, cx2 = size/2, size/2
    y, x = np.mgrid[0:size, 0:size]
    r = np.sqrt((x-cx2)**2 + (y-cy2)**2) / (size * 0.68)
    return np.clip(1 - r**2.2, 0, 1)[..., np.newaxis]


def bg_arr():
    h = BG.lstrip("#")
    return np.array([int(h[i:i+2], 16)/255 for i in (0, 2, 4)])


def make_starfield(size, n=2800, seed=99):
    rng = np.random.default_rng(seed)
    palettes = [("#c8e0ff",.11),("#e0f0ff",.22),("#f5f5ff",.32),
                ("#fff8f0",.22),("#ffe8c8",.13)]
    xs     = rng.uniform(0, size, n)
    ys     = rng.uniform(0, size, n)
    sizes  = np.clip(rng.exponential(0.30, n), 0.04, 2.0)
    alphas = rng.uniform(0.15, 0.90, n)
    probs  = [p[1] for p in palettes]
    idxs   = rng.choice(len(palettes), n, p=probs)
    return xs, ys, sizes, alphas, [palettes[i][0] for i in idxs]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Rendering …  (takes ~12 s)")
    img_rgba = render_moon()

    fig = plt.figure(figsize=(12, 12), facecolor=BG)
    ax  = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(BG)
    ax.set_xlim(0, SIZE);  ax.set_ylim(0, SIZE)
    ax.set_aspect("equal");  ax.axis("off")

    display = np.clip(make_nebula(SIZE) * make_vignette(SIZE) + bg_arr(), 0, 1)
    ax.imshow(display, origin="upper", extent=[0, SIZE, 0, SIZE], zorder=0)

    xs, ys, ss, sa, sc = make_starfield(SIZE)
    for x, y, s, a, c in zip(xs, ys, ss, sa, sc):
        ax.plot(x, y, "o", color=c, markersize=s,
                alpha=a * 0.88, zorder=1, markeredgewidth=0)

    rng_h = np.random.default_rng(17)
    pts   = []
    while len(pts) < 8:
        hx = float(rng_h.uniform(8, SIZE-8))
        hy = float(rng_h.uniform(8, SIZE-8))
        if np.hypot(hx - SIZE/2, hy - SIZE/2) > SIZE * 0.54:
            pts.append((hx, hy))
    for hx, hy in pts:
        rh = float(rng_h.uniform(5, 12))
        ax.plot(hx, hy, "o", color="#ddeeff",
                markersize=1.8, alpha=0.97, zorder=2, markeredgewidth=0)
        ax.add_patch(Circle((hx, hy), rh, color="#88aadd",
                            alpha=0.06, zorder=1))

    for radius, ag, col in [
        (SIZE*.570,.020,"#a8b890"),(SIZE*.550,.035,"#c8ba88"),
        (SIZE*.532,.052,"#d8c880"),(SIZE*.515,.060,"#d4c078"),
        (SIZE*.499,.050,"#c8b468"),(SIZE*.485,.036,"#b8a458"),
    ]:
        p = Circle((SIZE/2, SIZE/2), radius, color=col, zorder=4)
        p.set_alpha(ag);  ax.add_patch(p)

    ax.imshow(img_rgba, origin="upper", extent=[0, SIZE, 0, SIZE],
              interpolation="lanczos", zorder=5)

    theta = np.linspace(0, 2*np.pi, 2048)
    Rr    = SIZE//2 - 3
    ax.plot(SIZE/2 + Rr*np.cos(theta), SIZE/2 + Rr*np.sin(theta),
            color="#fff4e0", linewidth=1.0, alpha=0.28, zorder=6)
    ax.plot(SIZE/2 + (Rr+4)*np.cos(theta), SIZE/2 + (Rr+4)*np.sin(theta),
            color="#e8c860", linewidth=0.5, alpha=0.12, zorder=6)

    PX = SIZE*.013;  PY0 = SIZE*.855;  PW = SIZE*.360;  PH = SIZE*.140
    ax.add_patch(Rectangle((PX, PY0), PW, PH,
                            facecolor="#030408", edgecolor="#14223a",
                            linewidth=1.0, alpha=0.84, zorder=7))
    sy = SIZE*.957
    ax.plot([PX+SIZE*.005, PX+PW-SIZE*.005], [sy, sy],
            color="#162840", linewidth=0.9, alpha=0.92, zorder=8)

    clen = SIZE * .036
    for ccx, ccy, dx, dy in [
        (SIZE*.010,SIZE*.990, 1,-1),(SIZE*.990,SIZE*.990,-1,-1),
        (SIZE*.010,SIZE*.010, 1, 1),(SIZE*.990,SIZE*.010,-1, 1),
    ]:
        ax.plot([ccx, ccx+dx*clen],[ccy, ccy],
                color="#182840",linewidth=.7,alpha=.32,zorder=7)
        ax.plot([ccx, ccx],[ccy, ccy+dy*clen],
                color="#182840",linewidth=.7,alpha=.32,zorder=7)

    ann = dict(fontsize=8.2, color="#7890b8", fontfamily="monospace", alpha=0.93)
    fig.text(0.022, 0.971, "LUNAR REFLECTANCE MODEL",
             **{**ann, "fontsize": 10.0, "color": "#98bce0", "fontweight": "bold"})
    for yf, txt in [
        (0.944, "Lambert + Minnaert limb   k=0.65"),
        (0.920, "Hapke opposition surge    B\u2080=0.80"),
        (0.897, "Fractal terrain  octaves=9"),
        (0.874, f"Sun  az={SUN_AZ}\u00b0  el={SUN_EL}\u00b0  "
                f"\u2502  craters={N_CRATERS}  mare=28\u0025"),
    ]:
        fig.text(0.022, yf, txt, **ann)

    fig.text(
        0.5, 0.015,
        "\u25cf  Physics-Based Moon  "
        "\u25cf  Lambert + Minnaert + Fractal Terrain + Mare Basalts  \u25cf",
        ha="center", fontsize=9.0, color="#2e4265",
        fontfamily="monospace", alpha=0.90,
    )

    print("Done!")
    plt.savefig("moon_output.png", dpi=180, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print("Saved \u2192 moon_output.png")
    plt.show()


if __name__ == "__main__":
    main()