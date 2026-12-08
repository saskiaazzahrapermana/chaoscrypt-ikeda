"""
chaos_analysis.py - Analisis numerik dinamika Ikeda Map
=======================================================

Peta Ikeda yang dipakai ChaosCrypt (u = mu):

    t        = 0.4 - 6 / (1 + x^2 + y^2)
    x[n+1]   = 1 + u (x cos t - y sin t)
    y[n+1]   =     u (x sin t + y cos t)

Isi modul:
    1. jacobian            : matriks Jacobian analitik dari peta Ikeda
    2. lyapunov_spectrum   : eksponen Lyapunov (metode QR / Gram-Schmidt + Jacobian)
    3. bifurcation_data    : data diagram bifurkasi
    4. fixed_points        : titik tetap dengan Newton-Raphson + uji kestabilan
    5. uji enkripsi        : sensitivitas kunci, entropi, korelasi, NPCR, UACI
    6. compare_across_u    : membandingkan semua metrik di beberapa nilai u

Catatan: det J = u^2 untuk semua (x, y), sehingga lambda1 + lambda2 = 2 ln(u).
Identitas ini dipakai sebagai cek kebenaran hitungan Lyapunov.
"""

from dataclasses import replace

import numpy as np

import chaos_core as core
from chaos_core import Key, keystream

# ----------------------------------------------------------------------
# 1. PETA & JACOBIAN
# ----------------------------------------------------------------------


def step(x, y, u):
    """Satu iterasi peta Ikeda (skalar atau array)."""
    t = 0.4 - 6.0 / (1.0 + x * x + y * y)
    c, s = np.cos(t), np.sin(t)
    return 1.0 + u * (x * c - y * s), u * (x * s + y * c)


def jacobian(x, y, u):
    """Matriks Jacobian J = d(x',y')/d(x,y) -> (a, b, c, d) dengan J = [[a, b], [c, d]].

    Turunan memakai dt/dx = 12x/(1+r^2)^2 dan dt/dy = 12y/(1+r^2)^2.
    Berlaku untuk skalar maupun array.
    """
    r2 = x * x + y * y
    t = 0.4 - 6.0 / (1.0 + r2)
    tx = 12.0 * x / (1.0 + r2) ** 2
    ty = 12.0 * y / (1.0 + r2) ** 2
    c, s = np.cos(t), np.sin(t)
    A = x * s + y * c      # = -d(xc - ys)/dt
    B = x * c - y * s
    a = u * (c - tx * A)
    b = u * (-s - ty * A)
    cc = u * (s + tx * B)
    d = u * (c + ty * B)
    return a, b, cc, d


def jacobian_numeric(x, y, u, h=1e-6):
    """Jacobian beda hingga (central difference) - hanya untuk memeriksa jacobian()."""
    fx1, fy1 = step(x + h, y, u)
    fx0, fy0 = step(x - h, y, u)
    gx1, gy1 = step(x, y + h, u)
    gx0, gy0 = step(x, y - h, u)
    return np.array([[(fx1 - fx0) / (2 * h), (gx1 - gx0) / (2 * h)],
                     [(fy1 - fy0) / (2 * h), (gy1 - gy0) / (2 * h)]])


# ----------------------------------------------------------------------
# 2. EKSPONEN LYAPUNOV
# ----------------------------------------------------------------------


def lyapunov_spectrum(u_vals, n=4000, n_trans=500, x0=0.1, y0=0.1):
    """Eksponen Lyapunov (lambda1 >= lambda2) untuk tiap nilai u.

    Metode: dua vektor singgung dievolusikan dengan Jacobian di sepanjang orbit,
    lalu diortonormalkan tiap langkah (Gram-Schmidt = dekomposisi QR).
        lambda_i = (1/n) * sum ln(panjang vektor ke-i sebelum dinormalkan)
    Vektorisasi atas u, jadi ratusan nilai u dihitung sekaligus.
    Mengembalikan array (len(u), 2).
    """
    u = np.atleast_1d(np.asarray(u_vals, dtype=float))
    x = np.full_like(u, x0)
    y = np.full_like(u, y0)
    for _ in range(n_trans):
        x, y = step(x, y, u)

    v1 = np.stack([np.ones_like(u), np.zeros_like(u)], axis=1)
    v2 = np.stack([np.zeros_like(u), np.ones_like(u)], axis=1)
    s1 = np.zeros_like(u)
    s2 = np.zeros_like(u)
    for _ in range(n):
        a, b, c, d = jacobian(x, y, u)
        w1 = np.stack([a * v1[:, 0] + b * v1[:, 1], c * v1[:, 0] + d * v1[:, 1]], axis=1)
        w2 = np.stack([a * v2[:, 0] + b * v2[:, 1], c * v2[:, 0] + d * v2[:, 1]], axis=1)
        n1 = np.maximum(np.linalg.norm(w1, axis=1), 1e-300)
        v1 = w1 / n1[:, None]
        w2 = w2 - (w2 * v1).sum(axis=1, keepdims=True) * v1
        n2 = np.maximum(np.linalg.norm(w2, axis=1), 1e-300)
        v2 = w2 / n2[:, None]
        s1 += np.log(n1)
        s2 += np.log(n2)
        x, y = step(x, y, u)
    lam = np.stack([s1, s2], axis=1) / n
    return np.sort(lam, axis=1)[:, ::-1]


def lyapunov_max(u_vals, **kw):
    """Hanya eksponen terbesar."""
    return lyapunov_spectrum(u_vals, **kw)[:, 0]


def regime(lam1, tol=0.01):
    """Klasifikasi perilaku dari eksponen Lyapunov terbesar."""
    if lam1 > tol:
        return "chaos"
    if lam1 < -tol:
        return "periodik / konvergen"
    return "batas (kuasi-periodik / bifurkasi)"


# ----------------------------------------------------------------------
# 3. DIAGRAM BIFURKASI
# ----------------------------------------------------------------------


def bifurcation_data(u_min=0.3, u_max=1.0, n_u=500, n_trans=400, n_keep=150, x0=0.1, y0=0.1):
    """Diagram bifurkasi: nilai x orbit (setelah transient) untuk tiap u."""
    u = np.linspace(u_min, u_max, n_u)
    uu, xx = core.bifurcation(u, n_trans=n_trans, n_keep=n_keep, x0=x0, y0=y0)
    return u, uu, xx


# ----------------------------------------------------------------------
# 4. TITIK TETAP (NEWTON-RAPHSON) & KESTABILAN
# ----------------------------------------------------------------------


def newton_fixed_point(u, p0, tol=1e-13, max_iter=60):
    """Newton-Raphson untuk G(p) = F(p) - p = 0, dengan J_G = J_F - I.

    Mengembalikan (p, konvergen, riwayat), riwayat = [(iterasi, x, y, |G|), ...].
    """
    p = np.array(p0, dtype=float)
    hist = []
    for it in range(max_iter):
        fx, fy = step(p[0], p[1], u)
        g = np.array([fx - p[0], fy - p[1]])
        hist.append((it, p[0], p[1], float(np.linalg.norm(g))))
        a, b, c, d = jacobian(p[0], p[1], u)
        JG = np.array([[a - 1.0, b], [c, d - 1.0]])
        try:
            dp = np.linalg.solve(JG, -g)
        except np.linalg.LinAlgError:
            return p, False, hist
        p = p + dp
        if not np.all(np.isfinite(p)):
            return p, False, hist
        if np.linalg.norm(dp) < tol:
            fx, fy = step(p[0], p[1], u)
            res = float(np.hypot(fx - p[0], fy - p[1]))
            hist.append((it + 1, p[0], p[1], res))
            return p, res < 1e-9, hist
    return p, False, hist


def classify_fixed_point(eigs, tol=1e-9):
    """Jenis titik tetap dari nilai eigen Jacobian-nya."""
    m = np.abs(eigs)
    complex_pair = np.abs(eigs.imag).max() > tol
    if np.all(m < 1 - tol):
        return "stabil (spiral)" if complex_pair else "stabil (node)"
    if np.all(m > 1 + tol):
        return "tak stabil (spiral)" if complex_pair else "tak stabil (node)"
    if m.min() < 1 < m.max():
        return "pelana (saddle) - tak stabil"
    return "batas kestabilan"


def fixed_points(u, grid_x=(-1.0, 3.0), grid_y=(-3.0, 3.0), n_grid=15):
    """Cari semua titik tetap Ikeda Map dengan Newton-Raphson dari banyak tebakan awal.

    Mengembalikan list dict: x, y, eigen (kompleks), |eigen|, jenis, stabil.
    """
    found = []
    for gx in np.linspace(*grid_x, n_grid):
        for gy in np.linspace(*grid_y, n_grid):
            p, ok, _ = newton_fixed_point(u, (gx, gy))
            if not ok:
                continue
            if any(np.hypot(p[0] - q["x"], p[1] - q["y"]) < 1e-7 for q in found):
                continue
            a, b, c, d = jacobian(p[0], p[1], u)
            eig = np.linalg.eigvals(np.array([[a, b], [c, d]]))
            kind = classify_fixed_point(eig)
            found.append({"x": float(p[0]), "y": float(p[1]), "eigen": eig,
                          "modulus": np.abs(eig), "jenis": kind,
                          "stabil": bool(np.all(np.abs(eig) < 1))})
    found.sort(key=lambda r: (r["x"], r["y"]))
    return found


# ----------------------------------------------------------------------
# 5. UJI KUALITAS ENKRIPSI
# ----------------------------------------------------------------------


def sample_image(size=192):
    """Citra uji sintetis (gradien + bentuk) bila pengguna belum mengunggah foto."""
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[..., 0] = (xx * 255 // (size - 1)).astype(np.uint8)
    img[..., 1] = (yy * 255 // (size - 1)).astype(np.uint8)
    img[..., 2] = 90
    cx = cy = size // 2
    img[(xx - cx) ** 2 + (yy - cy) ** 2 < (size // 4) ** 2] = (240, 220, 60)
    img[size // 8: size // 8 + 14, size // 8: size - size // 8] = (20, 20, 20)
    return img


def xor_cipher(arr, key: Key):
    """Enkripsi = dekripsi: XOR dengan keystream Ikeda."""
    ks = keystream(arr.size, key).reshape(arr.shape)
    return np.bitwise_xor(arr, ks)


def npcr_uaci(c1, c2):
    """NPCR dan UACI (dalam %). Ideal citra 8-bit: NPCR = 99.6094, UACI = 33.4635."""
    c1 = np.asarray(c1)
    c2 = np.asarray(c2)
    npcr = float((c1 != c2).mean() * 100.0)
    uaci = float((np.abs(c1.astype(np.int32) - c2.astype(np.int32)) / 255.0).mean() * 100.0)
    return npcr, uaci


METHODS = ("dasar", "diperkuat")


def cipher_fns(method="dasar"):
    """(fungsi enkripsi, fungsi dekripsi) untuk metode 'dasar' (XOR, UTS) atau 'diperkuat'
    (nonce + permutasi + difusi, chaoscrypt_v2). Keduanya mengambil/ mengembalikan array ber-shape sama."""
    if method == "dasar":
        return xor_cipher, xor_cipher
    import chaoscrypt_v2 as v2
    return (lambda a, k: v2.encrypt_core(a, k)), (lambda c, k: v2.decrypt_core(c, k))


def key_sensitivity(arr, key: Key, deltas=(1e-6, 1e-10, 1e-12, 1e-14, 1e-16),
                    params=("x0", "y0", "mu"), method="dasar"):
    """Enkripsi dengan kunci benar, dekripsi dengan kunci yang digeser sedikit.

    Tiap baris: parameter, delta, % piksel yang kembali benar, NPCR terhadap citra asli,
    dan apakah dekripsi berhasil identik.
    """
    enc, dec_fn = cipher_fns(method)
    cipher = enc(arr, key)
    rows = []
    for p in params:
        for d in deltas:
            wrong = replace(key, **{p: getattr(key, p) + d})
            dec = dec_fn(cipher, wrong)
            same = float((dec == arr).mean() * 100.0)
            npcr, uaci = npcr_uaci(dec, arr)
            rows.append({"parameter": p, "delta": d, "piksel_benar_%": same,
                         "NPCR_vs_asli_%": npcr, "UACI_vs_asli_%": uaci,
                         "dekripsi_berhasil": bool(np.array_equal(dec, arr))})
    return rows


def plaintext_sensitivity(arr, key: Key, method="dasar"):
    """Ubah SATU piksel citra asli, enkripsi keduanya dengan kunci sama, bandingkan.

    Pada cipher aliran XOR hasilnya ~0 %: ini keterbatasan bawaan (tidak ada difusi),
    bukan kesalahan hitung.
    """
    mod = arr.copy()
    h, w = arr.shape[:2]
    mod[h // 2, w // 2, 0] ^= 1
    enc, _ = cipher_fns(method)
    return npcr_uaci(enc(arr, key), enc(mod, key))


def image_metrics(plain, cipher):
    """Entropi dan korelasi piksel (kanal R) untuk citra asli vs sandi."""
    out = {
        "entropi_asli": core.entropy_from_hist(np.bincount(plain.ravel(), minlength=256)),
        "entropi_sandi": core.entropy_from_hist(np.bincount(cipher.ravel(), minlength=256)),
    }
    cp, _ = core.image_corr(plain[..., 0])
    cc, _ = core.image_corr(cipher[..., 0])
    for k in ("H", "V", "D"):
        out[f"corr_{k}_asli"] = cp[k]
        out[f"corr_{k}_sandi"] = cc[k]
    return out


# ----------------------------------------------------------------------
# 6. PERBANDINGAN DI BEBERAPA NILAI u
# ----------------------------------------------------------------------


def compare_across_u(arr, u_list, base_key: Key, delta=1e-10, method="dasar"):
    """Untuk tiap u: Lyapunov, regime, entropi, korelasi, NPCR & UACI sensitivitas kunci.

    NPCR/UACI dihitung antara dua citra sandi dari kunci yang x0-nya berbeda `delta`.
    """
    enc, _ = cipher_fns(method)
    lams = lyapunov_spectrum(np.asarray(u_list, dtype=float))
    rows = []
    for u, lam in zip(u_list, lams):
        key = replace(base_key, mu=float(u))
        c1 = enc(arr, key)
        c2 = enc(arr, replace(key, x0=key.x0 + delta))
        npcr, uaci = npcr_uaci(c1, c2)
        npcr_p, uaci_p = plaintext_sensitivity(arr, key, method)
        m = image_metrics(arr, c1)
        rows.append({"u": float(u), "lyapunov_1": float(lam[0]), "lyapunov_2": float(lam[1]),
                     "perilaku": regime(lam[0]), "entropi": m["entropi_sandi"],
                     "corr_H": m["corr_H_sandi"], "corr_V": m["corr_V_sandi"],
                     "corr_D": m["corr_D_sandi"], "NPCR_%": npcr, "UACI_%": uaci,
                     "NPCR_citra_%": npcr_p, "UACI_citra_%": uaci_p})
    return rows


def compare_methods(arr, key: Key, delta=1e-10):
    """Metode dasar (UTS) vs diperkuat (UAS) pada kunci yang sama."""
    rows = []
    for method in METHODS:
        enc, dec = cipher_fns(method)
        c = enc(arr, key)
        c_k = enc(arr, replace(key, x0=key.x0 + delta))
        npcr_k, uaci_k = npcr_uaci(c, c_k)
        npcr_p, uaci_p = plaintext_sensitivity(arr, key, method)
        wrong = dec(c, replace(key, x0=key.x0 + delta))
        m = image_metrics(arr, c)
        rows.append({"metode": method, "entropi": m["entropi_sandi"], "corr_H": m["corr_H_sandi"],
                     "corr_V": m["corr_V_sandi"], "corr_D": m["corr_D_sandi"],
                     "NPCR_kunci_%": npcr_k, "UACI_kunci_%": uaci_k,
                     "NPCR_citra_%": npcr_p, "UACI_citra_%": uaci_p,
                     "piksel_benar_kunci_salah_%": float((wrong == arr).mean() * 100.0)})
    return rows


def key_quality(key: Key, n=3000):
    """Eksponen Lyapunov terbesar untuk kunci yang dipakai (memakai x0, y0 kunci itu)."""
    lam = lyapunov_spectrum(key.mu, n=n, n_trans=max(key.transient, 300), x0=key.x0, y0=key.y0)[0]
    return float(lam[0]), regime(lam[0])
