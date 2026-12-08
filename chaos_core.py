"""
chaos_core.py  -  Mesin enkripsi multimedia berbasis Ikeda Map
================================================================

Pengembangan dari tugas "Enkripsi & Deskripsi Citra Chaos".

Ide dasar (sama seperti tugas sebelumnya):
    1. Iterasi Ikeda map dari kunci (mu, x0, y0)
    2. Buang transient, lalu ubah (x, y) menjadi byte 0-255
    3. XOR byte data dengan keystream  ->  XOR kedua kali = data asli

Pengembangan:
    - Kunci menjadi input (bukan hardcode)
    - Mendukung GAMBAR, SUARA (WAV) dan VIDEO
    - Video: tiap frame memakai kunci turunan berbeda (keystream tidak dipakai ulang)
    - Metrik analisis: entropi, korelasi, sensitivitas kunci, waktu, throughput
    - Analisis dinamika chaos: atraktor, diagram bifurkasi, eksponen Lyapunov
"""

import hashlib
import math
import time
import wave
from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image

try:
    import cv2
    HAS_CV2 = True
except Exception:  # pragma: no cover
    cv2 = None
    HAS_CV2 = False

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        """Pengganti njit bila numba tidak terpasang (jalan lebih lambat)."""
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f


# ======================================================================
# 1. KUNCI & KEYSTREAM
# ======================================================================

@dataclass(frozen=True)
class Key:
    mu: float = 0.9
    x0: float = 0.1
    y0: float = 0.1
    transient: int = 100


@njit(cache=True)
def _ikeda_bytes(n, mu, x0, y0, transient):
    """Bangkitkan n byte keystream dari Ikeda map.

    x[k+1] = 1 + mu * (x cos t - y sin t)
    y[k+1] =     mu * (x sin t + y cos t)
    t      = 0.4 - 6 / (1 + x^2 + y^2)
    """
    out = np.empty(n, dtype=np.uint8)
    x = x0
    y = y0
    for i in range(transient + n):
        if i >= transient:
            kx = int(math.floor(abs(x) * 1e14)) & 255
            ky = int(math.floor(abs(y) * 1e14)) & 255
            out[i - transient] = kx ^ ky
        t = 0.4 - 6.0 / (1.0 + x * x + y * y)
        xn = 1.0 + mu * (x * math.cos(t) - y * math.sin(t))
        y = mu * (x * math.sin(t) + y * math.cos(t))
        x = xn
    return out


def keystream(n, key: Key) -> np.ndarray:
    return _ikeda_bytes(int(n), float(key.mu), float(key.x0),
                        float(key.y0), int(key.transient))


def frame_key(key: Key, idx: int) -> Key:
    """Kunci turunan untuk frame ke-idx (SHA-256 dari kunci utama + nomor frame)."""
    h = hashlib.sha256(f"{key.mu!r}|{key.x0!r}|{key.y0!r}|{idx}".encode()).digest()
    a = int.from_bytes(h[:8], "big") / 2.0 ** 64
    b = int.from_bytes(h[8:16], "big") / 2.0 ** 64
    return Key(key.mu, a, b, key.transient)


# ======================================================================
# 2. ANALISIS DINAMIKA CHAOS
# ======================================================================

def _step(x, y, mu):
    t = 0.4 - 6.0 / (1.0 + x * x + y * y)
    c, s = np.cos(t), np.sin(t)
    return 1.0 + mu * (x * c - y * s), mu * (x * s + y * c)


def attractor(key: Key, n=12000):
    """Titik-titik atraktor Ikeda (setelah transient dibuang)."""
    x, y = key.x0, key.y0
    xs, ys = np.empty(n), np.empty(n)
    for i in range(key.transient + n):
        if i >= key.transient:
            xs[i - key.transient], ys[i - key.transient] = x, y
        t = 0.4 - 6.0 / (1.0 + x * x + y * y)
        x, y = (1.0 + key.mu * (x * math.cos(t) - y * math.sin(t)),
                key.mu * (x * math.sin(t) + y * math.cos(t)))
    return xs, ys


def bifurcation(mu_vals, n_trans=300, n_keep=120, x0=0.1, y0=0.1):
    """Diagram bifurkasi (nilai x untuk tiap mu). Vektor atas mu."""
    mu_vals = np.asarray(mu_vals, dtype=float)
    x = np.full_like(mu_vals, x0)
    y = np.full_like(mu_vals, y0)
    for _ in range(n_trans):
        x, y = _step(x, y, mu_vals)
    xs = np.empty((n_keep, mu_vals.size))
    for k in range(n_keep):
        x, y = _step(x, y, mu_vals)
        xs[k] = x
    return np.tile(mu_vals, n_keep), xs.ravel()


def lyapunov(mu_vals, n=2500, n_trans=300, d0=1e-8, x0=0.1, y0=0.1):
    """Eksponen Lyapunov terbesar (metode Benettin: dua orbit + renormalisasi)."""
    mu_vals = np.atleast_1d(np.asarray(mu_vals, dtype=float))
    x = np.full_like(mu_vals, x0)
    y = np.full_like(mu_vals, y0)
    for _ in range(n_trans):
        x, y = _step(x, y, mu_vals)
    xp, yp = x + d0, y.copy()
    total = np.zeros_like(mu_vals)
    for _ in range(n):
        x, y = _step(x, y, mu_vals)
        xp, yp = _step(xp, yp, mu_vals)
        dx, dy = xp - x, yp - y
        d = np.maximum(np.hypot(dx, dy), 1e-300)
        total += np.log(d / d0)
        xp, yp = x + dx * d0 / d, y + dy * d0 / d
    return total / n


# ======================================================================
# 3. METRIK
# ======================================================================

def entropy_from_hist(h):
    h = np.asarray(h, dtype=np.float64)
    if h.sum() == 0:
        return float("nan")
    p = h / h.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def image_corr(plane, n=5000, seed=0):
    """Korelasi piksel bertetangga (H, V, D) pada satu kanal. Kembalikan juga pasangan H."""
    H, W = plane.shape
    if H < 2 or W < 2:
        return {"H": float("nan"), "V": float("nan"), "D": float("nan")}, (np.array([]), np.array([]))
    rng = np.random.default_rng(seed)
    r = rng.integers(0, H - 1, n)
    c = rng.integers(0, W - 1, n)
    p = plane[r, c]
    right, down, diag = plane[r, c + 1], plane[r + 1, c], plane[r + 1, c + 1]
    return ({"H": _corr(p, right), "V": _corr(p, down), "D": _corr(p, diag)}, (p, right))


def sample_corr(samples, n=5000, seed=0):
    """Korelasi sampel audio bertetangga (lag 1)."""
    if samples.size < 3:
        return float("nan"), (np.array([]), np.array([]))
    rng = np.random.default_rng(seed)
    i = rng.integers(0, samples.size - 1, n)
    a, b = samples[i], samples[i + 1]
    return _corr(a, b), (a, b)


def sensitivity_rows(n, key: Key, deltas=(1e-6, 1e-10, 1e-14), cap=300_000):
    """% byte keystream yang berbeda bila x0 digeser sebesar delta."""
    n = int(min(max(n, 1000), cap))
    base = keystream(n, key)
    rows = []
    for d in deltas:
        other = keystream(n, replace(key, x0=key.x0 + d))
        pct = float((base != other).mean() * 100)
        rows.append((f"Sensitivitas kunci (x0 + {d:g})", "-", f"{pct:.2f} %",
                     "byte berbeda; ideal = 99.61 %"))
    return rows


# ======================================================================
# 4. HASIL PROSES
# ======================================================================

@dataclass
class Result:
    kind: str
    mode: str
    out_path: str
    elapsed: float
    n_bytes: int
    in_prev: object = None       # gambar/frame (RGB) atau sampel audio
    out_prev: object = None
    sr: int = 0                  # sample rate (audio)
    hist_in: np.ndarray = None
    hist_out: np.ndarray = None
    pairs_in: tuple = None
    pairs_out: tuple = None
    metrics: list = field(default_factory=list)   # (nama, input, output, ideal)
    notes: list = field(default_factory=list)


def _fmt(v, nd=4):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)) else "-"


def _common_metrics(res: Result, plain_hist, cipher_hist, key):
    res.metrics.append(("Entropi (bit/byte)", _fmt(entropy_from_hist(plain_hist)),
                        _fmt(entropy_from_hist(cipher_hist)), "ideal = 8.0000"))


def _finish_metrics(res: Result, key: Key, frames=None):
    res.metrics.append(("Waktu proses (detik)", "-", _fmt(res.elapsed, 3), ""))
    mb = res.n_bytes / 1e6
    res.metrics.append(("Throughput (MB/s)", "-", _fmt(mb / res.elapsed if res.elapsed > 0 else float('nan'), 2), ""))
    if frames:
        res.metrics.append(("Kecepatan (frame/detik)", "-", _fmt(frames / res.elapsed if res.elapsed > 0 else float('nan'), 2), ""))
    res.metrics.extend(sensitivity_rows(res.n_bytes, key))


# ======================================================================
# 5. PROSES PER JENIS DATA
# ======================================================================

def process_image(mode, in_path, out_path, key, progress=None):
    t0 = time.perf_counter()
    arr = np.array(Image.open(in_path).convert("RGB"))
    ks = keystream(arr.size, key).reshape(arr.shape)
    out = np.bitwise_xor(arr, ks)
    if not out_path.lower().endswith(".png"):
        out_path += ".png"            # WAJIB lossless
    Image.fromarray(out).save(out_path)
    elapsed = time.perf_counter() - t0
    if progress:
        progress(0.8, "Menghitung metrik...")

    res = Result("image", mode, out_path, elapsed, arr.size,
                 in_prev=arr, out_prev=out,
                 hist_in=np.bincount(arr.ravel(), minlength=256),
                 hist_out=np.bincount(out.ravel(), minlength=256))
    c_in, res.pairs_in = image_corr(arr[..., 0])
    c_out, res.pairs_out = image_corr(out[..., 0])
    _common_metrics(res, res.hist_in, res.hist_out, key)
    for d, nm in (("H", "horizontal"), ("V", "vertikal"), ("D", "diagonal")):
        res.metrics.append((f"Korelasi {nm} (kanal R)", _fmt(c_in[d]), _fmt(c_out[d]), "ideal = 0"))
    _finish_metrics(res, key)

    # verifikasi round-trip dari file hasil di disk
    back = np.array(Image.open(out_path).convert("RGB"))
    ok = np.array_equal(np.bitwise_xor(back, ks), arr)
    res.metrics.append(("Round-trip dari file", "-", "OK (identik)" if ok else "GAGAL", "harus identik"))
    if mode == "decrypt":
        res.notes.append("Pada mode dekripsi, 'Input' adalah citra terenkripsi dan 'Output' hasil dekripsi.")
    return res


def _pcm_to_float(raw, sampwidth, nch):
    """Ambil kanal pertama sebagai float -1..1 (untuk pratinjau & analisis)."""
    if sampwidth == 1:
        a = np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0
        scale = 128.0
    elif sampwidth == 2:
        a = np.frombuffer(raw[: len(raw) // 2 * 2], "<i2").astype(np.float32)
        scale = 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw[: len(raw) // 3 * 3], np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        a = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float32)
        scale = float(1 << 23)
    elif sampwidth == 4:
        a = np.frombuffer(raw[: len(raw) // 4 * 4], "<i4").astype(np.float32)
        scale = float(1 << 31)
    else:
        return np.zeros(0, dtype=np.float32)
    a = a[: a.size // nch * nch]
    return a[::nch] / scale


def process_audio(mode, in_path, out_path, key, progress=None):
    t0 = time.perf_counter()
    try:
        with wave.open(in_path, "rb") as w:
            params = w.getparams()
            raw = w.readframes(w.getnframes())
    except wave.Error as e:
        raise ValueError(f"File WAV tidak didukung (harus PCM tanpa kompresi): {e}")

    data = np.frombuffer(raw, np.uint8)
    ks = keystream(data.size, key)
    out = np.bitwise_xor(data, ks)
    if not out_path.lower().endswith(".wav"):
        out_path += ".wav"
    with wave.open(out_path, "wb") as w:
        w.setparams(params)
        w.writeframes(out.tobytes())
    elapsed = time.perf_counter() - t0
    if progress:
        progress(0.8, "Menghitung metrik...")

    s_in = _pcm_to_float(raw, params.sampwidth, params.nchannels)
    s_out = _pcm_to_float(out.tobytes(), params.sampwidth, params.nchannels)
    keep = params.framerate * 8                      # pratinjau 8 detik pertama
    res = Result("audio", mode, out_path, elapsed, data.size,
                 in_prev=s_in[:keep], out_prev=s_out[:keep], sr=params.framerate,
                 hist_in=np.bincount(data, minlength=256),
                 hist_out=np.bincount(out, minlength=256))
    c_in, res.pairs_in = sample_corr(s_in)
    c_out, res.pairs_out = sample_corr(s_out)
    _common_metrics(res, res.hist_in, res.hist_out, key)
    res.metrics.append(("Korelasi sampel bertetangga", _fmt(c_in), _fmt(c_out), "ideal = 0"))
    _finish_metrics(res, key)

    with wave.open(out_path, "rb") as w:
        back = np.frombuffer(w.readframes(w.getnframes()), np.uint8)
    ok = np.array_equal(np.bitwise_xor(back, ks), data)
    res.metrics.append(("Round-trip dari file", "-", "OK (identik)" if ok else "GAGAL", "harus identik"))
    res.notes.append(f"WAV {params.nchannels} kanal, {params.framerate} Hz, {params.sampwidth * 8}-bit. "
                     "Header WAV dibiarkan, hanya data suara yang dienkripsi.")
    return res


def _open_writer(path, fps, size):
    """Cari codec lossless yang tersedia (FFV1, lalu HuffYUV)."""
    for cc in ("FFV1", "HFYU"):
        wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*cc), fps, size, True)
        if wr.isOpened():
            return wr, cc
        wr.release()
    raise RuntimeError("Codec video lossless (FFV1/HuffYUV) tidak tersedia di OpenCV Anda.")


def process_video(mode, in_path, out_path, key, progress=None, max_frames=0):
    if not HAS_CV2:
        raise RuntimeError("OpenCV belum terpasang. Jalankan:  pip install opencv-python")
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise ValueError("Video tidak dapat dibuka.")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames > 0:
        total = min(total, max_frames) if total else max_frames
    if not out_path.lower().endswith(".avi"):
        out_path += ".avi"
    wr, codec = _open_writer(out_path, fps, (W, H))

    hist_in = np.zeros(256, np.int64)
    hist_out = np.zeros(256, np.int64)
    first_in = first_out = None
    idx = 0
    while True:
        if max_frames > 0 and idx >= max_frames:
            break
        ok, f = cap.read()
        if not ok:
            break
        ks = keystream(f.size, frame_key(key, idx)).reshape(f.shape)
        o = np.bitwise_xor(f, ks)
        wr.write(o)
        hist_in += np.bincount(f.ravel(), minlength=256)
        hist_out += np.bincount(o.ravel(), minlength=256)
        if idx == 0:
            first_in, first_out = f.copy(), o.copy()
        idx += 1
        if progress:
            progress(min(idx / total, 0.99) if total else 0.0, f"Frame {idx}" + (f" / {total}" if total else ""))
    cap.release()
    wr.release()
    if idx == 0:
        raise ValueError("Tidak ada frame yang berhasil dibaca.")
    elapsed = time.perf_counter() - t0

    n_bytes = idx * W * H * 3
    res = Result("video", mode, out_path, elapsed, n_bytes,
                 in_prev=first_in[..., ::-1].copy(), out_prev=first_out[..., ::-1].copy(),
                 hist_in=hist_in, hist_out=hist_out)
    c_in, res.pairs_in = image_corr(first_in[..., 2])
    c_out, res.pairs_out = image_corr(first_out[..., 2])
    _common_metrics(res, hist_in, hist_out, key)
    for d, nm in (("H", "horizontal"), ("V", "vertikal"), ("D", "diagonal")):
        res.metrics.append((f"Korelasi {nm} (frame 1)", _fmt(c_in[d]), _fmt(c_out[d]), "ideal = 0"))
    res.metrics.append(("Jumlah frame diproses", "-", str(idx), ""))
    _finish_metrics(res, key, frames=idx)
    res.notes.append(f"Video {W}x{H} @ {fps:.1f} fps, codec lossless {codec}. "
                     "Tiap frame memakai kunci turunan berbeda. Suara video tidak diproses. "
                     "Putar file .avi hasil dengan VLC.")
    return res


def process(kind, mode, in_path, out_path, key, progress=None, max_frames=0):
    if kind == "image":
        return process_image(mode, in_path, out_path, key, progress)
    if kind == "audio":
        return process_audio(mode, in_path, out_path, key, progress)
    if kind == "video":
        return process_video(mode, in_path, out_path, key, progress, max_frames)
    raise ValueError(f"Jenis data tidak dikenal: {kind}")
