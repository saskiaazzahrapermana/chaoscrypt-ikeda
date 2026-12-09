"""
chaoscrypt_v2.py - Enkripsi citra Ikeda Map yang DIPERKUAT (pengembangan UAS)
==============================================================================

Cipher dasar (UTS) hanya XOR dengan keystream Ikeda. Kelemahannya, ditemukan lewat
analisis NPCR/UACI: mengubah satu piksel citra asli hanya mengubah satu byte sandi
(NPCR ~ 0,002 %), dan keystream yang sama dipakai ulang untuk foto yang berbeda.

Perbaikan (semua sumber acaknya tetap Ikeda Map, jadi kualitas masih ditentukan
oleh mu / eksponen Lyapunov):

  1. NONCE per file (16 byte acak) menggeser titik awal orbit Ikeda -> keystream
     tidak pernah dipakai ulang. Nonce tidak rahasia; disimpan di baris piksel
     pertama citra sandi (PNG lossless), jadi dekripsi hanya butuh kunci.
  2. PERMUTASI (confusion): urutan byte diacak dengan argsort deret x Ikeda.
  3. DIFUSI tiga putaran (maju, mundur, maju): rantai XOR kumulatif. Tiap langkah memakai
     penjumlahan mod 256 terhadap keystream Ikeda lalu S-box 256 byte yang juga
     dibangkitkan dari Ikeda (S-box menyebarkan selisih kecil ke seluruh bit).
     Setiap byte sandi bergantung pada SEMUA byte citra asli.

Pergeseran nonce hanya ditambahkan pada titik awal, sedangkan (mu, x0, y0) kunci
tetap masuk langsung ke orbit, sehingga sensitivitas kunci tetap berasal dari
chaos (selisih 1e-10 diperbesar oleh eksponen Lyapunov positif).
"""

import hashlib
import math
import os
import time

import numpy as np
from PIL import Image

import chaos_core as core
from chaos_core import Key, njit

NONCE_LEN = 16
FIXED_NONCE = bytes(range(NONCE_LEN))   # untuk analisis yang harus deterministik


# ----------------------------------------------------------------------
# 1. SUMBER CHAOS
# ----------------------------------------------------------------------

@njit(cache=True)
def _ikeda_floats(n, mu, x0, y0, transient):
    """n nilai x dari orbit Ikeda (setelah transient dibuang)."""
    out = np.empty(n)
    x = x0
    y = y0
    for i in range(transient + n):
        if i >= transient:
            out[i - transient] = x
        t = 0.4 - 6.0 / (1.0 + x * x + y * y)
        xn = 1.0 + mu * (x * math.cos(t) - y * math.sin(t))
        y = mu * (x * math.sin(t) + y * math.cos(t))
        x = xn
    return out


def _shifted_key(key: Key, nonce: bytes, label: str) -> Key:
    """Kunci turunan: titik awal digeser +-0,1 sesuai nonce+label. mu tidak diubah."""
    h = hashlib.sha256(label.encode() + nonce).digest()
    a = int.from_bytes(h[:8], "big") / 2.0 ** 64
    b = int.from_bytes(h[8:16], "big") / 2.0 ** 64
    return Key(key.mu, key.x0 + (a - 0.5) * 0.2, key.y0 + (b - 0.5) * 0.2, max(key.transient, 300))


ROUNDS = 3                      # putaran difusi: maju, mundur, maju
REVERSE = (False, True, False)


def _sbox(key: Key, nonce: bytes, label: str):
    """S-box (permutasi 0..255) dari urutan 256 nilai x Ikeda. Mengembalikan (sbox, inversnya)."""
    kk = _shifted_key(key, nonce, label)
    sb = np.argsort(_ikeda_floats(256, kk.mu, kk.x0, kk.y0, kk.transient), kind="stable").astype(np.uint8)
    inv = np.empty(256, dtype=np.uint8)
    inv[sb] = np.arange(256, dtype=np.uint8)
    return sb, inv


def _streams(n, key: Key, nonce: bytes):
    """Permutasi, keystream tiap putaran, dan S-box tiap putaran (semua dari Ikeda)."""
    kp = _shifted_key(key, nonce, "perm")
    perm = np.argsort(_ikeda_floats(n, kp.mu, kp.x0, kp.y0, kp.transient), kind="stable")
    ks = [core.keystream(n, _shifted_key(key, nonce, f"k{r}")).astype(np.uint16) for r in range(ROUNDS)]
    sb = [_sbox(key, nonce, f"sbox{r}") for r in range(ROUNDS)]
    return perm, ks, sb


# ----------------------------------------------------------------------
# 2. ENKRIPSI / DEKRIPSI (array ber-shape sama dengan citra)
# ----------------------------------------------------------------------

def _shift(c):
    return np.concatenate((np.zeros(1, dtype=c.dtype), c[:-1]))


def encrypt_core(arr, key: Key, nonce: bytes = FIXED_NONCE):
    flat = np.ascontiguousarray(arr).reshape(-1)
    perm, ks, sb = _streams(flat.size, key, nonce)
    x = flat[perm]                                           # permutasi
    for r in range(ROUNDS):
        if REVERSE[r]:
            x = x[::-1]
        t = sb[r][0][(x.astype(np.uint16) + ks[r]) & 255]
        x = np.bitwise_xor.accumulate(t)                     # rantai XOR kumulatif
        if REVERSE[r]:
            x = x[::-1]
    return np.ascontiguousarray(x).reshape(arr.shape)


def decrypt_core(cipher, key: Key, nonce: bytes = FIXED_NONCE):
    x = np.ascontiguousarray(cipher).reshape(-1)
    perm, ks, sb = _streams(x.size, key, nonce)
    for r in reversed(range(ROUNDS)):
        if REVERSE[r]:
            x = x[::-1]
        t = x ^ _shift(x)
        x = ((sb[r][1][t].astype(np.int16) - ks[r].astype(np.int16)) & 255).astype(np.uint8)
        if REVERSE[r]:
            x = x[::-1]
    flat = np.empty_like(x)
    flat[perm] = x
    return flat.reshape(cipher.shape)


# ----------------------------------------------------------------------
# 3. WADAH FILE: nonce di baris piksel pertama
# ----------------------------------------------------------------------

def _noise_row(nonce: bytes, nbytes: int):
    buf = bytearray(nonce)
    ctr = 0
    while len(buf) < nbytes:
        buf += hashlib.sha256(nonce + ctr.to_bytes(4, "big")).digest()
        ctr += 1
    return np.frombuffer(bytes(buf[:nbytes]), dtype=np.uint8)


def pack(cipher, nonce: bytes):
    H, W, C = cipher.shape
    if W * C < NONCE_LEN:
        raise ValueError("Citra terlalu sempit (minimal 6 piksel lebar).")
    row = _noise_row(nonce, W * C).reshape(1, W, C)
    return np.concatenate([row, cipher], axis=0)


def unpack(arr):
    nonce = arr[0].reshape(-1)[:NONCE_LEN].tobytes()
    return np.ascontiguousarray(arr[1:]), nonce


# ----------------------------------------------------------------------
# 4. PROSES FILE (mengembalikan core.Result agar tampilan web sama)
# ----------------------------------------------------------------------

def _small(arr, side=128):
    """Cuplikan ukuran kecil untuk metrik sensitivitas (agar cepat)."""
    im = Image.fromarray(arr)
    im.thumbnail((side, side), Image.LANCZOS)
    return np.array(im)


def process_image_v2(mode, in_path, out_path, key: Key, progress=None, nonce=None):
    t0 = time.perf_counter()
    arr = np.array(Image.open(in_path).convert("RGB"))
    if not out_path.lower().endswith(".png"):
        out_path += ".png"

    if mode == "encrypt":
        nonce = nonce or os.urandom(NONCE_LEN)
        cipher = encrypt_core(arr, key, nonce)
        Image.fromarray(pack(cipher, nonce)).save(out_path)
        plain, shown_in, shown_out = arr, arr, cipher
    else:
        cipher, nonce = unpack(arr)
        plain = decrypt_core(cipher, key, nonce)
        Image.fromarray(plain).save(out_path)
        shown_in, shown_out = cipher, plain
    elapsed = time.perf_counter() - t0
    if progress:
        progress(0.8, "Menghitung metrik...")

    res = core.Result("image", mode, out_path, elapsed, arr.size, in_prev=shown_in, out_prev=shown_out,
                      hist_in=np.bincount(shown_in.ravel(), minlength=256),
                      hist_out=np.bincount(shown_out.ravel(), minlength=256))
    c_in, res.pairs_in = core.image_corr(shown_in[..., 0])
    c_out, res.pairs_out = core.image_corr(shown_out[..., 0])
    core._common_metrics(res, res.hist_in, res.hist_out, key)
    for d, nm in ((("H"), "horizontal"), ("V", "vertikal"), ("D", "diagonal")):
        res.metrics.append((f"Korelasi {nm} (kanal R)", core._fmt(c_in[d]), core._fmt(c_out[d]), "ideal = 0"))

    # sensitivitas (pada cuplikan 128 px agar cepat)
    import chaos_analysis as ca
    sample = _small(plain)
    c0 = encrypt_core(sample, key, nonce)
    mod = sample.copy()
    mod[sample.shape[0] // 2, sample.shape[1] // 2, 0] ^= 1
    npcr_p, uaci_p = ca.npcr_uaci(c0, encrypt_core(mod, key, nonce))
    res.metrics.append(("NPCR: ubah 1 piksel citra asli", "-", f"{npcr_p:.2f} %", "ideal = 99.61 %"))
    res.metrics.append(("UACI: ubah 1 piksel citra asli", "-", f"{uaci_p:.2f} %", "ideal = 33.46 %"))
    from dataclasses import replace
    npcr_k, uaci_k = ca.npcr_uaci(c0, encrypt_core(sample, replace(key, x0=key.x0 + 1e-10), nonce))
    res.metrics.append(("NPCR: kunci x0 + 1e-10", "-", f"{npcr_k:.2f} %", "ideal = 99.61 %"))
    res.metrics.append(("UACI: kunci x0 + 1e-10", "-", f"{uaci_k:.2f} %", "ideal = 33.46 %"))

    res.metrics.append(("Waktu proses (detik)", "-", core._fmt(elapsed, 3), ""))
    res.metrics.append(("Throughput (MB/s)", "-", core._fmt(arr.size / 1e6 / elapsed if elapsed > 0 else float("nan"), 2), ""))

    # verifikasi round-trip dari berkas hasil
    back = np.array(Image.open(out_path).convert("RGB"))
    if mode == "encrypt":
        cb, nb = unpack(back)
        ok = np.array_equal(decrypt_core(cb, key, nb), arr)
    else:
        ok = np.array_equal(encrypt_core(back, key, nonce), cipher)
    res.metrics.append(("Round-trip dari file", "-", "OK (identik)" if ok else "GAGAL", "harus identik"))
    res.notes.append("Metode diperkuat: nonce + permutasi + difusi tiga putaran (maju, mundur, maju). Nonce disimpan di baris piksel "
                     "pertama citra sandi; ukuran citra sandi = tinggi asli + 1 baris. "
                     "NPCR/UACI dihitung pada cuplikan 128 px.")
    return res


# ----------------------------------------------------------------------
# 5. SUARA (WAV PCM)
# ----------------------------------------------------------------------

import wave  # noqa: E402
from dataclasses import replace  # noqa: E402


def _sens_rows(res, sample, key, method, nonce=FIXED_NONCE):
    """Tambahkan baris NPCR/UACI (ubah 1 byte data / kunci x0 + 1e-10) pada cuplikan kecil."""
    import chaos_analysis as ca
    enc, _ = ca.cipher_fns(method)
    if method == "diperkuat":
        enc = lambda a, k: encrypt_core(a, k, nonce)       # noqa: E731  (nonce sama untuk kedua sisi)
    c0 = enc(sample, key)
    mod = sample.copy()
    mod.reshape(-1)[sample.size // 2] ^= 1
    npcr_p, uaci_p = ca.npcr_uaci(c0, enc(mod, key))
    npcr_k, uaci_k = ca.npcr_uaci(c0, enc(sample, replace(key, x0=key.x0 + 1e-10)))
    res.metrics.append(("NPCR: ubah 1 byte data asli", "-", f"{npcr_p:.2f} %", "ideal = 99.61 %"))
    res.metrics.append(("UACI: ubah 1 byte data asli", "-", f"{uaci_p:.2f} %", "ideal = 33.46 %"))
    res.metrics.append(("NPCR: kunci x0 + 1e-10", "-", f"{npcr_k:.2f} %", "ideal = 99.61 %"))
    res.metrics.append(("UACI: kunci x0 + 1e-10", "-", f"{uaci_k:.2f} %", "ideal = 33.46 %"))


def process_audio_v2(mode, in_path, out_path, key: Key, progress=None, nonce=None):
    t0 = time.perf_counter()
    try:
        with wave.open(in_path, "rb") as w:
            params = w.getparams()
            raw = w.readframes(w.getnframes())
    except wave.Error as e:
        raise ValueError(f"File WAV tidak didukung (harus PCM tanpa kompresi): {e}")
    data = np.frombuffer(raw, np.uint8)
    frame = max(params.sampwidth * params.nchannels, 1)
    blk = -(-NONCE_LEN // frame) * frame          # blok nonce = kelipatan ukuran frame audio
    if not out_path.lower().endswith(".wav"):
        out_path += ".wav"

    if mode == "encrypt":
        if data.size == 0:
            raise ValueError("Data suara kosong.")
        nonce = nonce or os.urandom(NONCE_LEN)
        cipher = encrypt_core(data, key, nonce)
        out = np.concatenate([_noise_row(nonce, blk), cipher])
        plain, shown_in, shown_out = data, data, cipher
    else:
        if data.size <= blk:
            raise ValueError("File terlalu pendek untuk didekripsi.")
        nonce = data[:NONCE_LEN].tobytes()
        cipher = np.ascontiguousarray(data[blk:])
        plain = decrypt_core(cipher, key, nonce)
        out = plain
        shown_in, shown_out = cipher, plain
    with wave.open(out_path, "wb") as w:
        w.setparams(params)
        w.writeframes(out.tobytes())
    elapsed = time.perf_counter() - t0
    if progress:
        progress(0.8, "Menghitung metrik...")

    s_in = core._pcm_to_float(shown_in.tobytes(), params.sampwidth, params.nchannels)
    s_out = core._pcm_to_float(shown_out.tobytes(), params.sampwidth, params.nchannels)
    keep = params.framerate * 8
    res = core.Result("audio", mode, out_path, elapsed, data.size, in_prev=s_in[:keep], out_prev=s_out[:keep],
                      sr=params.framerate, hist_in=np.bincount(shown_in, minlength=256),
                      hist_out=np.bincount(shown_out, minlength=256))
    c_in, res.pairs_in = core.sample_corr(s_in)
    c_out, res.pairs_out = core.sample_corr(s_out)
    core._common_metrics(res, res.hist_in, res.hist_out, key)
    res.metrics.append(("Korelasi sampel bertetangga", core._fmt(c_in), core._fmt(c_out), "ideal = 0"))
    _sens_rows(res, np.ascontiguousarray(plain[:65536]), key, "diperkuat", nonce)
    res.metrics.append(("Waktu proses (detik)", "-", core._fmt(elapsed, 3), ""))
    res.metrics.append(("Throughput (MB/s)", "-",
                        core._fmt(data.size / 1e6 / elapsed if elapsed > 0 else float("nan"), 2), ""))
    with wave.open(out_path, "rb") as w:
        back = np.frombuffer(w.readframes(w.getnframes()), np.uint8)
    if mode == "encrypt":
        ok = np.array_equal(decrypt_core(np.ascontiguousarray(back[blk:]), key, back[:NONCE_LEN].tobytes()), data)
    else:
        ok = np.array_equal(encrypt_core(back, key, nonce), cipher)
    res.metrics.append(("Round-trip dari file", "-", "OK (identik)" if ok else "GAGAL", "harus identik"))
    res.notes.append(f"WAV {params.nchannels} kanal, {params.framerate} Hz, {params.sampwidth * 8}-bit. "
                     "Header WAV dibiarkan; blok nonce kecil ditambahkan di awal data suara sandi. "
                     "Hasil enkripsi terdengar seperti noise keras: kecilkan volume sebelum memutar.")
    return res


# ----------------------------------------------------------------------
# 6. VIDEO (frame demi frame, keluaran AVI lossless FFV1/HuffYUV)
# ----------------------------------------------------------------------

NONCE_ROWS = 2          # jumlah baris nonce per frame (genap, agar tinggi frame tetap genap)


def _pack_frame(cipher, nonce):
    H, W, C = cipher.shape
    rows = _noise_row(nonce, NONCE_ROWS * W * C).reshape(NONCE_ROWS, W, C)
    return np.concatenate([rows, cipher], axis=0)


def process_video_v2(mode, in_path, out_path, key: Key, progress=None, max_frames=0, method="diperkuat"):
    if not core.HAS_CV2:
        raise RuntimeError("OpenCV belum terpasang.")
    cv2 = core.cv2
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise ValueError("Video tidak dapat dibuka.")
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames > 0:
        total = min(total, max_frames) if total else max_frames
    extra = NONCE_ROWS if (method == "diperkuat" and mode == "encrypt") else 0
    drop = NONCE_ROWS if (method == "diperkuat" and mode == "decrypt") else 0
    if mode == "encrypt":
        W, H = W0 - W0 % 2, H0 - H0 % 2           # FFV1 lossless butuh ukuran genap
    else:
        W, H = W0, H0 - drop
    if not out_path.lower().endswith(".avi"):
        out_path += ".avi"
    wr, codec = core._open_writer(out_path, fps, (W, H + extra))

    hist_in = np.zeros(256, np.int64)
    hist_out = np.zeros(256, np.int64)
    first_in = first_out = first_written = None
    idx = 0
    while True:
        if max_frames > 0 and idx >= max_frames:
            break
        ok, f = cap.read()
        if not ok:
            break
        if mode == "encrypt":
            f = np.ascontiguousarray(f[:H, :W])
            if method == "diperkuat":
                nonce = os.urandom(NONCE_LEN)
                o = encrypt_core(f, key, nonce)
                written = _pack_frame(o, nonce)
            else:
                o = np.bitwise_xor(f, core.keystream(f.size, core.frame_key(key, idx)).reshape(f.shape))
                written = o
            src, dst = f, o
        else:
            if method == "diperkuat":
                nonce = f[0].reshape(-1)[:NONCE_LEN].tobytes()
                c = np.ascontiguousarray(f[drop:])
                o = decrypt_core(c, key, nonce)
                src, dst, written = c, o, o
            else:
                o = np.bitwise_xor(f, core.keystream(f.size, core.frame_key(key, idx)).reshape(f.shape))
                src, dst, written = f, o, o
        wr.write(np.ascontiguousarray(written))
        hist_in += np.bincount(src.ravel(), minlength=256)
        hist_out += np.bincount(dst.ravel(), minlength=256)
        if idx == 0:
            first_in, first_out, first_written = src.copy(), dst.copy(), np.ascontiguousarray(written).copy()
        idx += 1
        if progress:
            progress(min(idx / total, 0.99) if total else 0.0, f"Frame {idx}" + (f" / {total}" if total else ""))
    cap.release()
    wr.release()
    if idx == 0:
        raise ValueError("Tidak ada frame yang berhasil dibaca.")
    elapsed = time.perf_counter() - t0

    # pemeriksaan lossless: frame pertama dibaca ulang dari berkas hasil
    chk = cv2.VideoCapture(out_path)
    ok, back = chk.read()
    chk.release()
    lossless = bool(ok and back.shape == first_written.shape and np.array_equal(back, first_written))

    n_bytes = idx * W * H * 3
    res = core.Result("video", mode, out_path, elapsed, n_bytes,
                      in_prev=first_in[..., ::-1].copy(), out_prev=first_out[..., ::-1].copy(),
                      hist_in=hist_in, hist_out=hist_out)
    c_in, res.pairs_in = core.image_corr(first_in[..., 2])
    c_out, res.pairs_out = core.image_corr(first_out[..., 2])
    core._common_metrics(res, hist_in, hist_out, key)
    for d, nm in (("H", "horizontal"), ("V", "vertikal"), ("D", "diagonal")):
        res.metrics.append((f"Korelasi {nm} (frame 1)", core._fmt(c_in[d]), core._fmt(c_out[d]), "ideal = 0"))
    res.metrics.append(("Jumlah frame diproses", "-", str(idx), ""))
    sample = _small(np.ascontiguousarray(first_in[..., ::-1] if mode == "encrypt" else first_out[..., ::-1]))
    _sens_rows(res, sample, key, method)
    res.metrics.append(("Waktu proses (detik)", "-", core._fmt(elapsed, 3), ""))
    res.metrics.append(("Kecepatan (frame/detik)", "-", core._fmt(idx / elapsed if elapsed > 0 else float("nan"), 2), ""))
    res.metrics.append(("Frame 1 dibaca ulang dari file", "-", "OK (lossless)" if lossless else "GAGAL (tidak lossless)",
                        "harus identik"))
    if not lossless:
        res.notes.append("PERINGATAN: codec video di server ini tidak lossless, dekripsi video ini bisa gagal.")
    res.notes.append(f"Video {W}x{H} @ {fps:.1f} fps, codec lossless {codec}, metode {method}. "
                     "Ukuran frame dipotong ke genap bila perlu. Suara video tidak diproses. "
                     "Putar file .avi hasil dengan VLC (browser tidak bisa memutar AVI/FFV1).")
    return res


# ----------------------------------------------------------------------
# 7. PINTU MASUK TUNGGAL
# ----------------------------------------------------------------------

def process(kind, mode, in_path, out_path, key: Key, method="diperkuat", progress=None, max_frames=0):
    """Satu fungsi untuk gambar/suara/video, metode 'dasar' (UTS) atau 'diperkuat' (UAS)."""
    if kind == "image":
        return (process_image_v2 if method == "diperkuat" else core.process_image)(mode, in_path, out_path, key, progress)
    if kind == "audio":
        return (process_audio_v2 if method == "diperkuat" else core.process_audio)(mode, in_path, out_path, key, progress)
    if kind == "video":
        return process_video_v2(mode, in_path, out_path, key, progress, max_frames, method)
    raise ValueError(f"Jenis data tidak dikenal: {kind}")
