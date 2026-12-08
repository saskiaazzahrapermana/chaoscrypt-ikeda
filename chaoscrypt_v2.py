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
    res.notes.append("Metode diperkuat: nonce + permutasi + difusi dua arah. Nonce disimpan di baris piksel "
                     "pertama citra sandi; ukuran citra sandi = tinggi asli + 1 baris. "
                     "NPCR/UACI dihitung pada cuplikan 128 px.")
    return res
