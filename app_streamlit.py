"""
app_streamlit.py - ChaosCrypt versi web (Streamlit), tampilan mengikuti aplikasi Tkinter UTS.

Jalankan lokal:   streamlit run app_streamlit.py
Deploy gratis:    Streamlit Community Cloud (repo GitHub, main file = app_streamlit.py)
"""

import io
import os
import tempfile

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import chaos_analysis as ca  # noqa: E402
import chaos_core as core  # noqa: E402
import chaoscrypt_v2 as v2  # noqa: E402
import laporan_pdf  # noqa: E402
from chaos_core import Key  # noqa: E402

# ----------------------------------------------------------------------
# TEMA (palet sama dengan aplikasi Tkinter UTS)
# ----------------------------------------------------------------------
C = dict(bg="#ffffff", panel="#f3f4fa", card="#e9ebf6", line="#cfd4ea",
         text="#1b2038", muted="#5b6482", accent="#6a5af9", accent_hi="#5646e0",
         accent2="#0b8f7a", danger="#c81e4d", warn="#a35a00")

matplotlib.rcParams.update({
    "figure.facecolor": C["bg"], "axes.facecolor": "#f7f8fc",
    "axes.edgecolor": C["line"], "axes.labelcolor": C["muted"],
    "axes.titlecolor": C["text"], "xtick.color": C["muted"],
    "ytick.color": C["muted"], "text.color": C["text"],
    "grid.color": C["line"], "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold",
})

st.set_page_config(page_title="ChaosCrypt - Ikeda Map", page_icon="🔐", layout="wide")

st.markdown(f"""
<style>
.stApp {{ background: {C['bg']}; color: {C['text']}; }}
section[data-testid="stSidebar"] {{ background: {C['panel']}; border-right: 1px solid {C['line']}; min-width: 340px; }}
.sec {{ color: {C['accent']}; font-size: .75rem; font-weight: 800; letter-spacing: .08em; margin: 18px 0 6px; }}
.brand-title {{ font-size: 1.5rem; font-weight: 800; line-height: 1.1; color: {C['text']}; }}
.brand-sub {{ font-size: .75rem; color: {C['muted']}; }}
.head {{ font-size: 1.4rem; font-weight: 800; color: {C['text']}; margin: 0; }}
.headsub {{ font-size: .9rem; color: {C['muted']}; margin-bottom: 10px; }}
.status {{ font-size: .82rem; color: {C['muted']}; }}
.status-ok {{ color: {C['accent2']}; font-size: .85rem; font-weight: 600; }}
.status-bad {{ color: {C['danger']}; font-size: .85rem; font-weight: 600; }}
.placeholder {{ background: {C['panel']}; color: {C['muted']}; border-radius: 10px; padding: 90px 20px;
               text-align: center; border: 1px dashed {C['line']}; }}
.edu {{ background: {C['panel']}; border-left: 4px solid {C['warn']}; border-radius: 6px; padding: 8px 12px;
        color: {C['text']}; font-size: .85rem; margin-bottom: 8px; }}
div.stButton > button[kind="primary"] {{
    background: {C['accent']}; color: #ffffff; font-weight: 700; border: 0; padding: .7rem 1rem; }}
div.stButton > button[kind="primary"]:hover {{ background: {C['accent_hi']}; color: #ffffff; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 700; }}
.stTabs [aria-selected="true"] {{ color: {C['accent']}; }}
</style>
""", unsafe_allow_html=True)

MAX_SIDE_ENC = 1600
MAX_AUDIO_MB = 25
MAX_VIDEO_MB = 80
KINDS = {"Gambar": "image", "Suara": "audio", "Video": "video"}
OUT_EXT = {"image": ("png", "image/png"), "audio": ("wav", "audio/wav"), "video": ("avi", "video/x-msvideo")}
MAX_SIDE_ANALYSIS = 192
DEFAULT_KEY = ("0.8", "0.1", "0.1")


# ----------------------------------------------------------------------
# Bantuan
# ----------------------------------------------------------------------

def sec(text):
    st.markdown(f'<div class="sec">{text}</div>', unsafe_allow_html=True)


def parse_key(mu_s, x0_s, y0_s):
    try:
        mu, x0, y0 = (float(s.strip().replace(",", ".")) for s in (mu_s, x0_s, y0_s))
    except ValueError:
        return None, "Kunci harus berupa angka (contoh: 0.8, 0.1, 0.1)."
    if not (0.0 < mu <= 1.0):
        return None, "mu (u) harus di antara 0 dan 1 (di atas 1 orbit Ikeda bisa lepas ke tak hingga)."
    if not (abs(x0) < 50 and abs(y0) < 50):
        return None, "x0 dan y0 sebaiknya bernilai kecil (|nilai| < 50)."
    return Key(mu=mu, x0=x0, y0=y0), None


@st.cache_data(show_spinner=False)
def logo_png():
    xs, ys = core.attractor(Key(0.9, 0.1, 0.1), n=2200)
    xs = ((xs - xs.min()) / (xs.max() - xs.min()) * 50 + 4).astype(int)
    ys = (54 - ((ys - ys.min()) / (ys.max() - ys.min()) * 50 + 4)).astype(int)
    img = np.zeros((58, 58, 3), dtype=np.uint8)
    img[:] = (0xe9, 0xeb, 0xf6)
    img[ys.clip(0, 57), xs.clip(0, 57)] = (0x6a, 0x5a, 0xf9)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def cached_quality(mu, x0, y0):
    return ca.key_quality(Key(mu, x0, y0))


@st.cache_data(show_spinner=False)
def cached_dynamics(mu, x0, y0):
    xs, ys = core.attractor(Key(mu, x0, y0), n=12000)
    u, uu, xx = ca.bifurcation_data(0.3, 1.0, 500)
    lam = ca.lyapunov_spectrum(u)
    return xs, ys, u, uu, xx, lam


@st.cache_data(show_spinner=False)
def cached_fixed_points(u):
    return ca.fixed_points(u)


@st.cache_data(show_spinner=False)
def cached_newton_history(u, x, y):
    return ca.newton_fixed_point(u, (x, y))[2]


@st.cache_data(show_spinner=False)
def cached_compare(arr_bytes, shape, u_list, mu, x0, y0, method):
    arr = np.frombuffer(arr_bytes, dtype=np.uint8).reshape(shape)
    return ca.compare_across_u(arr, list(u_list), Key(mu, x0, y0), delta=1e-10, method=method)


@st.cache_data(show_spinner=False)
def cached_key_sensitivity(arr_bytes, shape, mu, x0, y0, method):
    arr = np.frombuffer(arr_bytes, dtype=np.uint8).reshape(shape)
    return ca.key_sensitivity(arr, Key(mu, x0, y0), method=method)


@st.cache_data(show_spinner=False)
def cached_methods(arr_bytes, shape, mu, x0, y0):
    arr = np.frombuffer(arr_bytes, dtype=np.uint8).reshape(shape)
    return ca.compare_methods(arr, Key(mu, x0, y0))


def run_process(kind, mode, data, key, method, suffix="", max_frames=30, progress=None):
    """Jalankan proses lewat berkas sementara. Kembalikan (Result, bytes hasil, catatan)."""
    note = None
    with tempfile.TemporaryDirectory() as d:
        inp = os.path.join(d, "in" + (suffix or ".bin"))
        out = os.path.join(d, "out")
        if kind == "image":
            img = Image.open(io.BytesIO(data)).convert("RGB")
            if mode == "encrypt" and max(img.size) > MAX_SIDE_ENC:
                img.thumbnail((MAX_SIDE_ENC, MAX_SIDE_ENC), Image.LANCZOS)
                note = f"Gambar dikecilkan ke maksimal {MAX_SIDE_ENC}px pada sisi terpanjang agar server tidak berat."
            inp = os.path.join(d, "in.png")
            img.save(inp)
        else:
            with open(inp, "wb") as fh:
                fh.write(data)
        res = v2.process(kind, mode, inp, out, key, method, progress=progress, max_frames=max_frames)
        with open(res.out_path, "rb") as fh:
            out_bytes = fh.read()
    return res, out_bytes, note


def to_png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def placeholder(text):
    st.markdown(f'<div class="placeholder">{text}</div>', unsafe_allow_html=True)


def fig_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight")
    return buf.getvalue()


def tampil_grafik(fig, blok):
    """Tampilkan grafik di web sekaligus catat untuk PDF."""
    blok.append(("gambar", fig_png(fig)))
    st.pyplot(fig)
    plt.close(fig)


def teks_pdf(blok, jenis, text):
    blok.append((jenis, text))
    return text


# ----------------------------------------------------------------------
# State & callback kunci
# ----------------------------------------------------------------------
for k, v in zip(("k_mu", "k_x0", "k_y0"), DEFAULT_KEY):
    st.session_state.setdefault(k, v)


def reset_key():
    for k, v in zip(("k_mu", "k_x0", "k_y0"), DEFAULT_KEY):
        st.session_state[k] = v


def random_key():
    rng = np.random.default_rng()
    for _ in range(60):
        mu = round(float(rng.uniform(0.66, 0.9)), 4)
        x0 = round(float(rng.uniform(-0.5, 1.5)), 6)
        y0 = round(float(rng.uniform(-1.0, 1.0)), 6)
        if ca.key_quality(Key(mu, x0, y0), n=1500)[0] > 0.1:
            break
    st.session_state.update(k_mu=str(mu), k_x0=str(x0), k_y0=str(y0))


# ----------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------
with st.sidebar:
    c_logo, c_title = st.columns([1, 3])
    c_logo.image(logo_png())
    c_title.markdown('<div class="brand-title">ChaosCrypt</div>'
                     '<div class="brand-sub">Ikeda Map &nbsp;|&nbsp; Enkripsi Multimedia</div>', unsafe_allow_html=True)

    sec("MODE")
    mode_label = st.radio("Mode", ["Enkripsi", "Dekripsi"], horizontal=True, label_visibility="collapsed")
    mode = "encrypt" if mode_label == "Enkripsi" else "decrypt"

    sec("METODE")
    method_label = st.radio("Metode", ["Diperkuat (UAS)", "Dasar (UTS)"], label_visibility="collapsed",
                            help="Diperkuat: nonce + permutasi + difusi, semua dari Ikeda Map. "
                                 "Dasar: XOR dengan keystream Ikeda (versi UTS).")
    method = "diperkuat" if method_label.startswith("Diperkuat") else "dasar"
    st.markdown('<div class="status">Dekripsi harus memakai metode yang <b>sama</b> dengan saat enkripsi.</div>',
                unsafe_allow_html=True)

    sec("JENIS DATA")
    kind_label = st.radio("Jenis data", list(KINDS), horizontal=True, label_visibility="collapsed")
    kind = KINDS[kind_label]

    sec("KUNCI  (PARAMETER IKEDA MAP)")
    st.text_input("mu", key="k_mu")
    st.text_input("x0", key="k_x0")
    st.text_input("y0", key="k_y0")
    b1, b2 = st.columns(2)
    b1.button("Kunci acak", on_click=random_key)
    b2.button("Reset", on_click=reset_key)
    key, key_err = parse_key(st.session_state.k_mu, st.session_state.k_x0, st.session_state.k_y0)
    if key_err:
        st.markdown(f'<div class="status-bad">{key_err}</div>', unsafe_allow_html=True)
    else:
        lam1, reg = cached_quality(key.mu, key.x0, key.y0)
        if lam1 > 0.01:
            st.markdown(f'<div class="status-ok">λ₁ = {lam1:+.3f} → chaos ✔ (kunci layak dipakai)</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="status-bad">λ₁ = {lam1:+.3f} → {reg}. Keystream lemah, '
                        'pilih mu lain (lihat tab Analisis Chaos).</div>', unsafe_allow_html=True)

    sec("FILE")
    if kind == "image":
        types = ["png", "jpg", "jpeg", "bmp", "webp"] if mode == "encrypt" else ["png", "bmp"]
        hint = "foto" if mode == "encrypt" else "PNG terenkripsi"
    elif kind == "audio":
        types, hint = ["wav"], ("WAV (PCM)" if mode == "encrypt" else "WAV terenkripsi")
    else:
        types = ["mp4", "avi", "mov", "mkv", "webm"] if mode == "encrypt" else ["avi"]
        hint = "video" if mode == "encrypt" else "AVI terenkripsi"
    up = st.file_uploader(f"File masukan ({hint})", type=types, label_visibility="collapsed",
                          key=f"up_{kind}_{mode}")
    st.caption(f"File masukan: {hint}")
    max_frames = 30
    if kind == "video":
        max_frames = st.slider("Maks. frame diproses", 1, 150, 30,
                               help="Server gratis terbatas. Makin banyak frame, makin lama.")
        st.markdown('<div class="status">Video diproses frame demi frame; keluaran AVI lossless '
                    '(putar dengan VLC).</div>', unsafe_allow_html=True)
    run = st.button("JALANKAN", type="primary")

    if run:
        limit = {"audio": MAX_AUDIO_MB, "video": MAX_VIDEO_MB}.get(kind)
        if key_err or key is None:
            st.error("Perbaiki kunci terlebih dahulu.")
        elif up is None:
            st.error("Pilih file masukan dulu.")
        elif limit and up.size > limit * 1024 * 1024:
            st.error(f"File terlalu besar untuk server gratis (maks. {limit} MB).")
        else:
            bar = st.progress(0.0)

            def prog(frac, msg=""):
                bar.progress(float(min(max(frac, 0.0), 1.0)), text=msg or "Memproses...")

            try:
                suffix = os.path.splitext(up.name)[1] or ""
                res, out_bytes, note = run_process(kind, mode, up.getvalue(), key, method, suffix, max_frames, prog)
                st.session_state["res"] = (res, out_bytes, mode, key, note, kind, up.getvalue(), method)
            except Exception as e:  # tampilkan pesan ramah
                st.error(f"Gagal memproses: {e}")
            bar.empty()

    stored = st.session_state.get("res")
    if stored:
        res_s, out_bytes_s, mode_s, key_s, note_s, kind_s, _in_bytes, method_s = stored
        ext, mime = OUT_EXT[kind_s]
        fname = ("terenkripsi." if mode_s == "encrypt" else "hasil_dekripsi.") + ext
        st.download_button(f"⬇️ Unduh hasil ({ext.upper()})", out_bytes_s, file_name=fname, mime=mime)
        st.markdown(f'<div class="status">Selesai dalam {res_s.elapsed:.2f} detik (metode {method_s}). '
                    f'Kirim kunci <b>terpisah</b> dari filenya.</div>', unsafe_allow_html=True)
        st.code(f"mu={key_s.mu!r}\nx0={key_s.x0!r}\ny0={key_s.y0!r}", language="text")
        if note_s:
            st.markdown(f'<div class="status">{note_s}</div>', unsafe_allow_html=True)

    st.markdown('<div class="status">Simpan sebagai <b>PNG</b> / <b>WAV</b> / <b>AVI</b> (lossless), '
                'bukan JPG/MP3/MP4. Lewat WhatsApp kirim sebagai <b>dokumen</b>.</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
stored = st.session_state.get("res")
shown_mode = stored[2] if stored else mode
shown_kind = stored[5] if stored else kind
st.markdown(f'<div class="head">{"Enkripsi" if shown_mode == "encrypt" else "Dekripsi"} '
            f'{ {"image": "Citra", "audio": "Suara", "video": "Video"}[shown_kind] }</div>'
            '<div class="headsub">Analisis Numerik Dinamika Ikeda Map dan Pengaruhnya terhadap '
            'Kualitas Enkripsi</div>', unsafe_allow_html=True)
st.markdown('<div class="edu">Aplikasi ini untuk <b>edukasi</b> (tugas Fisika Komputasi). Enkripsi chaos '
            'buatan sendiri belum teruji seperti AES, jadi jangan dipakai untuk data rahasia. Berkas diproses di '
            'server dan tidak disimpan oleh aplikasi ini.</div>', unsafe_allow_html=True)

tab_prev, tab_an, tab_chaos = st.tabs(["Pratinjau", "Analisis", "Analisis Chaos"])
pdf_prev, pdf_an, pdf_chaos = [], [], []     # isi untuk PDF

# ------------------------------ PRATINJAU ------------------------------
with tab_prev:
    if not stored:
        placeholder("Hasil pratinjau akan tampil di sini")
    else:
        res, out_b, mode_p, _k, _n, kind_p, in_b, _m = stored
        noun = {"image": "Citra", "audio": "Sinyal", "video": "Frame 1"}[kind_p]
        lab_in, lab_out = ((noun + " asli", noun + " terenkripsi") if mode_p == "encrypt"
                           else (noun + " terenkripsi", "Hasil dekripsi"))
        fig, ax = plt.subplots(2, 2, figsize=(9, 6.5), constrained_layout=True,
                               gridspec_kw={"height_ratios": [3, 1.6]})
        if kind_p == "audio":
            for a, sig, t in ((ax[0, 0], res.in_prev, lab_in), (ax[0, 1], res.out_prev, lab_out)):
                a.plot(np.arange(len(sig)) / res.sr, sig, lw=0.5, color=C["accent"])
                a.set_title(t)
                a.set_xlabel("waktu (detik, 8 detik pertama)")
                a.set_ylim(-1.05, 1.05)
        else:
            for a, im, t in ((ax[0, 0], res.in_prev, lab_in), (ax[0, 1], res.out_prev, lab_out)):
                a.imshow(im)
                a.set_title(t)
                a.axis("off")
        for a, h, t in ((ax[1, 0], res.hist_in, "Histogram " + lab_in.lower()),
                        (ax[1, 1], res.hist_out, "Histogram " + lab_out.lower())):
            a.bar(np.arange(256), h, width=1.0, color=C["accent2"])
            a.set_title(t)
            a.set_xlim(0, 255)
        pdf_prev.append(("judul", "Pratinjau dan histogram"))
        tampil_grafik(fig, pdf_prev)
        if kind_p == "audio":
            c1, c2 = st.columns(2)
            c1.markdown("**Putar masukan**")
            c1.audio(in_b, format="audio/wav")
            c2.markdown("**Putar hasil**" + (" (noise keras: kecilkan volume)" if mode_p == "encrypt" else ""))
            c2.audio(out_b, format="audio/wav")
        if kind_p == "video":
            st.caption("Pratinjau menampilkan frame pertama. Putar file AVI hasil dengan VLC.")
        if mode_p == "decrypt":
            st.caption("Jika hasil dekripsi masih tampak/terdengar acak: kunci atau metode salah (walau selisih "
                       "kunci sangat kecil), atau berkas sempat disimpan/dikirim dalam format lossy (JPG/MP3/MP4).")

# ------------------------------- ANALISIS ------------------------------
with tab_an:
    slot_an = st.empty()     # tombol simpan PDF
    if not stored:
        placeholder("Tabel dan grafik analisis tampil setelah proses selesai")
    else:
        res = stored[0]
        df = pd.DataFrame(res.metrics, columns=["Metrik", "Input", "Output", "Ideal / Keterangan"])
        st.dataframe(df, hide_index=True)
        pdf_an += [("judul", "Tabel metrik"), ("tabel", df)]
        for n in res.notes:
            st.caption(teks_pdf(pdf_an, "teks", n))
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
        for a, pr, t in ((ax[0], res.pairs_in, "Korelasi tetangga: input"),
                         (ax[1], res.pairs_out, "Korelasi tetangga: output")):
            a.scatter(pr[0], pr[1], s=2, alpha=0.35, color=C["accent2"])
            a.set_title(t)
            a.set_xlabel("nilai sampel/piksel (x)")
            a.set_ylabel("nilai tetangganya (y)")
            if stored[5] != "audio":
                a.set_xlim(0, 255)
                a.set_ylim(0, 255)
        pdf_an.append(("judul", "Korelasi tetangga"))
        tampil_grafik(fig, pdf_an)

# --------------------------- ANALISIS CHAOS ----------------------------
with tab_chaos:
    slot_chaos = st.empty()     # tombol simpan PDF
    pdf_chaos += [("teks", "Alur: analisis sistem → pilih parameter chaos → enkripsi → uji hasil"),
                  ("teks", "Peta Ikeda: t = 0.4 − 6/(1 + x² + y²);  x[n+1] = 1 + μ (x cos t − y sin t);  "
                           "y[n+1] = μ (x sin t + y cos t)")]
    st.markdown("**Alur:** analisis sistem → pilih parameter chaos → enkripsi → uji hasil")
    st.markdown("Peta Ikeda: $t = 0.4 - \\dfrac{6}{1+x^2+y^2}$, "
                "$x_{n+1} = 1 + \\mu\\,(x\\cos t - y\\sin t)$, "
                "$y_{n+1} = \\mu\\,(x\\sin t + y\\cos t)$ (di web, $\\mu$ = $u$)")
    if key is None:
        st.error("Isi kunci yang valid di panel kiri untuk memakai tab ini.")
    else:
        # ---- 1-2 dinamika, bifurkasi, Lyapunov
        st.markdown("### 1–2. Atraktor, diagram bifurkasi, dan eksponen Lyapunov")
        pdf_chaos.append(("judul", "1–2. Atraktor, diagram bifurkasi, dan eksponen Lyapunov"))
        xs, ys, u, uu, xx, lam = cached_dynamics(key.mu, key.x0, key.y0)
        fig = plt.figure(figsize=(10, 5.5), constrained_layout=True)
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5])
        a0 = fig.add_subplot(gs[:, 0])
        a0.plot(xs, ys, ".", ms=0.8, color=C["accent2"], alpha=0.6)
        a0.set_title(f"Atraktor (mu = {key.mu:g})")
        a0.set_xlabel("x")
        a0.set_ylabel("y")
        a1 = fig.add_subplot(gs[0, 1])
        a1.plot(uu, xx, ",", color=C["accent"], alpha=0.5)
        a1.axvline(key.mu, color=C["warn"], lw=1)
        a1.set_title("Diagram bifurkasi")
        a1.set_ylabel("x")
        a2 = fig.add_subplot(gs[1, 1], sharex=a1)
        a2.plot(u, lam[:, 0], color=C["accent2"], lw=1, label="λ₁")
        a2.plot(u, lam[:, 1], color=C["muted"], lw=0.7, label="λ₂")
        a2.axhline(0, color=C["danger"], lw=0.8)
        a2.fill_between(u, 0, lam[:, 0], where=lam[:, 0] > 0.01, color=C["warn"], alpha=0.25, label="chaos (λ₁ > 0)")
        a2.axvline(key.mu, color=C["warn"], lw=1)
        a2.set_xlabel("mu")
        a2.set_ylabel("Lyapunov")
        a2.legend(fontsize=7, loc="lower right")
        tampil_grafik(fig, pdf_chaos)
        frac = float((lam[:, 0] > 0.01).mean() * 100)
        st.caption(teks_pdf(pdf_chaos, "teks", f"Garis kuning = mu pada kunci saat ini. Pada rentang 0,3–1,0, {frac:.0f}% titik mu bersifat chaos "
                   "(λ₁ > 0). λ dihitung dengan Jacobian + dekomposisi QR; cek kebenaran: λ₁ + λ₂ = 2 ln mu "
                   "karena det J = mu². Chaos mulai muncul sekitar mu ≈ 0,63, diselingi jendela periodik "
                   "(λ₁ < 0) yang sebaiknya dihindari."))

        # ---- 3 titik tetap
        st.markdown("### 3. Titik tetap (Newton-Raphson) dan kestabilannya")
        u_fp = st.slider("Nilai mu untuk titik tetap", 0.30, 1.00, float(min(max(key.mu, 0.3), 1.0)), 0.01)
        fps = cached_fixed_points(float(u_fp))
        pdf_chaos.append(("judul", f"3. Titik tetap (Newton-Raphson) dan kestabilannya, mu = {u_fp:.2f}"))
        if fps:
            rows = [{"x*": round(r["x"], 10), "y*": round(r["y"], 10),
                     "|λ₁|": round(float(r["modulus"].max()), 4),
                     "|λ₂|": round(float(r["modulus"].min()), 4), "jenis": r["jenis"]} for r in fps]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            pdf_chaos.append(("tabel", pd.DataFrame(rows)))
            st.caption(teks_pdf(pdf_chaos, "teks", "Titik tetap memenuhi (x, y) = F(x, y). Newton-Raphson menyelesaikan G(p) = F(p) − p = 0 "
                       "dengan Jacobian J_G = J_F − I. Stabil jika kedua |nilai eigen| < 1. Titik tetap tak stabil "
                       "(pelana) tidak menarik orbit, sehingga orbit chaos bertahan di sekitarnya."))
            hist = cached_newton_history(float(u_fp), fps[0]["x"] + 0.3, fps[0]["y"] - 0.3)
            with st.expander("Contoh konvergensi Newton-Raphson (tebakan awal digeser 0,3 dari titik tetap pertama)"):
                hdf = pd.DataFrame(hist, columns=["iterasi", "x", "y", "|F(p) − p|"])
                st.dataframe(hdf.style.format({"x": "{:.10f}", "y": "{:.10f}", "|F(p) − p|": "{:.2e}"}),
                             hide_index=True)
            conv = hdf.copy()
            for col in ("x", "y"):
                conv[col] = conv[col].map("{:.10f}".format)
            conv["|F(p) − p|"] = conv["|F(p) − p|"].map("{:.2e}".format)
            pdf_chaos += [("teks", "Contoh konvergensi Newton-Raphson (tebakan awal digeser 0,3):"), ("tabel", conv)]
        else:
            st.write(teks_pdf(pdf_chaos, "teks", "Newton-Raphson tidak menemukan titik tetap pada rentang pencarian."))

        # ---- citra uji
        if kind == "image" and mode == "encrypt" and up is not None:
            im = Image.open(io.BytesIO(up.getvalue())).convert("RGB")
            im.thumbnail((MAX_SIDE_ANALYSIS, MAX_SIDE_ANALYSIS), Image.LANCZOS)
            test_arr = np.array(im)
            st.markdown(f"### 4–5. Sensitivitas kunci dan kualitas enkripsi (foto kamu, "
                        f"{test_arr.shape[1]}×{test_arr.shape[0]} px)")
        else:
            test_arr = ca.sample_image(MAX_SIDE_ANALYSIS)
            st.markdown("### 4–5. Sensitivitas kunci dan kualitas enkripsi (citra uji bawaan)")
            st.caption("Untuk menguji fotomu sendiri: pilih jenis Gambar + mode Enkripsi dan unggah foto di panel kiri. "
                       "Sifat chaos (bifurkasi, Lyapunov, titik tetap) sama untuk gambar, suara, dan video.")
        test_arr = np.ascontiguousarray(test_arr)
        sumber = "foto unggahan" if (kind == "image" and mode == "encrypt" and up is not None) else "citra uji bawaan"
        pdf_chaos += [("judul", f"4. Sensitivitas kunci ({sumber}, {test_arr.shape[1]}×{test_arr.shape[0]} px)"),
                      ("teks", "Enkripsi dengan kunci benar, dekripsi dengan kunci yang digeser sedikit (δ).")]

        st.markdown("**4. Sensitivitas kunci:** enkripsi dengan kunci benar, dekripsi dengan kunci yang digeser "
                    "sedikit (δ). Berhasil hanya jika semua piksel kembali benar.")
        rows = cached_key_sensitivity(test_arr.tobytes(), test_arr.shape, key.mu, key.x0, key.y0, method)
        sdf = pd.DataFrame(rows)
        sdf["delta"] = sdf["delta"].map(lambda v: f"{v:.0e}")
        sdf["dekripsi_berhasil"] = sdf["dekripsi_berhasil"].map({True: "berhasil", False: "GAGAL"})
        sdf = sdf.rename(columns={"piksel_benar_%": "piksel benar (%)", "NPCR_vs_asli_%": "NPCR vs asli (%)",
                                  "UACI_vs_asli_%": "UACI vs asli (%)", "dekripsi_berhasil": "dekripsi"})
        st.dataframe(sdf.style.format({"piksel benar (%)": "{:.2f}", "NPCR vs asli (%)": "{:.2f}",
                                       "UACI vs asli (%)": "{:.2f}"}), hide_index=True)
        sp = sdf.copy()
        for col in ("piksel benar (%)", "NPCR vs asli (%)", "UACI vs asli (%)"):
            sp[col] = sp[col].map("{:.2f}".format)
        pdf_chaos.append(("tabel", sp))
        pn, pu = ca.plaintext_sensitivity(test_arr, key, method)
        if method == "dasar":
            st.caption(teks_pdf(pdf_chaos, "teks", f"Sensitivitas terhadap citra asli (ubah 1 piksel): NPCR = {pn:.4f}%, UACI = {pu:.6f}%. "
                       "Hampir nol karena cipher XOR tidak punya difusi. Ini keterbatasan metode dasar; "
                       "metode diperkuat memperbaikinya (lihat tabel perbandingan metode)."))
        else:
            st.caption(teks_pdf(pdf_chaos, "teks", f"Sensitivitas terhadap citra asli (ubah 1 piksel): NPCR = {pn:.2f}%, UACI = {pu:.2f}% "
                       "(ideal 99,61% dan 33,46%): difusi membuat satu piksel memengaruhi seluruh citra sandi."))

        st.markdown("**5. Hubungan chaos dan kualitas enkripsi:** metrik di beberapa nilai mu")
        pdf_chaos.append(("judul", "5. Hubungan chaos dan kualitas enkripsi"))
        u_text = st.text_input("Daftar nilai mu (pisahkan dengan koma)", "0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00")
        try:
            u_list = tuple(float(s) for s in u_text.replace(";", ",").split(",") if s.strip())
            bad = [v for v in u_list if not (0 < v <= 1)]
        except ValueError:
            u_list, bad = (), [None]
        if not u_list or bad:
            st.error("Isi daftar mu dengan angka 0 < mu ≤ 1, dipisah koma.")
        else:
            cdf = pd.DataFrame(cached_compare(test_arr.tobytes(), test_arr.shape, u_list, key.mu, key.x0, key.y0, method))
            show = cdf.rename(columns={"u": "mu", "lyapunov_1": "λ₁", "entropi": "entropi", "corr_H": "korelasi H",
                                       "corr_V": "korelasi V", "corr_D": "korelasi D",
                                       "NPCR_%": "NPCR kunci (%)", "UACI_%": "UACI kunci (%)",
                                       "NPCR_citra_%": "NPCR citra (%)", "UACI_citra_%": "UACI citra (%)"})
            show = show[["mu", "λ₁", "perilaku", "entropi", "korelasi H", "korelasi V", "korelasi D",
                         "NPCR kunci (%)", "UACI kunci (%)", "NPCR citra (%)", "UACI citra (%)"]]
            st.dataframe(show.style.format({"mu": "{:.3f}", "λ₁": "{:+.4f}", "entropi": "{:.4f}",
                                            "korelasi H": "{:+.4f}", "korelasi V": "{:+.4f}",
                                            "korelasi D": "{:+.4f}", "NPCR kunci (%)": "{:.4f}",
                                            "UACI kunci (%)": "{:.4f}", "NPCR citra (%)": "{:.4f}",
                                            "UACI citra (%)": "{:.4f}"}),
                         hide_index=True)
            cp = show.copy()
            for col in cp.columns:
                if col != "perilaku":
                    fmt = "{:.3f}" if col == "mu" else "{:.4f}"
                    cp[col] = cp[col].map(fmt.format)
            pdf_chaos.append(("tabel", cp))
            st.caption(teks_pdf(pdf_chaos, "teks", f"Metode: {method}. NPCR/UACI kunci: antara dua citra sandi dari kunci yang x0-nya berbeda "
                       "10⁻¹⁰. NPCR/UACI citra: antara citra sandi dari citra asli yang beda 1 piksel. "
                       "Ideal: entropi = 8, korelasi ≈ 0, NPCR ≈ 99,61%, UACI ≈ 33,46%. "
                       "Pada mu non-chaos (λ₁ < 0), NPCR/UACI kunci bisa mendekati 0: kunci salah masih "
                       "bisa mendekripsi."))
            fig, ax = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
            ax[0].plot(cdf["u"], cdf["lyapunov_1"], "o-", color=C["accent2"])
            ax[0].axhline(0, color=C["danger"], lw=0.8)
            ax[0].set_title("λ₁")
            ax[1].plot(cdf["u"], cdf["entropi"], "o-", color=C["accent"])
            ax[1].axhline(8, color=C["muted"], ls="--", lw=0.8)
            ax[1].set_title("Entropi citra sandi")
            ax[2].plot(cdf["u"], cdf["NPCR_%"], "o-", color=C["warn"])
            ax[2].axhline(99.61, color=C["muted"], ls="--", lw=0.8)
            ax[2].set_title("NPCR (%)")
            for a in ax:
                a.set_xlabel("mu")
            tampil_grafik(fig, pdf_chaos)

        st.markdown("**6. Perbandingan metode dasar (UTS) vs diperkuat (UAS)** pada kunci saat ini")
        mdf = pd.DataFrame(cached_methods(test_arr.tobytes(), test_arr.shape, key.mu, key.x0, key.y0))
        mdf = mdf.rename(columns={"metode": "metode", "entropi": "entropi", "corr_H": "korelasi H",
                                  "corr_V": "korelasi V", "corr_D": "korelasi D",
                                  "NPCR_kunci_%": "NPCR kunci (%)", "UACI_kunci_%": "UACI kunci (%)",
                                  "NPCR_citra_%": "NPCR citra (%)", "UACI_citra_%": "UACI citra (%)",
                                  "piksel_benar_kunci_salah_%": "piksel benar, kunci salah 1e-10 (%)"})
        st.dataframe(mdf.style.format({c: "{:.4f}" for c in mdf.columns if c != "metode"}), hide_index=True)
        mp = mdf.copy()
        for col in mp.columns:
            if col != "metode":
                mp[col] = mp[col].map("{:.4f}".format)
        pdf_chaos += [("judul", "6. Perbandingan metode dasar (UTS) vs diperkuat (UAS)"), ("tabel", mp)]
        st.caption(teks_pdf(pdf_chaos, "teks", "Metode dasar sudah baik pada sensitivitas kunci tetapi gagal pada sensitivitas citra "
                   "(NPCR/UACI citra ≈ 0). Metode diperkuat memenuhi kedua-duanya, dan sumber acaknya "
                   "tetap Ikeda Map."))

# ------------------------------ SIMPAN PDF -----------------------------
NAMA_METODE = {"dasar": "Dasar (UTS)", "diperkuat": "Diperkuat (UAS)"}


def info_kunci(k):
    return f"Kunci: mu = {k.mu!r}, x0 = {k.x0!r}, y0 = {k.y0!r}"


if stored:
    an_lengkap = pdf_prev + pdf_an
    info_an = [f"Proses: {'Enkripsi' if stored[2] == 'encrypt' else 'Dekripsi'} "
               f"{ {'image': 'citra', 'audio': 'suara', 'video': 'video'}[stored[5]] }, metode {NAMA_METODE[stored[7]]}",
               info_kunci(stored[3])]
    slot_an.download_button("📄 Simpan semua Analisis (PDF)",
                            laporan_pdf.buat_pdf("Laporan Analisis ChaosCrypt", info_an, an_lengkap),
                            file_name="analisis_chaoscrypt.pdf", mime="application/pdf")
if key is not None:
    info_ch = [f"Metode: {NAMA_METODE[method]}", info_kunci(key)]
    slot_chaos.download_button("📄 Simpan semua Analisis Chaos (PDF)",
                              laporan_pdf.buat_pdf("Laporan Analisis Chaos Ikeda Map", info_ch, pdf_chaos),
                              file_name="analisis_chaos.pdf", mime="application/pdf")

st.markdown('<div style="text-align:center;font-size:.72rem;color:#5b6482;margin-top:32px">'
            f'{laporan_pdf.FOOTER}</div>', unsafe_allow_html=True)
