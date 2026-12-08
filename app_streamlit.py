"""
app_streamlit.py - ChaosCrypt versi web (Streamlit)

Jalankan lokal:   streamlit run app_streamlit.py
Deploy gratis:    Streamlit Community Cloud (hubungkan repo GitHub, main file = app_streamlit.py)
"""

import io
from dataclasses import replace

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import chaos_analysis as ca  # noqa: E402
import chaos_core as core  # noqa: E402
from chaos_core import Key  # noqa: E402

st.set_page_config(page_title="ChaosCrypt - Ikeda Map", page_icon="🔐", layout="wide")

MAX_SIDE_ENC = 2000      # batas sisi terpanjang untuk enkripsi/dekripsi (menjaga server)
MAX_SIDE_ANALYSIS = 192  # citra dikecilkan untuk tab analisis supaya cepat


# ----------------------------------------------------------------------
# Bantuan
# ----------------------------------------------------------------------

def parse_key(mu_s, x0_s, y0_s):
    """Ubah teks kunci jadi Key. Kembalikan (Key, pesan_error)."""
    try:
        mu, x0, y0 = float(mu_s.replace(",", ".")), float(x0_s.replace(",", ".")), float(y0_s.replace(",", "."))
    except ValueError:
        return None, "Kunci harus berupa angka (contoh: 0.9, 0.1, 0.1)."
    if not (0.0 < mu <= 1.0):
        return None, "u (mu) harus di antara 0 dan 1 (di atas 1 orbit Ikeda bisa lepas ke tak hingga)."
    if not (abs(x0) < 50 and abs(y0) < 50):
        return None, "x0 dan y0 sebaiknya bernilai kecil (|nilai| < 50)."
    return Key(mu=mu, x0=x0, y0=y0), None


def key_inputs(prefix):
    c1, c2, c3 = st.columns(3)
    mu_s = c1.text_input("u (mu)", "0.8", key=f"{prefix}_mu",
                         help="Parameter utama Ikeda Map, 0 < u <= 1. Lihat tab Analisis Chaos untuk memilihnya.")
    x0_s = c2.text_input("x0", "0.1", key=f"{prefix}_x0")
    y0_s = c3.text_input("y0", "0.1", key=f"{prefix}_y0")
    return parse_key(mu_s, x0_s, y0_s)


def load_image(file, max_side):
    img = Image.open(file)
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
        st.info(f"Gambar dikecilkan ke maksimal {max_side}px pada sisi terpanjang agar server tidak berat.")
    return np.array(img)


def to_png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def hist_figure(plain, cipher):
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
    for a, data, title in ((ax[0], plain, "Histogram citra asli"), (ax[1], cipher, "Histogram citra sandi")):
        a.bar(np.arange(256), np.bincount(data.ravel(), minlength=256), width=1.0, color="#3b6ea5")
        a.set_title(title, fontsize=10)
        a.set_xlabel("nilai piksel")
    ax[0].set_ylabel("frekuensi")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Komputasi analisis (di-cache supaya tidak dihitung ulang tiap interaksi)
# ----------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def cached_bifurcation(u_min, u_max, n_u):
    u, uu, xx = ca.bifurcation_data(u_min, u_max, n_u)
    lam = ca.lyapunov_spectrum(u)
    return u, uu, xx, lam


@st.cache_data(show_spinner=False)
def cached_fixed_points(u):
    return ca.fixed_points(u)


@st.cache_data(show_spinner=False)
def cached_newton_history(u, x, y):
    _, ok, hist = ca.newton_fixed_point(u, (x, y))
    return ok, hist


@st.cache_data(show_spinner=False)
def cached_compare(arr_bytes, shape, u_list, mu, x0, y0, delta):
    arr = np.frombuffer(arr_bytes, dtype=np.uint8).reshape(shape)
    return ca.compare_across_u(arr, list(u_list), Key(mu, x0, y0), delta=delta)


@st.cache_data(show_spinner=False)
def cached_key_sensitivity(arr_bytes, shape, mu, x0, y0):
    arr = np.frombuffer(arr_bytes, dtype=np.uint8).reshape(shape)
    return ca.key_sensitivity(arr, Key(mu, x0, y0))


# ----------------------------------------------------------------------
# Tampilan
# ----------------------------------------------------------------------

st.title("🔐 ChaosCrypt — Enkripsi Citra dengan Ikeda Map")
st.caption("Analisis Numerik Dinamika Ikeda Map dan Pengaruhnya terhadap Kualitas Enkripsi")
st.warning("Aplikasi ini untuk **edukasi** (tugas Fisika Komputasi). Enkripsi chaos buatan sendiri belum "
           "teruji seperti AES, jadi **jangan dipakai untuk data rahasia**. Foto diproses di server "
           "dan tidak disimpan oleh aplikasi ini.", icon="⚠️")

tab_enc, tab_dec, tab_chaos = st.tabs(["🔒 Enkripsi", "🔓 Dekripsi", "📈 Analisis Chaos"])

# ---------------------------- ENKRIPSI --------------------------------
with tab_enc:
    st.subheader("Enkripsi foto")
    st.write("Unggah foto, masukkan kunci, lalu unduh hasil terenkripsi (**PNG**).")
    f = st.file_uploader("Foto (PNG / JPG)", type=["png", "jpg", "jpeg", "bmp", "webp"], key="enc_file")
    key_e, err_e = key_inputs("enc")
    if err_e:
        st.error(err_e)
    elif key_e is not None:
        lam1, reg = ca.key_quality(key_e)
        if lam1 > 0.01:
            st.success(f"Kunci ini bersifat **chaos** (λ₁ = {lam1:+.3f}). Cocok untuk enkripsi.")
        else:
            st.error(f"Kunci ini TIDAK chaos (λ₁ = {lam1:+.3f}, {reg}). Keystream-nya periodik/konvergen "
                     "sehingga enkripsi lemah. Pilih u lain (lihat tab Analisis Chaos).")
    if f is not None and key_e is not None and not err_e:
        arr = load_image(f, MAX_SIDE_ENC)
        cipher = np.bitwise_xor(arr, core.keystream(arr.size, key_e).reshape(arr.shape))
        c1, c2 = st.columns(2)
        c1.image(arr, caption="Citra asli", use_container_width=True)
        c2.image(cipher, caption="Citra terenkripsi", use_container_width=True)
        st.download_button("⬇️ Unduh hasil terenkripsi (PNG)", to_png_bytes(cipher),
                           file_name="terenkripsi.png", mime="image/png")
        st.code(f"Kunci: u={key_e.mu!r}  x0={key_e.x0!r}  y0={key_e.y0!r}", language="text")
        st.info("Catatan pengiriman: simpan/kirim sebagai **PNG** (JPG mengubah nilai piksel sehingga dekripsi "
                "rusak). Lewat WhatsApp, kirim sebagai **dokumen**, bukan foto. Kirim kunci **terpisah** dari gambar.")

# ---------------------------- DEKRIPSI --------------------------------
with tab_dec:
    st.subheader("Dekripsi foto")
    st.write("Unggah foto terenkripsi (PNG), masukkan kunci yang **sama persis**, lalu foto asli akan kembali.")
    f2 = st.file_uploader("Foto terenkripsi (PNG)", type=["png", "bmp"], key="dec_file")
    key_d, err_d = key_inputs("dec")
    if err_d:
        st.error(err_d)
    if f2 is not None and key_d is not None and not err_d:
        arr = load_image(f2, MAX_SIDE_ENC)
        plain = np.bitwise_xor(arr, core.keystream(arr.size, key_d).reshape(arr.shape))
        c1, c2 = st.columns(2)
        c1.image(arr, caption="Citra terenkripsi", use_container_width=True)
        c2.image(plain, caption="Hasil dekripsi", use_container_width=True)
        st.download_button("⬇️ Unduh hasil dekripsi (PNG)", to_png_bytes(plain),
                           file_name="hasil_dekripsi.png", mime="image/png")
        st.caption("Jika hasilnya masih tampak acak, kunci salah (walau hanya selisih sangat kecil) atau "
                   "gambar sempat disimpan/dikirim sebagai JPG.")

# ------------------------- ANALISIS CHAOS -----------------------------
with tab_chaos:
    st.subheader("Alur: analisis sistem → pilih parameter chaos → enkripsi → uji hasil")
    st.markdown(
        "Peta Ikeda: $t = 0.4 - \\dfrac{6}{1+x^2+y^2}$, "
        "$x_{n+1} = 1 + u\\,(x\\cos t - y\\sin t)$, "
        "$y_{n+1} = u\\,(x\\sin t + y\\cos t)$")

    # ---- 1 & 2: bifurkasi + Lyapunov
    st.markdown("### 1–2. Diagram bifurkasi dan eksponen Lyapunov")
    c1, c2, c3 = st.columns(3)
    u_min = c1.number_input("u minimum", 0.0, 1.0, 0.3, 0.05)
    u_max = c2.number_input("u maksimum", 0.0, 1.0, 1.0, 0.05)
    n_u = c3.slider("Jumlah titik u", 100, 800, 500, 50)
    if u_max <= u_min:
        st.error("u maksimum harus lebih besar dari u minimum.")
    else:
        u, uu, xx, lam = cached_bifurcation(float(u_min), float(u_max), int(n_u))
        fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        ax[0].plot(uu, xx, ",k", alpha=0.4)
        ax[0].set_ylabel("x (setelah transient)")
        ax[0].set_title("Diagram bifurkasi")
        ax[1].plot(u, lam[:, 0], "b-", lw=0.9, label="λ₁ (terbesar)")
        ax[1].plot(u, lam[:, 1], color="gray", lw=0.7, label="λ₂")
        ax[1].axhline(0, color="r", lw=0.8)
        ax[1].fill_between(u, 0, lam[:, 0], where=lam[:, 0] > 0.01, color="orange", alpha=0.3, label="chaos (λ₁ > 0)")
        ax[1].set_xlabel("u")
        ax[1].set_ylabel("eksponen Lyapunov")
        ax[1].legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        frac = float((lam[:, 0] > 0.01).mean() * 100)
        st.caption(f"Pada rentang ini, {frac:.0f}% titik u bersifat chaos (λ₁ > 0). "
                   "λ₁ dihitung dengan Jacobian + dekomposisi QR; cek kebenaran: λ₁ + λ₂ = 2 ln u "
                   "karena det J = u².")
        st.info("Pada u kecil orbit konvergen ke titik/siklus (λ₁ < 0). Chaos mulai muncul sekitar u ≈ 0.63, "
                "diselingi jendela periodik (λ₁ < 0) yang tampak sebagai lekukan turun di grafik Lyapunov. "
                "Hindari u di jendela periodik untuk enkripsi.")

    # ---- 3: titik tetap
    st.markdown("### 3. Titik tetap (Newton-Raphson) dan kestabilannya")
    u_fp = st.slider("Nilai u untuk titik tetap", 0.30, 1.00, 0.80, 0.01, key="u_fp")
    fps = cached_fixed_points(float(u_fp))
    if fps:
        rows = []
        for r in fps:
            rows.append({"x*": round(r["x"], 10), "y*": round(r["y"], 10),
                         "|λ₁|": round(float(r["modulus"].max()), 4),
                         "|λ₂|": round(float(r["modulus"].min()), 4),
                         "jenis": r["jenis"]})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("Titik tetap memenuhi (x, y) = F(x, y). Newton-Raphson menyelesaikan G(p) = F(p) − p = 0 "
                   "dengan Jacobian J_G = J_F − I. Titik tetap stabil jika kedua |nilai eigen| < 1. "
                   "Titik tetap yang tak stabil (pelana) tidak menarik orbit, sehingga orbit chaos dapat bertahan "
                   "di sekitarnya.")
        x_s, y_s = fps[0]["x"] + 0.3, fps[0]["y"] - 0.3
        ok, hist = cached_newton_history(float(u_fp), x_s, y_s)
        hdf = pd.DataFrame(hist, columns=["iterasi", "x", "y", "|F(p) − p|"])
        with st.expander("Contoh konvergensi Newton-Raphson (tebakan awal digeser 0,3 dari titik tetap pertama)"):
            st.dataframe(hdf.style.format({"x": "{:.10f}", "y": "{:.10f}", "|F(p) − p|": "{:.2e}"}),
                         use_container_width=True, hide_index=True)
    else:
        st.write("Newton-Raphson tidak menemukan titik tetap pada rentang pencarian.")

    # ---- 4 & 5 membutuhkan citra
    st.markdown("### 4–5. Sensitivitas kunci dan kualitas enkripsi")
    f3 = st.file_uploader("Foto untuk diuji (opsional; jika kosong dipakai citra uji bawaan)",
                          type=["png", "jpg", "jpeg", "bmp", "webp"], key="chaos_file")
    if f3 is not None:
        img = Image.open(f3).convert("RGB")
        img.thumbnail((MAX_SIDE_ANALYSIS, MAX_SIDE_ANALYSIS), Image.LANCZOS)
        test_arr = np.array(img)
        st.caption(f"Foto dikecilkan ke {test_arr.shape[1]}×{test_arr.shape[0]} px untuk analisis.")
    else:
        test_arr = ca.sample_image(MAX_SIDE_ANALYSIS)
    test_arr = np.ascontiguousarray(test_arr)

    c1, c2, c3 = st.columns(3)
    base_x0 = c1.text_input("x0 untuk uji", "0.1", key="an_x0")
    base_y0 = c2.text_input("y0 untuk uji", "0.1", key="an_y0")
    u_key = c3.text_input("u untuk uji sensitivitas kunci", "0.8", key="an_u")
    base, err = parse_key(u_key, base_x0, base_y0)
    if err:
        st.error(err)
    else:
        st.markdown("**4. Sensitivitas kunci** — enkripsi dengan kunci benar, dekripsi dengan kunci yang digeser "
                    "sedikit (δ). Dekripsi berhasil hanya jika semua piksel kembali benar.")
        rows = cached_key_sensitivity(test_arr.tobytes(), test_arr.shape, base.mu, base.x0, base.y0)
        df = pd.DataFrame(rows)
        df["delta"] = df["delta"].map(lambda v: f"{v:.0e}")
        df["dekripsi_berhasil"] = df["dekripsi_berhasil"].map({True: "berhasil", False: "GAGAL"})
        st.dataframe(df.rename(columns={"piksel_benar_%": "piksel benar (%)",
                                        "NPCR_vs_asli_%": "NPCR vs asli (%)",
                                        "UACI_vs_asli_%": "UACI vs asli (%)",
                                        "dekripsi_berhasil": "dekripsi"})
                     .style.format({"piksel benar (%)": "{:.2f}", "NPCR vs asli (%)": "{:.2f}",
                                    "UACI vs asli (%)": "{:.2f}"}),
                     use_container_width=True, hide_index=True)
        pn, pu = ca.plaintext_sensitivity(test_arr, base)
        st.caption(f"Sensitivitas terhadap citra asli (ubah 1 piksel): NPCR = {pn:.4f}%, UACI = {pu:.6f}%. "
                   "Nilainya hampir nol karena cipher XOR tidak punya difusi; ini keterbatasan metode "
                   "(bukan kesalahan hitung).")

        st.markdown("**5. Hubungan chaos dan kualitas enkripsi** — metrik di beberapa nilai u")
        u_text = st.text_input("Daftar nilai u (pisahkan dengan koma)", "0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00")
        try:
            u_list = tuple(float(s) for s in u_text.replace(";", ",").split(",") if s.strip())
            bad = [v for v in u_list if not (0 < v <= 1)]
        except ValueError:
            u_list, bad = (), [None]
        if not u_list or bad:
            st.error("Isi daftar u dengan angka 0 < u ≤ 1, dipisah koma.")
        else:
            res = cached_compare(test_arr.tobytes(), test_arr.shape, u_list, base.mu, base.x0, base.y0, 1e-10)
            cdf = pd.DataFrame(res)
            show = cdf.rename(columns={"u": "u", "lyapunov_1": "λ₁", "perilaku": "perilaku",
                                       "entropi": "entropi", "corr_H": "korelasi H",
                                       "corr_V": "korelasi V", "corr_D": "korelasi D",
                                       "NPCR_%": "NPCR (%)", "UACI_%": "UACI (%)"})
            show = show[["u", "λ₁", "perilaku", "entropi", "korelasi H", "korelasi V", "korelasi D",
                         "NPCR (%)", "UACI (%)"]]
            st.dataframe(show.style.format({"u": "{:.3f}", "λ₁": "{:+.4f}", "entropi": "{:.4f}",
                                            "korelasi H": "{:+.4f}", "korelasi V": "{:+.4f}",
                                            "korelasi D": "{:+.4f}", "NPCR (%)": "{:.4f}",
                                            "UACI (%)": "{:.4f}"}),
                         use_container_width=True, hide_index=True)
            st.caption("Citra sandi dihitung dari kunci dengan u berbeda. NPCR/UACI diukur antara dua citra sandi "
                       "dari kunci yang x0-nya hanya berbeda 10⁻¹⁰. Nilai ideal: entropi = 8, korelasi ≈ 0, "
                       "NPCR ≈ 99.61%, UACI ≈ 33.46%.")
            fig, ax = plt.subplots(1, 3, figsize=(10, 3))
            ax[0].plot(cdf["u"], cdf["lyapunov_1"], "o-")
            ax[0].axhline(0, color="r", lw=0.8)
            ax[0].set_title("λ₁")
            ax[1].plot(cdf["u"], cdf["entropi"], "o-", color="green")
            ax[1].axhline(8, color="gray", ls="--", lw=0.8)
            ax[1].set_title("Entropi citra sandi")
            ax[2].plot(cdf["u"], cdf["NPCR_%"], "o-", color="purple")
            ax[2].axhline(99.61, color="gray", ls="--", lw=0.8)
            ax[2].set_title("NPCR (%)")
            for a in ax:
                a.set_xlabel("u")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("**Histogram dan entropi citra uji**")
        cipher = ca.xor_cipher(test_arr, base)
        m = ca.image_metrics(test_arr, cipher)
        st.pyplot(hist_figure(test_arr, cipher))
        plt.close("all")
        st.caption(f"Entropi citra asli = {m['entropi_asli']:.4f} bit/byte, citra sandi = "
                   f"{m['entropi_sandi']:.4f} bit/byte (ideal = 8).")
