import io
import re

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

st.set_page_config(page_title="AI Audit & Akuntansi Desa", page_icon="📒", layout="wide")

MODEL_DEFAULT = "gemini-3.8-flash"
KOLOM = ["kode", "uraian", "kelompok", "anggaran", "realisasi", "metode_bayar", "bukti"]
KELOMPOK_30 = "siltap_tunjangan"   # penghasilan tetap, tunjangan, jaminan sosial aparatur & BPD
KELOMPOK_70 = "kegiatan"           # belanja desa lainnya

SYSTEM_PROMPT = """Anda asisten audit dan akuntansi keuangan desa di Indonesia.
Aturan menjawab:
1. Jawab dalam Bahasa Indonesia yang jelas.
2. Acuan utama: UU 6/2014 tentang Desa beserta perubahannya (UU 3/2024), PP 16/2026,
   dan Permendagri 20/2018 tentang Pengelolaan Keuangan Desa (sepanjang tidak bertentangan
   dengan aturan yang lebih tinggi).
3. Jika ada DOKUMEN RUJUKAN, utamakan isinya dan sebutkan bagian yang dipakai.
4. Jangan mengarang nomor pasal, angka, atau fakta. Jika tidak yakin, katakan perlu diverifikasi.
5. Temuan audit adalah indikasi awal, bukan kesimpulan adanya kecurangan.
6. Jika pertanyaan di luar topik desa, audit, atau akuntansi, tolak dengan sopan."""


def baca_secret(nama, default=""):
    try:
        return st.secrets.get(nama, default)
    except Exception:  # file secrets.toml belum ada
        return default


def tanya_ai(isi):
    """Kirim ke Gemini. Mengembalikan teks jawaban atau None bila gagal."""
    if not api_key:
        st.warning("Masukkan API key di sidebar terlebih dahulu.")
        return None
    try:
        client = genai.Client(api_key=api_key)
        respons = client.models.generate_content(
            model=model,
            contents=isi,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.2),
        )
        if not respons.text:
            st.error("AI tidak mengembalikan jawaban. Coba ubah pertanyaan.")
            return None
        return respons.text
    except Exception as e:
        st.error(f"Gagal memanggil AI: {e}")
        return None


@st.cache_data
def baca_dokumen(nama, data):
    if nama.lower().endswith(".pdf"):
        halaman = PdfReader(io.BytesIO(data)).pages
        return "\n".join(f"[hal. {i}] {h.extract_text() or ''}" for i, h in enumerate(halaman, 1))
    return data.decode("utf-8", errors="ignore")


def siapkan_data(df):
    """Rapikan data dan tolak data yang tidak valid (jangan diam-diam dianggap nol)."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    kurang = [k for k in KOLOM if k not in df.columns]
    if kurang:
        raise ValueError(f"Kolom tidak ditemukan: {', '.join(kurang)}")
    df = df.dropna(how="all")
    if df.empty:
        raise ValueError("File tidak berisi data.")
    for k in ["anggaran", "realisasi"]:
        # "500.000" jangan sampai terbaca 500
        if df[k].map(lambda v: isinstance(v, str) and bool(re.search(r"[.,]\d{3}", v))).any():
            raise ValueError(f"Kolom '{k}' tidak boleh memakai pemisah ribuan. Tulis 500000, bukan 500.000.")
        angka = pd.to_numeric(df[k], errors="coerce")
        if angka.isna().any() or (angka < 0).any():
            raise ValueError(f"Kolom '{k}' harus berisi angka positif atau 0, tanpa 'Rp' dan tanpa titik ribuan.")
        df[k] = angka
    for k in ["kode", "uraian", "kelompok", "metode_bayar", "bukti"]:
        df[k] = df[k].fillna("").astype(str).str.strip()
    for k in ["kelompok", "metode_bayar", "bukti"]:
        df[k] = df[k].str.lower()
    sah = {"kelompok": {KELOMPOK_30, KELOMPOK_70},
           "metode_bayar": {"tunai", "nontunai", "-"},
           "bukti": {"ada", "tidak", "-"}}
    for k, nilai in sah.items():
        salah = sorted(set(df[k]) - nilai)
        if salah:
            raise ValueError(f"Isi kolom '{k}' tidak dikenal: {salah}. Pilihan: {sorted(nilai)}")
    if ((df["realisasi"] > 0) & ((df["metode_bayar"] == "-") | (df["bukti"] == "-"))).any():
        raise ValueError("Baris yang sudah ada realisasi wajib mengisi metode_bayar dan bukti.")
    return df.reset_index(drop=True)


def uji_audit(df, batas_serapan):
    """Pemeriksaan dengan rumus pasti (bukan AI)."""
    temuan = []

    def catat(baris, jenis, rincian, risiko):
        temuan.append({"kode": baris["kode"], "uraian": baris["uraian"],
                       "temuan": jenis, "rincian": rincian, "risiko": risiko})

    for _, b in df.iterrows():
        a, r = b["anggaran"], b["realisasi"]
        if r > a:
            catat(b, "Realisasi melebihi anggaran", f"Lebih Rp{r - a:,.0f}", "Tinggi")
        if r > 0 and b["bukti"] == "tidak":
            catat(b, "Bukti transaksi tidak ada", f"Realisasi Rp{r:,.0f}", "Tinggi")
        if r > 0 and b["metode_bayar"] == "tunai":
            catat(b, "Pembayaran tunai", "Cek dasar pengecualian dari kewajiban nontunai", "Sedang")
        if a > 0 and r / a * 100 < batas_serapan:
            catat(b, "Serapan rendah", f"{r / a:.0%} dari anggaran", "Rendah")
    for kode in df.loc[df["kode"].duplicated(), "kode"].unique():
        baris = df[df["kode"] == kode].iloc[0]
        catat(baris, "Kode ganda", "Periksa kemungkinan pencatatan dua kali", "Sedang")
    return pd.DataFrame(temuan, columns=["kode", "uraian", "temuan", "rincian", "risiko"])


def komposisi_belanja(df):
    """Porsi belanja kegiatan (min. 70%) vs siltap & tunjangan (maks. 30%), dari anggaran."""
    total = df["anggaran"].sum()
    if total <= 0:
        return None
    return df.loc[df["kelompok"] == KELOMPOK_70, "anggaran"].sum() / total * 100


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Pengaturan")
    api_key = baca_secret("GEMINI_API_KEY") or st.text_input("Gemini API key", type="password")
    model = baca_secret("GEMINI_MODEL", MODEL_DEFAULT)
    st.caption(f"Model: {model}")
    st.warning("Gunakan data contoh atau data anonim. Jangan unggah NIK, nomor rekening, "
               "atau data rahasia desa.")

st.title("📒 AI Audit & Akuntansi Desa")
st.caption("Alat bantu belajar. Hasilnya wajib diverifikasi oleh manusia.")
tab_tanya, tab_audit, tab_jurnal = st.tabs(["💬 Tanya Jawab", "🔍 Audit APB Desa", "🧾 Bantu Jurnal"])

# ---------- Tab 1: tanya jawab ----------
with tab_tanya:
    berkas = st.file_uploader("Dokumen rujukan (opsional, PDF/TXT)", type=["pdf", "txt"],
                              accept_multiple_files=True)
    rujukan = "\n\n".join(f"### {f.name}\n{baca_dokumen(f.name, f.getvalue())}" for f in berkas or [])
    if berkas and len(rujukan.strip()) < 200:
        st.warning("Teks dokumen hampir tidak terbaca. PDF hasil scan perlu di-OCR dulu.")
    if len(rujukan) > 300_000:
        rujukan = rujukan[:300_000]
        st.warning("Dokumen terlalu panjang; hanya bagian awal yang dibaca. Unggah bab yang relevan saja.")

    st.session_state.setdefault("riwayat", [])
    if st.button("Hapus percakapan"):
        st.session_state.riwayat = []
    for pesan in st.session_state.riwayat:
        with st.chat_message(pesan["peran"]):
            st.markdown(pesan["teks"])

    pertanyaan = st.chat_input("Contoh: Apa saja tahapan pengelolaan keuangan desa?")
    if pertanyaan:
        with st.chat_message("user"):
            st.markdown(pertanyaan)
        dialog = "\n".join(f"{p['peran']}: {p['teks']}" for p in st.session_state.riwayat[-6:])
        prompt = (f"DOKUMEN RUJUKAN:\n{rujukan or '(tidak ada)'}\n\n"
                  f"PERCAKAPAN SEBELUMNYA:\n{dialog}\n\nPERTANYAAN:\n{pertanyaan}")
        with st.spinner("Menyusun jawaban..."):
            jawaban = tanya_ai(prompt)
        if jawaban:
            with st.chat_message("assistant"):
                st.markdown(jawaban)
            st.session_state.riwayat += [{"peran": "user", "teks": pertanyaan},
                                         {"peran": "assistant", "teks": jawaban}]

# ---------- Tab 2: audit ----------
with tab_audit:
    st.write("Unggah realisasi APB Desa (CSV atau Excel) dengan kolom: " + ", ".join(KOLOM))
    data = st.file_uploader("File realisasi", type=["csv", "xlsx"])
    batas = st.slider("Batas serapan dianggap rendah (%)", 0, 100, 50,
                      help="Ambang pilihan auditor, bukan ketentuan peraturan.")
    if data:
        try:
            mentah = (pd.read_csv(data, sep=None, engine="python", dtype={"kode": str, "anggaran": str, "realisasi": str})
                      if data.name.lower().endswith(".csv")
                      else pd.read_excel(data, dtype={"kode": str}))
            df = siapkan_data(mentah)
        except Exception as e:
            st.error(f"Data tidak bisa diproses. {e}")
        else:
            st.dataframe(df, width="stretch", hide_index=True)
            total_a, total_r = df["anggaran"].sum(), df["realisasi"].sum()
            k1, k2, k3 = st.columns(3)
            k1.metric("Total anggaran belanja", f"Rp{total_a:,.0f}")
            k2.metric("Total realisasi", f"Rp{total_r:,.0f}")
            k3.metric("Serapan", f"{total_r / total_a:.1%}" if total_a else "-")

            porsi = komposisi_belanja(df)
            if porsi is not None:
                pesan = (f"Belanja kegiatan {porsi:.1f}% dan siltap/tunjangan {100 - porsi:.1f}% "
                         "(PP 16/2026 Pasal 121: minimal 70% dan maksimal 30%).")
                (st.success if porsi >= 70 else st.error)(pesan)
                st.caption("Hitungan sederhana. Cek pengecualian di Pasal 121 sebelum menyimpulkan.")

            temuan = uji_audit(df, batas)
            st.subheader(f"Indikasi temuan: {len(temuan)}")
            st.dataframe(temuan, width="stretch", hide_index=True)
            st.download_button("Unduh temuan (CSV)", temuan.to_csv(index=False).encode("utf-8-sig"),
                               "temuan_audit.csv", "text/csv")

            if st.button("Buat draf laporan temuan dengan AI", type="primary"):
                prompt = (
                    "Susun draf temuan audit dari data berikut dengan format kondisi, kriteria, "
                    "penyebab (tulis sebagai kemungkinan yang harus dikonfirmasi), akibat, rekomendasi, "
                    "dan bukti yang perlu diminta. Jangan menambah angka atau temuan baru.\n\n"
                    f"Total anggaran: {total_a}\nTotal realisasi: {total_r}\n"
                    f"Porsi belanja kegiatan: {porsi}\n\nTEMUAN:\n{temuan.to_csv(index=False)}")
                with st.spinner("Menyusun laporan..."):
                    laporan = tanya_ai(prompt)
                if laporan:
                    st.session_state.laporan = (data.name, laporan)
            if st.session_state.get("laporan", ("", ""))[0] == data.name:
                st.markdown(st.session_state.laporan[1])
                st.download_button("Unduh draf laporan", st.session_state.laporan[1], "draf_laporan.md")

# ---------- Tab 3: jurnal ----------
with tab_jurnal:
    transaksi = st.text_area("Tulis transaksi desa",
                             placeholder="Contoh: Diterima Dana Desa tahap I Rp300.000.000 ke Rekening Kas Desa.")
    if st.button("Buat usulan jurnal"):
        if not transaksi.strip():
            st.warning("Isi transaksinya dulu.")
        else:
            with st.spinner("Menganalisis..."):
                hasil = tanya_ai(
                    "Buat usulan pencatatan untuk transaksi desa berikut: akun debit dan kredit (tabel), "
                    "buku yang dipakai bendahara (BKU, buku pembantu), bukti pendukung, pajak yang perlu "
                    "dicek, dan asumsi Anda. Jika informasi kurang, tanyakan.\n\n" + transaksi)
            if hasil:
                st.markdown(hasil)
