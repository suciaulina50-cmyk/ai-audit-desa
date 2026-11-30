import csv
import io
import json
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


# Nama kolom yang sering dipakai, urut dari yang paling cocok
SINONIM = {
    "anggaran": ["anggaran", "pagu", "apbdes", "apb desa", "target"],
    "realisasi": ["realisasi"],
    "uraian": ["uraian", "nama kegiatan", "rincian", "keterangan", "kegiatan", "nama"],
    "kode": ["kode", "rekening", "kd"],
    "kelompok": ["kelompok"],
    "metode_bayar": ["metode_bayar", "metode bayar", "cara bayar", "pembayaran"],
    "bukti": ["bukti"],
}
BUKAN_NILAI = ["%", "persen", "sisa", "lebih", "kurang", "selisih"]


def ke_angka(v):
    """Baca 1000000, 'Rp 1.000.000,00', '1,000,000.00', '(5.000)'. None bila tidak terbaca."""
    if isinstance(v, (int, float)):
        return None if pd.isna(v) else float(v)
    t = re.sub(r"(?i)rp\.?|\s", "", str(v))
    if t.endswith(",-"):
        t = t[:-2]
    minus = t.startswith("-") or (t.startswith("(") and t.endswith(")"))
    t = t.strip("()-")
    if not re.fullmatch(r"\d[\d.,]*", t):
        return None
    for p, q in ((".", ","), (",", ".")):   # "1.1.1" itu kode, bukan angka
        if t.count(p) > 1 and not re.fullmatch(rf"\d{{1,3}}(\{p}\d{{3}})+(\{q}\d+)?", t):
            return None
    if "." in t and "," in t:
        desimal = "." if t.rfind(".") > t.rfind(",") else ","
        t = t.replace("," if desimal == "." else ".", "").replace(desimal, ".")
    elif "." in t or "," in t:
        p = "." if "." in t else ","
        ribuan = t.count(p) > 1 or len(t.split(p)[-1]) == 3
        t = t.replace(p, "" if ribuan else ".")
    try:
        return -float(t) if minus else float(t)
    except ValueError:
        return None


def teks(v):
    return "" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v).strip()


def baca_tabel(nama, data):
    """Baca CSV/Excel apa adanya (tanpa menganggap baris pertama judul). Hasil: {sheet: tabel}."""
    if nama.lower().endswith(".csv"):
        try:
            isi = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            isi = data.decode("latin-1")
        contoh = isi[:5000]
        pemisah = max([";", "\t", "|", ","], key=contoh.count)
        return {"CSV": pd.DataFrame(list(csv.reader(io.StringIO(isi), delimiter=pemisah)))}
    return pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, dtype=object)


def cari_baris_judul(tabel):
    skor = []
    for i in range(min(40, len(tabel))):
        sel = [teks(v).lower() for v in tabel.iloc[i]]
        skor.append(sum(any(len(c) < 40 and any(n in c for n in nama) for c in sel) for nama in SINONIM.values()))
    return skor.index(max(skor)) if skor and max(skor) > 0 else 0


def beri_judul(tabel, i):
    judul = []
    for n, v in enumerate(tabel.iloc[i], 1):
        j = teks(v) or f"Kolom {n}"
        judul.append(f"{j} ({n})" if j in judul else j)
    isi = tabel.iloc[i + 1:].copy()
    isi.columns = judul
    return isi


def tebak_kolom(judul):
    peta, dipakai = {}, set()
    for kunci, daftar in SINONIM.items():
        peta[kunci] = None
        for n in daftar:
            cocok = [j for j in judul if n in j.lower() and j not in dipakai
                     and not (kunci in ("anggaran", "realisasi") and any(x in j.lower() for x in BUKAN_NILAI))]
            if cocok:
                peta[kunci] = cocok[0]
                dipakai.add(cocok[0])
                break
    return peta


def seragamkan(v, pilihan):
    t = teks(v).lower()
    for hasil, kata in pilihan:
        if t in kata:
            return hasil
    return "tidak diketahui"


def susun_data(isi, peta):
    """Ubah tabel apa pun menjadi bentuk baku. Baris total/induk tidak dicentang."""
    baris = []
    for _, b in isi.iterrows():
        ambil = {k: (b[j] if j else "") for k, j in peta.items()}
        a, r = ke_angka(ambil["anggaran"]), ke_angka(ambil["realisasi"])
        if a is None and r is None:
            continue
        rusak = any(x is None and teks(ambil[k]) not in ("", "-")
                    for x, k in ((a, "anggaran"), (r, "realisasi")))
        uraian = teks(ambil["uraian"])
        kelompok = teks(ambil["kelompok"]).lower()
        kelompok = (KELOMPOK_30 if "siltap" in kelompok or "tunjangan" in kelompok
                    else KELOMPOK_70 if "kegiatan" in kelompok else "-")
        bukan_rincian = bool(re.match(r"(?i)\s*(jumlah|total|sub ?total|surplus|defisit|silpa|selisih|"
                                      r"pendapatan|penerimaan|pembiayaan|belanja\s*$)", uraian))
        baris.append({
            "pakai": not (bukan_rincian or rusak or ke_angka(uraian) is not None),
            "kode": teks(ambil["kode"]).rstrip("."), "uraian": uraian, "kelompok": kelompok,
            "anggaran": a or 0.0, "realisasi": r or 0.0,
            "metode_bayar": seragamkan(ambil["metode_bayar"], [
                ("tunai", {"tunai", "cash", "kas tunai"}),
                ("nontunai", {"nontunai", "non tunai", "non-tunai", "transfer", "bank"})]),
            "bukti": seragamkan(ambil["bukti"], [
                ("ada", {"ada", "ya", "lengkap", "v", "\u2713"}),
                ("tidak", {"tidak", "tidak ada", "belum ada", "tidak lengkap"})]),
        })
    df = pd.DataFrame(baris, columns=["pakai"] + KOLOM)
    kode = set(df["kode"]) - {""}
    induk = {k for k in kode if any(x.startswith(k + ".") for x in kode)}
    df.loc[df["kode"].isin(induk), "pakai"] = False
    return df


def ekstrak_pdf(data):
    """Minta AI menyalin tabel belanja dari PDF. Hasilnya wajib dicocokkan oleh pengguna."""
    perintah = ("Salin tabel realisasi BELANJA dari dokumen APB Desa ini. Satu baris untuk satu kegiatan "
                "(level paling rinci yang berkode kegiatan). Jangan sertakan baris jumlah, bidang, sub bidang, "
                "pendapatan, pembiayaan, atau rincian rekening di bawah kegiatan. Jangan mengarang. "
                "Keluarkan JSON: daftar objek dengan kunci kode, uraian, anggaran (angka), realisasi (angka).")
    client = genai.Client(api_key=api_key)
    respons = client.models.generate_content(
        model=model,
        contents=[types.Part.from_bytes(data=data, mime_type="application/pdf"), perintah],
        config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
    )
    hasil = pd.DataFrame(json.loads(respons.text))
    if hasil.empty or not {"kode", "uraian", "anggaran", "realisasi"} <= set(hasil.columns):
        raise ValueError("Tabel belanja tidak ditemukan di PDF.")
    return hasil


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
    for kode in df.loc[(df["kode"] != "") & df["kode"].duplicated(), "kode"].unique():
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
    st.write("Unggah data APB Desa apa saja: Excel, CSV, atau PDF.")
    data = st.file_uploader("File APB Desa", type=["csv", "xlsx", "xls", "pdf"])
    batas = st.slider("Batas serapan dianggap rendah (%)", 0, 100, 50,
                      help="Ambang pilihan auditor, bukan ketentuan peraturan.")
    if data:
        awal, kunci = None, f"{data.name}-{data.size if hasattr(data, 'size') else 0}"
        try:
            if data.name.lower().endswith(".pdf"):
                st.caption("PDF disalin oleh AI dan bisa salah. Cocokkan angkanya dengan dokumen asli.")
                if st.button("Baca PDF dengan AI", type="primary"):
                    if not api_key:
                        st.warning("Masukkan API key di sidebar terlebih dahulu.")
                    else:
                        with st.spinner("Membaca PDF..."):
                            st.session_state.pdf = (kunci, ekstrak_pdf(data.getvalue()))
                if st.session_state.get("pdf", ("", None))[0] == kunci:
                    tabel = st.session_state.pdf[1]
                    awal = susun_data(tabel, tebak_kolom(list(tabel.columns)))
            else:
                semua = baca_tabel(data.name, data.getvalue())
                sheet = st.selectbox("Pilih sheet", list(semua)) if len(semua) > 1 else next(iter(semua))
                mentah = semua[sheet]
                otomatis = cari_baris_judul(mentah)
                with st.expander("Atur kolom (buka jika hasil baca tidak sesuai)"):
                    nomor = st.number_input("Baris judul kolom", 1, len(mentah), otomatis + 1,
                                            key=f"judul-{kunci}-{sheet}")
                    isi = beri_judul(mentah, int(nomor) - 1)
                    tebakan, peta = tebak_kolom(list(isi.columns)), {}
                    pilihan = ["(tidak ada)"] + list(isi.columns)
                    for k in SINONIM:
                        p = st.selectbox(f"Kolom {k}", pilihan,
                                         pilihan.index(tebakan[k]) if tebakan[k] else 0,
                                         key=f"{k}-{kunci}-{sheet}-{nomor}")
                        peta[k] = None if p == "(tidak ada)" else p
                if not peta["anggaran"] or not peta["realisasi"]:
                    st.info("Kolom anggaran atau realisasi belum dikenali. Pilih di bagian Atur kolom.")
                else:
                    awal = susun_data(isi, peta)
                    kunci += f"-{sheet}-{nomor}-{list(peta.values())}"
        except Exception as e:
            st.error(f"File tidak bisa dibaca. {e}")

        if awal is not None and awal.empty:
            st.info("Tidak ada baris berisi angka. Periksa pilihan sheet dan kolom.")
        elif awal is not None:
            st.caption("Centang 'pakai' hanya pada baris rincian (bukan total). Isi tabel bisa diperbaiki langsung.")
            edit = st.data_editor(awal, hide_index=True, width="stretch", key=f"edit-{kunci}")
            df = edit[edit["pakai"].fillna(False)].drop(columns="pakai").reset_index(drop=True)
            df[["anggaran", "realisasi"]] = df[["anggaran", "realisasi"]].fillna(0)
            for k in ["kode", "uraian", "kelompok", "metode_bayar", "bukti"]:
                df[k] = df[k].fillna("").astype(str).str.strip()
            total_a, total_r = df["anggaran"].sum(), df["realisasi"].sum()
            k1, k2, k3 = st.columns(3)
            k1.metric("Total anggaran", f"Rp{total_a:,.0f}")
            k2.metric("Total realisasi", f"Rp{total_r:,.0f}")
            k3.metric("Serapan", f"{total_r / total_a:.1%}" if total_a else "-")
            st.caption("Cocokkan kedua total ini dengan dokumen asli sebelum memakai temuan.")

            diperiksa, tidak = ["kelebihan anggaran", "serapan", "kode ganda"], []
            (diperiksa if df["metode_bayar"].isin(["tunai", "nontunai"]).any() else tidak).append("cara bayar")
            (diperiksa if df["bukti"].isin(["ada", "tidak"]).any() else tidak).append("bukti")
            lengkap = not df.empty and df["kelompok"].isin([KELOMPOK_30, KELOMPOK_70]).all()
            porsi = komposisi_belanja(df) if lengkap else None
            (diperiksa if porsi is not None else tidak).append("komposisi 70/30")
            belum = int(((df["realisasi"] > 0) & (~df["metode_bayar"].isin(["tunai", "nontunai"])
                                                 | ~df["bukti"].isin(["ada", "tidak"]))).sum())
            st.caption(f"Diperiksa: {', '.join(diperiksa)}."
                       + (f" Tidak diperiksa (data tidak ada): {', '.join(tidak)}." if tidak else "")
                       + (f" {belum} baris belum lengkap cara bayar/buktinya." if belum else ""))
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

            sidik = f"{data.name}|{total_a}|{total_r}|{batas}|{temuan.to_csv(index=False)}"
            if st.button("Buat draf laporan temuan dengan AI", type="primary"):
                prompt = (
                    "Susun draf temuan audit dari data berikut dengan format kondisi, kriteria, "
                    "penyebab (tulis sebagai kemungkinan yang harus dikonfirmasi), akibat, rekomendasi, "
                    "dan bukti yang perlu diminta. Jangan menambah angka atau temuan baru.\n\n"
                    f"Total anggaran: {total_a}\nTotal realisasi: {total_r}\n"
                    f"Porsi belanja kegiatan: {porsi}\n"
                    f"Tidak diperiksa: {tidak}\n"
                    f"Jumlah baris tanpa data cara bayar/bukti lengkap: {belum}\n\nTEMUAN:\n{temuan.to_csv(index=False)}")
                with st.spinner("Menyusun laporan..."):
                    laporan = tanya_ai(prompt)
                if laporan:
                    st.session_state.laporan = (sidik, laporan)
            if st.session_state.get("laporan", ("", ""))[0] == sidik:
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
