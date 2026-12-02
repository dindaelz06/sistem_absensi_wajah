import tkinter as tk
from tkinter import ttk, messagebox
import os
import csv
import json
import cv2
import pandas as pd

from datetime import datetime
from PIL import Image, ImageTk


# ==========================================
# KONFIGURASI APLIKASI
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FILE_MAHASISWA = os.path.join(BASE_DIR, "mahasiswa.csv")
FILE_ABSENSI = os.path.join(BASE_DIR, "absensi.csv")
FOLDER_DATASET = os.path.join(BASE_DIR, "dataset")
FOLDER_MODEL = os.path.join(BASE_DIR, "model")
FILE_MODEL = os.path.join(FOLDER_MODEL, "model_wajah.yml")
FILE_LABEL = os.path.join(FOLDER_MODEL, "label_map.json")

WARNA_BG = "#F4F6FA"
WARNA_SIDEBAR = "#172554"
WARNA_AKTIF = "#2563EB"
WARNA_KARTU = "#FFFFFF"
WARNA_TEKS = "#1E293B"
WARNA_ABU = "#64748B"


# ==========================================
# PERSIAPAN FILE CSV
# ==========================================

def siapkan_file():

    os.makedirs(FOLDER_DATASET, exist_ok=True)
    os.makedirs(FOLDER_MODEL, exist_ok=True)

    if not os.path.exists(FILE_MAHASISWA):

        with open(FILE_MAHASISWA, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow(["NIM", "Nama", "Kelas", "Prodi"])

    # Migrasi otomatis: tambahkan kolom Prodi pada CSV versi lama.
    try:
        with open(FILE_MAHASISWA, "r", newline="", encoding="utf-8-sig") as file:
            rows = list(csv.reader(file))
        if rows:
            header = rows[0]
            if "Prodi" not in header:
                if "Kelas" in header:
                    posisi = header.index("Kelas") + 1
                else:
                    posisi = len(header)
                header.insert(posisi, "Prodi")
                for row in rows[1:]:
                    while len(row) < len(header) - 1:
                        row.append("")
                    row.insert(posisi, "")
                with open(FILE_MAHASISWA, "w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerows(rows)
    except (OSError, csv.Error):
        pass

    if not os.path.exists(FILE_ABSENSI):

        with open(FILE_ABSENSI, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "Nama",
                "Tanggal",
                "Waktu",
                "Status"
            ])


# ==========================================
# APLIKASI DASHBOARD
# ==========================================

class DashboardAbsensi:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Sistem Absensi Wajah | Dashboard"
        )

        self.root.geometry("1200x720")
        self.root.minsize(1000, 600)

        self.root.configure(
            bg=WARNA_BG
        )

        siapkan_file()

        # Variabel kamera dan pengenalan wajah
        self.kamera = None
        self.camera_active = False
        self.camera_label = None
        self.camera_image = None
        self.recognizer = None
        self.label_map = {}
        self.data_mahasiswa = {}
        self.hitungan_wajah = {}
        self.sudah_absen = set()
        self.registrasi_nim = None
        self.jumlah_foto = 0
        self.target_foto = 30
        self.waktu_foto_terakhir = 0

        self.buat_sidebar()
        self.buat_konten()

        self.tampilkan_dashboard()


    # ======================================
    # SIDEBAR
    # ======================================

    def buat_sidebar(self):

        self.sidebar = tk.Frame(
            self.root,
            bg=WARNA_SIDEBAR,
            width=230
        )

        self.sidebar.pack(
            side="left",
            fill="y"
        )

        self.sidebar.pack_propagate(False)

        tk.Label(
            self.sidebar,
            text="FACE ATTENDANCE",
            font=("Segoe UI", 16, "bold"),
            bg=WARNA_SIDEBAR,
            fg="white"
        ).pack(
            pady=(30, 5)
        )

        tk.Label(
            self.sidebar,
            text="Sistem Absensi Mahasiswa",
            font=("Segoe UI", 9),
            bg=WARNA_SIDEBAR,
            fg="#93C5FD"
        ).pack(
            pady=(0, 30)
        )

        menu = [
            ("Dashboard", self.tampilkan_dashboard),
            ("Data Mahasiswa", self.tampilkan_mahasiswa),
            ("Registrasi Wajah", self.tampilkan_registrasi_wajah),
            ("Training Model", self.training_model),
            ("Absensi Real-Time", self.tampilkan_absensi_realtime),
            ("Riwayat Absensi", self.tampilkan_riwayat),
            ("Laporan", self.tampilkan_laporan),
        ]

        for nama, fungsi in menu:

            tombol = tk.Button(
                self.sidebar,
                text="   " + nama,
                font=("Segoe UI", 11),
                bg=WARNA_SIDEBAR,
                fg="white",
                activebackground=WARNA_AKTIF,
                activeforeground="white",
                relief="flat",
                anchor="w",
                padx=15,
                pady=12,
                cursor="hand2",
                command=fungsi
            )

            tombol.pack(
                fill="x",
                padx=10,
                pady=3
            )

        tk.Button(
            self.sidebar,
            text="   Keluar",
            font=("Segoe UI", 11),
            bg="#991B1B",
            fg="white",
            activebackground="#B91C1C",
            relief="flat",
            anchor="w",
            padx=15,
            pady=12,
            cursor="hand2",
            command=self.keluar
        ).pack(
            side="bottom",
            fill="x",
            padx=10,
            pady=15
        )


    # ======================================
    # AREA KONTEN
    # ======================================

    def buat_konten(self):

        self.konten = tk.Frame(
            self.root,
            bg=WARNA_BG
        )

        self.konten.pack(
            side="right",
            fill="both",
            expand=True
        )


    # ======================================
    # MEMBERSIHKAN KONTEN
    # ======================================

    def bersihkan_konten(self):

        # Hentikan kamera sebelum halaman diganti
        self.hentikan_kamera()

        for widget in self.konten.winfo_children():
            widget.destroy()

        self.camera_label = None


    # ======================================
    # MEMBUAT HEADER
    # ======================================

    def buat_header(self, judul, deskripsi):

        header = tk.Frame(
            self.konten,
            bg=WARNA_BG
        )

        header.pack(
            fill="x",
            padx=30,
            pady=(25, 20)
        )

        tk.Label(
            header,
            text=judul,
            font=("Segoe UI", 22, "bold"),
            bg=WARNA_BG,
            fg=WARNA_TEKS
        ).pack(
            anchor="w"
        )

        tk.Label(
            header,
            text=deskripsi,
            font=("Segoe UI", 10),
            bg=WARNA_BG,
            fg=WARNA_ABU
        ).pack(
            anchor="w",
            pady=(5, 0)
        )


    # ======================================
    # MEMBACA DATA CSV
    # ======================================

    def baca_mahasiswa(self):

        try:

            return pd.read_csv(
                FILE_MAHASISWA
            )

        except Exception:

            return pd.DataFrame(
                columns=["NIM", "Nama", "Kelas", "Prodi"]
            )


    def baca_absensi(self):

        try:

            return pd.read_csv(
                FILE_ABSENSI
            )

        except Exception:

            return pd.DataFrame(
                columns=[
                    "Nama",
                    "Tanggal",
                    "Waktu",
                    "Status"
                ]
            )


    # ======================================
    # DASHBOARD UTAMA
    # ======================================

    def tampilkan_dashboard(self):

        self.bersihkan_konten()
        self.buat_header(
            "Dashboard",
            "Ringkasan dan rekap kehadiran mahasiswa hari ini"
        )

        data_mahasiswa = self.baca_mahasiswa()
        data_absensi = self.baca_absensi()
        tanggal = datetime.now().strftime("%Y-%m-%d")

        # Ambil daftar nama yang sudah tercatat hadir pada hari ini.
        nama_hadir = set()
        waktu_hadir = {}
        if not data_absensi.empty and {"Nama", "Tanggal"}.issubset(data_absensi.columns):
            absensi_hari_ini = data_absensi[
                data_absensi["Tanggal"].astype(str) == tanggal
            ]
            for _, baris in absensi_hari_ini.iterrows():
                kunci = str(baris.get("Nama", "")).strip().casefold()
                if kunci:
                    nama_hadir.add(kunci)
                    waktu_hadir[kunci] = str(baris.get("Waktu", "-"))

        total_mahasiswa = len(data_mahasiswa)
        total_hadir = sum(
            1 for _, row in data_mahasiswa.iterrows()
            if str(row.get("Nama", "")).strip().casefold() in nama_hadir
        )
        belum_hadir = max(total_mahasiswa - total_hadir, 0)

        # Kartu statistik.
        kartu = tk.Frame(self.konten, bg=WARNA_BG)
        kartu.pack(fill="x", padx=30, pady=(0, 12))

        statistik = [
            ("Total Mahasiswa", total_mahasiswa, "#2563EB"),
            ("Hadir Hari Ini", total_hadir, "#16A34A"),
            ("Belum Hadir", belum_hadir, "#DC2626"),
        ]

        for judul, nilai, warna in statistik:
            frame = tk.Frame(
                kartu, bg=WARNA_KARTU,
                highlightbackground="#E2E8F0", highlightthickness=1
            )
            frame.pack(side="left", fill="both", expand=True, padx=(0, 12), ipady=8)
            tk.Label(
                frame, text=judul, font=("Segoe UI", 10),
                bg=WARNA_KARTU, fg=WARNA_ABU
            ).pack(anchor="w", padx=16, pady=(12, 2))
            tk.Label(
                frame, text=str(nilai), font=("Segoe UI", 23, "bold"),
                bg=WARNA_KARTU, fg=warna
            ).pack(anchor="w", padx=16, pady=(0, 10))

        baris_aksi = tk.Frame(self.konten, bg=WARNA_BG)
        baris_aksi.pack(fill="x", padx=30, pady=(2, 8))

        tk.Label(
            baris_aksi, text=f"Rekap Kehadiran — {tanggal}",
            font=("Segoe UI", 12, "bold"), bg=WARNA_BG, fg=WARNA_TEKS
        ).pack(side="left")

        tk.Button(
            baris_aksi, text="Perbarui Data", bg=WARNA_AKTIF, fg="white",
            relief="flat", padx=12, pady=7, cursor="hand2",
            command=self.tampilkan_dashboard
        ).pack(side="right")

        tk.Button(
            baris_aksi, text="Mulai Absensi Real-Time",
            bg="#16A34A", fg="white", relief="flat",
            padx=12, pady=7, cursor="hand2",
            command=self.tampilkan_absensi_realtime
        ).pack(side="right", padx=8)

        # Daftar semua mahasiswa: yang belum datang tetap ditampilkan.
        kolom = ("NIM", "Nama", "Kelas", "Prodi", "Status", "Waktu")
        tabel = ttk.Treeview(self.konten, columns=kolom, show="headings", height=13)
        lebar = {
            "NIM": 150, "Nama": 190, "Kelas": 85,
            "Prodi": 190, "Status": 120, "Waktu": 100
        }
        for nama_kolom in kolom:
            tabel.heading(nama_kolom, text=nama_kolom)
            tabel.column(nama_kolom, width=lebar[nama_kolom], anchor="w")

        tabel.tag_configure("hadir", foreground="#15803D")
        tabel.tag_configure("belum", foreground="#DC2626")
        tabel.pack(fill="both", expand=True, padx=30, pady=(0, 20))

        for _, row in data_mahasiswa.iterrows():
            nama = str(row.get("Nama", "")).strip()
            kunci = nama.casefold()
            sudah_hadir = kunci in nama_hadir
            status = "HADIR" if sudah_hadir else "BELUM HADIR"
            waktu = waktu_hadir.get(kunci, "-")
            tabel.insert(
                "", "end",
                values=(
                    row.get("NIM", ""), nama, row.get("Kelas", ""),
                    row.get("Prodi", ""), status, waktu
                ),
                tags=("hadir" if sudah_hadir else "belum",)
            )

        if data_mahasiswa.empty:
            tk.Label(
                self.konten,
                text="Belum ada data mahasiswa. Tambahkan melalui menu Data Mahasiswa.",
                font=("Segoe UI", 10), bg=WARNA_BG, fg=WARNA_ABU
            ).pack(padx=30, pady=10, anchor="w")

    # ======================================
    # HALAMAN DATA MAHASISWA
    # ======================================

    def tampilkan_mahasiswa(self):

        self.bersihkan_konten()
        self.buat_header("Data Mahasiswa", "Informasi mahasiswa yang terdaftar")

        # Baris tombol ditempatkan SEBELUM tabel agar selalu terlihat.
        bar_tombol = tk.Frame(self.konten, bg=WARNA_BG)
        bar_tombol.pack(fill="x", padx=30, pady=(0, 10))

        tk.Button(
            bar_tombol, text="+ Tambah Mahasiswa", bg=WARNA_AKTIF,
            fg="white", activebackground="#1D4ED8", relief="flat",
            padx=18, pady=10, cursor="hand2",
            command=self.tambah_mahasiswa
        ).pack(side="left")

        tk.Button(
            bar_tombol, text="Hapus Data Terpilih", bg="#DC2626",
            fg="white", relief="flat", padx=18, pady=10,
            cursor="hand2", command=lambda: self.hapus_mahasiswa(tabel)
        ).pack(side="left", padx=10)

        kolom = ("NIM", "Nama", "Kelas", "Prodi")
        tabel = ttk.Treeview(self.konten, columns=kolom, show="headings", height=18)
        for nama_kolom, lebar in [("NIM", 190), ("Nama", 260), ("Kelas", 120), ("Prodi", 250)]:
            tabel.heading(nama_kolom, text="Nama Mahasiswa" if nama_kolom == "Nama" else nama_kolom)
            tabel.column(nama_kolom, width=lebar, anchor="w")

        tabel.pack(fill="both", expand=True, padx=30, pady=(0, 20))

        data = self.baca_mahasiswa()
        for _, row in data.iterrows():
            tabel.insert("", "end", values=(
                row.get("NIM", ""), row.get("Nama", ""),
                row.get("Kelas", ""), row.get("Prodi", "")
            ))

    def tambah_mahasiswa(self):

        form = tk.Toplevel(self.root)
        form.title("Tambah Mahasiswa")
        form.geometry("460x510")
        form.resizable(False, False)
        form.configure(bg="white")
        form.transient(self.root)
        form.grab_set()

        tk.Label(form, text="Tambah Data Mahasiswa", font=("Segoe UI", 17, "bold"),
                 bg="white", fg=WARNA_TEKS).pack(pady=(22, 18))

        entries = {}
        for nama in ["Nama", "NIM", "Kelas", "Prodi"]:
            tk.Label(form, text=nama, bg="white", fg=WARNA_TEKS,
                     font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=35)
            entry = tk.Entry(form, font=("Segoe UI", 11), relief="solid", bd=1)
            entry.pack(fill="x", padx=35, ipady=7, pady=(5, 13))
            entries[nama] = entry

        def simpan():
            nama = entries["Nama"].get().strip()
            nim = entries["NIM"].get().strip()
            kelas = entries["Kelas"].get().strip()
            prodi = entries["Prodi"].get().strip()

            if not all([nama, nim, kelas, prodi]):
                messagebox.showwarning("Data Belum Lengkap", "Nama, NIM, kelas, dan prodi wajib diisi.", parent=form)
                return

            data = self.baca_mahasiswa()
            if not data.empty and nim in data["NIM"].astype(str).str.strip().values:
                messagebox.showwarning("NIM Terdaftar", "NIM tersebut sudah terdaftar.", parent=form)
                return

            with open(FILE_MAHASISWA, "a", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow([nim, nama, kelas, prodi])

            messagebox.showinfo("Berhasil", "Data mahasiswa berhasil disimpan.", parent=form)
            form.destroy()
            self.tampilkan_mahasiswa()

        tk.Button(form, text="Simpan Data", bg=WARNA_AKTIF, fg="white",
                  activebackground="#1D4ED8", relief="flat", padx=25,
                  pady=10, cursor="hand2", command=simpan).pack(pady=15)

    def hapus_mahasiswa(self, tabel):
        pilihan = tabel.selection()
        if not pilihan:
            messagebox.showwarning("Pilih Data", "Pilih mahasiswa yang ingin dihapus.")
            return
        nilai = tabel.item(pilihan[0], "values")
        nim = str(nilai[0])
        if not messagebox.askyesno("Konfirmasi", f"Hapus data mahasiswa dengan NIM {nim}?"):
            return
        data = self.baca_mahasiswa()
        data = data[data["NIM"].astype(str).str.strip() != nim]
        data.to_csv(FILE_MAHASISWA, index=False, encoding="utf-8-sig")
        messagebox.showinfo("Berhasil", "Data mahasiswa berhasil dihapus.")
        self.tampilkan_mahasiswa()


    # ======================================
    # REGISTRASI WAJAH DARI DASHBOARD
    # ======================================

    def tampilkan_registrasi_wajah(self):
        self.bersihkan_konten()
        self.buat_header(
            "Registrasi Wajah",
            "Daftarkan wajah mahasiswa langsung melalui dashboard"
        )

        data = self.baca_mahasiswa()
        if data.empty:
            tk.Label(
                self.konten,
                text="Belum ada mahasiswa. Tambahkan data melalui menu Data Mahasiswa terlebih dahulu.",
                font=("Segoe UI", 11), bg=WARNA_BG, fg=WARNA_ABU
            ).pack(anchor="w", padx=30, pady=25)
            return

        area = tk.Frame(self.konten, bg=WARNA_BG)
        area.pack(fill="both", expand=True, padx=30, pady=10)

        panel_kiri = tk.Frame(area, bg="white", width=280)
        panel_kiri.pack(side="left", fill="y", padx=(0, 15))
        panel_kiri.pack_propagate(False)

        tk.Label(panel_kiri, text="PILIH MAHASISWA", font=("Segoe UI", 12, "bold"),
                 bg="white", fg=WARNA_TEKS).pack(anchor="w", padx=18, pady=(20, 10))

        pilihan = [f"{str(row['NIM']).strip()} - {str(row['Nama']).strip()}" for _, row in data.iterrows()]
        self.registrasi_pilihan = ttk.Combobox(panel_kiri, values=pilihan, state="readonly", font=("Segoe UI", 10))
        self.registrasi_pilihan.pack(fill="x", padx=18, pady=5)
        self.registrasi_pilihan.set(pilihan[0])

        tk.Label(panel_kiri, text="Jumlah foto wajah", bg="white", fg=WARNA_TEKS,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=18, pady=(20, 5))
        self.entry_jumlah_foto = tk.Entry(panel_kiri, font=("Segoe UI", 11))
        self.entry_jumlah_foto.insert(0, "30")
        self.entry_jumlah_foto.pack(fill="x", padx=18, ipady=6)

        self.label_progress = tk.Label(panel_kiri, text="Foto tersimpan: 0/30", bg="white",
                                       fg=WARNA_AKTIF, font=("Segoe UI", 11, "bold"))
        self.label_progress.pack(anchor="w", padx=18, pady=(20, 8))

        tk.Label(panel_kiri,
                 text="Petunjuk:\n1. Pilih mahasiswa.\n2. Klik Mulai Pengambilan.\n3. Hadapkan wajah ke kamera.\n4. Gerakkan kepala perlahan ke kiri/kanan.\n5. Tunggu sampai foto terkumpul.",
                 justify="left", bg="white", fg=WARNA_ABU, font=("Segoe UI", 9),
                 wraplength=240).pack(anchor="w", padx=18, pady=10)

        self.tombol_mulai_reg = tk.Button(panel_kiri, text="MULAI PENGAMBILAN FOTO",
            bg=WARNA_AKTIF, fg="white", relief="flat", padx=10, pady=11,
            command=self.mulai_registrasi_wajah, cursor="hand2")
        self.tombol_mulai_reg.pack(fill="x", padx=18, pady=(15, 8))
        tk.Button(panel_kiri, text="HENTIKAN KAMERA", bg="#DC2626", fg="white",
            relief="flat", padx=10, pady=10, command=self.hentikan_kamera).pack(fill="x", padx=18)

        panel_kanan = tk.Frame(area, bg="#0F172A")
        panel_kanan.pack(side="right", fill="both", expand=True)
        tk.Label(panel_kanan, text="KAMERA REGISTRASI WAJAH", bg="#0F172A", fg="white",
                 font=("Segoe UI", 13, "bold")).pack(pady=12)
        self.camera_label = tk.Label(panel_kanan, text="Kamera belum diaktifkan", bg="#1E293B",
                                     fg="white", font=("Segoe UI", 12))
        self.camera_label.pack(fill="both", expand=True, padx=12, pady=12)

    def mulai_registrasi_wajah(self):
        if self.camera_active:
            messagebox.showwarning("Kamera Aktif", "Matikan kamera yang sedang berjalan terlebih dahulu.")
            return
        try:
            jumlah = int(self.entry_jumlah_foto.get().strip())
            if jumlah < 10 or jumlah > 200:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Jumlah Foto", "Masukkan jumlah foto antara 10 sampai 200.")
            return

        pilihan = self.registrasi_pilihan.get().strip()
        if not pilihan or " - " not in pilihan:
            messagebox.showwarning("Mahasiswa", "Pilih mahasiswa terlebih dahulu.")
            return
        nim = pilihan.split(" - ", 1)[0].strip()
        mahasiswa = self.baca_mahasiswa()
        baris = mahasiswa[mahasiswa["NIM"].astype(str).str.strip() == nim]
        if baris.empty:
            messagebox.showerror("Data Tidak Ditemukan", "Data mahasiswa tidak ditemukan.")
            return

        self.registrasi_nim = nim
        self.target_foto = jumlah
        folder = os.path.join(FOLDER_DATASET, nim)
        os.makedirs(folder, exist_ok=True)
        foto_lama = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        self.jumlah_foto = len(foto_lama)
        if self.jumlah_foto >= self.target_foto:
            if not messagebox.askyesno("Dataset Sudah Ada", f"Sudah ada {self.jumlah_foto} foto. Tambahkan foto baru?"):
                return
            self.target_foto += self.jumlah_foto
        self.waktu_foto_terakhir = 0

        self.kamera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.kamera.isOpened():
            self.kamera.release()
            self.kamera = cv2.VideoCapture(0)
        if not self.kamera.isOpened():
            self.kamera = None
            messagebox.showerror("Kamera Error", "Kamera tidak dapat dibuka.")
            return
        self.kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.camera_active = True
        self.label_progress.config(text=f"Foto tersimpan: {self.jumlah_foto}/{self.target_foto}")
        self.update_registrasi_wajah()

    def update_registrasi_wajah(self):
        if not self.camera_active or self.kamera is None or self.registrasi_nim is None:
            return
        ret, frame = self.kamera.read()
        if not ret:
            self.hentikan_kamera()
            messagebox.showerror("Kamera Error", "Gagal membaca kamera.")
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, "Wajah terdeteksi", (x, max(y-10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            # Ambil satu foto setiap 0,35 detik agar dataset tidak berisi frame duplikat berlebihan.
            import time
            if time.time() - self.waktu_foto_terakhir >= 0.35 and self.jumlah_foto < self.target_foto:
                wajah = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
                self.jumlah_foto += 1
                nama_file = os.path.join(FOLDER_DATASET, self.registrasi_nim, f"{self.jumlah_foto:03d}.jpg")
                cv2.imwrite(nama_file, wajah)
                self.waktu_foto_terakhir = time.time()
                self.label_progress.config(text=f"Foto tersimpan: {self.jumlah_foto}/{self.target_foto}")
        else:
            cv2.putText(frame, "Posisikan wajah di depan kamera", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gambar = Image.fromarray(rgb)
        gambar.thumbnail((700, 480))
        self.camera_image = ImageTk.PhotoImage(gambar)
        if self.camera_label is not None and self.camera_label.winfo_exists():
            self.camera_label.configure(image=self.camera_image, text="")

        if self.jumlah_foto >= self.target_foto:
            nim = self.registrasi_nim
            self.hentikan_kamera()
            self.registrasi_nim = None
            messagebox.showinfo("Registrasi Selesai", f"Pengambilan dataset selesai.\nJumlah foto: {self.jumlah_foto}\nNIM: {nim}\n\nSelanjutnya buka menu Training Model.")
            return
        if self.camera_active:
            self.root.after(30, self.update_registrasi_wajah)

    # ======================================
    # TRAINING MODEL DARI DASHBOARD
    # ======================================

    def training_model(self):
        self.bersihkan_konten()
        self.buat_header("Training Model", "Latih model pengenalan wajah dari dataset mahasiswa")

        tk.Label(self.konten,
                 text="Training akan membaca seluruh folder dataset berdasarkan NIM mahasiswa.",
                 bg=WARNA_BG, fg=WARNA_ABU, font=("Segoe UI", 10)).pack(anchor="w", padx=30, pady=(5, 15))
        tk.Button(self.konten, text="MULAI TRAINING MODEL", bg=WARNA_AKTIF, fg="white",
                  font=("Segoe UI", 11, "bold"), relief="flat", padx=25, pady=14,
                  command=self.proses_training_model).pack(anchor="w", padx=30, pady=10)
        self.label_training = tk.Label(self.konten, text="Model belum dilatih atau belum diperbarui.",
                                       bg=WARNA_BG, fg=WARNA_ABU, font=("Segoe UI", 10))
        self.label_training.pack(anchor="w", padx=30, pady=10)
        if os.path.exists(FILE_MODEL) and os.path.exists(FILE_LABEL):
            self.label_training.config(text="Model tersedia. Jalankan training lagi jika ada wajah mahasiswa baru.", fg="#15803D")

    def proses_training_model(self):
        if not hasattr(cv2, "face"):
            messagebox.showerror("Modul Tidak Tersedia", "Modul cv2.face tidak ditemukan. Jalankan: py -m pip install opencv-contrib-python")
            return
        data_mahasiswa = self.baca_mahasiswa()
        if data_mahasiswa.empty:
            messagebox.showwarning("Data Kosong", "Tambahkan mahasiswa terlebih dahulu.")
            return

        wajah_data = []
        label_data = []
        label_map = {}
        jumlah_per_mahasiswa = {}
        for nomor_label, (_, row) in enumerate(data_mahasiswa.iterrows()):
            nim = str(row.get("NIM", "")).strip()
            folder = os.path.join(FOLDER_DATASET, nim)
            # Kompatibilitas dengan dataset lama yang sebelumnya disimpan memakai nama folder.
            if not os.path.isdir(folder):
                folder_lama = os.path.join(FOLDER_DATASET, str(row.get("Nama", "")).strip())
                if os.path.isdir(folder_lama):
                    folder = folder_lama
                else:
                    continue
            jumlah = 0
            for nama_file in os.listdir(folder):
                if nama_file.lower().endswith((".jpg", ".jpeg", ".png")):
                    gambar = cv2.imread(os.path.join(folder, nama_file), cv2.IMREAD_GRAYSCALE)
                    if gambar is not None:
                        wajah_data.append(cv2.resize(gambar, (200, 200)))
                        label_data.append(nomor_label)
                        jumlah += 1
            if jumlah:
                label_map[str(nomor_label)] = nim
                jumlah_per_mahasiswa[nim] = jumlah

        if not wajah_data:
            messagebox.showwarning("Dataset Kosong", "Belum ada dataset wajah. Buka menu Registrasi Wajah terlebih dahulu.")
            return
        if len(label_map) < 1:
            messagebox.showwarning("Dataset Tidak Cukup", "Tidak ada foto wajah yang dapat diproses.")
            return

        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.train(wajah_data, __import__("numpy").array(label_data))
        os.makedirs(FOLDER_MODEL, exist_ok=True)
        recognizer.save(FILE_MODEL)
        with open(FILE_LABEL, "w", encoding="utf-8") as file:
            json.dump(label_map, file, ensure_ascii=False, indent=4)

        ringkasan = "\n".join(f"{nim}: {jumlah} foto" for nim, jumlah in jumlah_per_mahasiswa.items())
        messagebox.showinfo("Training Berhasil", f"Model berhasil dilatih.\nTotal foto: {len(wajah_data)}\nMahasiswa dengan dataset: {len(label_map)}\n\n{ringkasan}")
        self.label_training.config(text=f"Training berhasil: {len(wajah_data)} foto dari {len(label_map)} mahasiswa.", fg="#15803D")

    # ======================================
    # HALAMAN ABSENSI REAL-TIME
    # ======================================

    def tampilkan_absensi_realtime(self):

        self.bersihkan_konten()

        self.buat_header(
            "Absensi Real-Time",
            "Pengenalan wajah mahasiswa menggunakan kamera"
        )

        area = tk.Frame(self.konten, bg=WARNA_BG)
        area.pack(fill="both", expand=True, padx=30, pady=10)

        # Panel kamera
        panel_kamera = tk.Frame(area, bg="#0F172A", width=650, height=450)
        panel_kamera.pack(side="left", fill="both", expand=True, padx=(0, 15))
        panel_kamera.pack_propagate(False)

        tk.Label(
            panel_kamera, text="KAMERA ABSENSI",
            font=("Segoe UI", 13, "bold"), bg="#0F172A", fg="white"
        ).pack(pady=12)

        self.camera_label = tk.Label(
            panel_kamera, bg="#1E293B", text="Kamera belum diaktifkan",
            fg="white", font=("Segoe UI", 12)
        )
        self.camera_label.pack(fill="both", expand=True, padx=10, pady=10)

        # Panel informasi mahasiswa
        panel_info = tk.Frame(area, bg="white", width=270)
        panel_info.pack(side="right", fill="y")
        panel_info.pack_propagate(False)

        tk.Label(
            panel_info, text="INFORMASI ABSENSI",
            font=("Segoe UI", 13, "bold"), bg="white", fg=WARNA_TEKS
        ).pack(anchor="w", padx=15, pady=(20, 15))

        self.info_nama = tk.Label(panel_info, text="Nama: -", font=("Segoe UI", 11), bg="white", fg=WARNA_TEKS)
        self.info_nama.pack(anchor="w", padx=15, pady=8)

        self.info_nim = tk.Label(panel_info, text="NIM: -", font=("Segoe UI", 11), bg="white", fg=WARNA_TEKS)
        self.info_nim.pack(anchor="w", padx=15, pady=8)

        self.info_kelas = tk.Label(panel_info, text="Kelas: -", font=("Segoe UI", 11), bg="white", fg=WARNA_TEKS)
        self.info_kelas.pack(anchor="w", padx=15, pady=8)

        self.info_prodi = tk.Label(panel_info, text="Prodi: -", font=("Segoe UI", 11), bg="white", fg=WARNA_TEKS)
        self.info_prodi.pack(anchor="w", padx=15, pady=8)

        self.info_status = tk.Label(panel_info, text="Status: Menunggu wajah", font=("Segoe UI", 11, "bold"), bg="white", fg=WARNA_ABU, wraplength=230, justify="left")
        self.info_status.pack(anchor="w", padx=15, pady=15)

        self.info_waktu = tk.Label(panel_info, text="Waktu: -", font=("Segoe UI", 10), bg="white", fg=WARNA_ABU)
        self.info_waktu.pack(anchor="w", padx=15, pady=5)

        tk.Button(
            panel_info, text="AKTIFKAN KAMERA", font=("Segoe UI", 10, "bold"),
            bg=WARNA_AKTIF, fg="white", relief="flat", cursor="hand2",
            command=self.mulai_kamera
        ).pack(fill="x", padx=15, pady=(25, 10))

        tk.Button(
            panel_info, text="MATIKAN KAMERA", font=("Segoe UI", 10, "bold"),
            bg="#DC2626", fg="white", relief="flat", cursor="hand2",
            command=self.hentikan_kamera
        ).pack(fill="x", padx=15, pady=5)

    # ======================================
    # MEMULAI KAMERA DAN MEMUAT MODEL
    # ======================================

    def mulai_kamera(self):

        if self.camera_active:
            return

        file_model = os.path.join(BASE_DIR, "model", "model_wajah.yml")
        file_label = os.path.join(BASE_DIR, "model", "label_map.json")

        if not os.path.exists(file_model) or not os.path.exists(file_label):
            messagebox.showerror(
                "Model Tidak Ditemukan",
                "File model/model_wajah.yml atau model/label_map.json tidak ditemukan. Lakukan training model terlebih dahulu."
            )
            return

        try:
            if not hasattr(cv2, "face"):
                raise RuntimeError("Modul cv2.face tidak tersedia. Install opencv-contrib-python, lalu pastikan opencv-python tidak bentrok.")

            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.read(file_model)

            with open(file_label, "r", encoding="utf-8") as file:
                self.label_map = {int(k): v for k, v in json.load(file).items()}

            mahasiswa = self.baca_mahasiswa()
            self.data_mahasiswa = {}
            for _, row in mahasiswa.iterrows():
                nim_kunci = str(row["NIM"]).strip()
                self.data_mahasiswa[nim_kunci] = {
                    "nim": nim_kunci,
                    "nama": str(row["Nama"]).strip(),
                    "kelas": str(row.get("Kelas", "")).strip(),
                    "prodi": str(row.get("Prodi", "")).strip()
                }

            if not self.data_mahasiswa:
                messagebox.showwarning("Data Mahasiswa Kosong", "Tambahkan data mahasiswa terlebih dahulu melalui menu Data Mahasiswa.")
                return

            # Baca siapa yang sudah absen hari ini
            self.sudah_absen = set()
            data_absensi = self.baca_absensi()
            tanggal = datetime.now().strftime("%Y-%m-%d")
            if not data_absensi.empty:
                hari_ini = data_absensi[data_absensi["Tanggal"].astype(str) == tanggal]
                self.sudah_absen = set(hari_ini["Nama"].astype(str).str.strip().str.casefold())

            self.hitungan_wajah = {}

            self.kamera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.kamera.isOpened():
                self.kamera.release()
                self.kamera = cv2.VideoCapture(0)

            if not self.kamera.isOpened():
                self.kamera.release()
                self.kamera = None
                messagebox.showerror("Kamera Error", "Kamera tidak dapat dibuka. Periksa kamera atau tutup aplikasi lain yang sedang menggunakannya.")
                return

            self.kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.camera_active = True
            self.info_status.config(text="Status: Kamera aktif", fg=WARNA_AKTIF)
            self.update_kamera()

        except Exception as error:
            self.hentikan_kamera()
            messagebox.showerror("Kesalahan", str(error))

    # ======================================
    # MEMPROSES FRAME KAMERA
    # ======================================

    def update_kamera(self):

        if not self.camera_active or self.kamera is None:
            return

        ret, frame = self.kamera.read()
        if not ret:
            self.hentikan_kamera()
            messagebox.showerror("Kamera Error", "Gagal membaca gambar dari kamera.")
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(cascade_path)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=3, minSize=(40, 40)
        )

        wajah_dikenali = False
        status_panel = "Menunggu wajah"
        label_terlihat = set()

        for (x, y, w, h) in faces:
            wajah = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
            label, confidence = self.recognizer.predict(wajah)

            if confidence < 70 and label in self.label_map:
                identitas = str(self.label_map[label]).strip()
                label_terlihat.add(label)

                if identitas not in self.data_mahasiswa:
                    nama = "Data Tidak Terdaftar"
                    status = "Data mahasiswa belum terdaftar"
                    warna = (0, 165, 255)
                else:
                    wajah_dikenali = True
                    info = self.data_mahasiswa[identitas]
                    nama = info["nama"]
                    nim = info["nim"]
                    kelas = info["kelas"]
                    prodi = info["prodi"]
                    self.hitungan_wajah[label] = self.hitungan_wajah.get(label, 0) + 1

                    kunci_absen = nama.casefold()
                    if self.hitungan_wajah[label] >= 5:
                        if kunci_absen not in self.sudah_absen:
                            sekarang = datetime.now()
                            with open(FILE_ABSENSI, "a", newline="", encoding="utf-8") as file:
                                writer = csv.writer(file)
                                writer.writerow([nama, sekarang.strftime("%Y-%m-%d"), sekarang.strftime("%H:%M:%S"), "Hadir"])
                            self.sudah_absen.add(kunci_absen)
                            status = "BERHASIL ABSEN"
                        else:
                            status = "SUDAH ABSEN"
                    else:
                        # Wajah sudah cocok dengan dataset, tetapi absensi
                        # belum ditulis sampai pengenalan stabil 5 frame.
                        status = "BELUM ABSEN"

                    self.info_nama.config(text=f"Nama: {nama}")
                    self.info_nim.config(text=f"NIM: {nim}")
                    self.info_kelas.config(text=f"Kelas: {kelas}")
                    self.info_prodi.config(text=f"Prodi: {prodi}")
                    warna_status = "#16A34A" if status in ("BERHASIL ABSEN", "SUDAH ABSEN") else "#D97706"
                    self.info_status.config(text=f"Status: {status}", fg=warna_status)
                    self.info_waktu.config(
                        text="Waktu: " + (
                            datetime.now().strftime("%H:%M:%S")
                            if nama.casefold() in self.sudah_absen else "-"
                        )
                    )
                    status_panel = status
                    warna = (0, 255, 0) if nama.casefold() in self.sudah_absen else (0, 165, 255)

            else:
                nama = "Tidak Dikenal"
                status = "Tidak Terdaftar"
                warna = (0, 0, 255)
                self.info_nama.config(text="Nama: -")
                self.info_nim.config(text="NIM: -")
                self.info_kelas.config(text="Kelas: -")
                self.info_prodi.config(text="Prodi: -")
                self.info_status.config(text="Status: Wajah tidak dikenal", fg="#DC2626")
                self.info_waktu.config(text="Waktu: -")

            cv2.rectangle(frame, (x, y), (x+w, y+h), warna, 2)
            cv2.putText(frame, nama, (x, max(y-25, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, warna, 2)
            cv2.putText(frame, status, (x, y+h+22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, warna, 2)

        # Hitungan pengenalan harus berurutan; reset jika wajah tidak muncul pada frame ini.
        for nomor_label in list(self.hitungan_wajah.keys()):
            if nomor_label not in label_terlihat:
                self.hitungan_wajah[nomor_label] = 0

        if len(faces) == 0:
            self.info_nama.config(text="Nama: -")
            self.info_nim.config(text="NIM: -")
            self.info_kelas.config(text="Kelas: -")
            self.info_prodi.config(text="Prodi: -")
            self.info_status.config(text="Status: Menunggu wajah", fg=WARNA_ABU)
            self.info_waktu.config(text="Waktu: -")
        elif not wajah_dikenali and status_panel == "Menunggu wajah":
            self.info_status.config(text="Status: Wajah tidak dikenal", fg="#DC2626")

        # Tampilkan frame kamera di area Tkinter
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gambar = Image.fromarray(frame_rgb)
        gambar.thumbnail((620, 390))
        self.camera_image = ImageTk.PhotoImage(gambar)
        if self.camera_label is not None and self.camera_label.winfo_exists():
            self.camera_label.configure(image=self.camera_image, text="")

        if self.camera_active:
            self.root.after(20, self.update_kamera)

    # ======================================
    # MENGHENTIKAN KAMERA
    # ======================================

    def hentikan_kamera(self):

        self.camera_active = False
        if self.kamera is not None:
            self.kamera.release()
            self.kamera = None

        self.camera_image = None
        if self.camera_label is not None:
            try:
                if self.camera_label.winfo_exists():
                    self.camera_label.configure(image="", text="Kamera dimatikan", fg="white")
            except tk.TclError:
                pass

        if hasattr(self, "info_status"):
            try:
                if self.info_status.winfo_exists():
                    self.info_status.configure(text="Status: Kamera tidak aktif", fg=WARNA_ABU)
            except tk.TclError:
                pass


    # ======================================
    # HALAMAN RIWAYAT ABSENSI
    # ======================================

    def tampilkan_riwayat(self):

        self.bersihkan_konten()

        self.buat_header(
            "Riwayat Absensi",
            "Daftar kehadiran mahasiswa"
        )

        data = self.baca_absensi()

        tabel = ttk.Treeview(
            self.konten,
            columns=(
                "Nama",
                "Tanggal",
                "Waktu",
                "Status"
            ),
            show="headings"
        )

        for kolom in [
            "Nama",
            "Tanggal",
            "Waktu",
            "Status"
        ]:

            tabel.heading(
                kolom,
                text=kolom
            )

            tabel.column(
                kolom,
                width=180
            )

        tabel.pack(
            fill="both",
            expand=True,
            padx=30,
            pady=20
        )

        for _, row in data.iterrows():

            tabel.insert(
                "",
                "end",
                values=(
                    row["Nama"],
                    row["Tanggal"],
                    row["Waktu"],
                    row["Status"]
                )
            )


    # ======================================
    # HALAMAN LAPORAN
    # ======================================

    def tampilkan_laporan(self):

        self.bersihkan_konten()

        self.buat_header(
            "Laporan Absensi",
            "Ekspor laporan kehadiran ke Excel"
        )

        tk.Button(
            self.konten,
            text="Export ke Excel",
            font=("Segoe UI", 12, "bold"),
            bg="#16A34A",
            fg="white",
            relief="flat",
            padx=25,
            pady=15,
            command=self.export_excel
        ).pack(
            anchor="w",
            padx=30,
            pady=20
        )


    # ======================================
    # EXPORT EXCEL
    # ======================================

    def export_excel(self):

        mahasiswa = self.baca_mahasiswa()
        absensi = self.baca_absensi()
        tanggal = datetime.now().strftime("%Y-%m-%d")

        hadir_hari_ini = {}
        if not absensi.empty and {"Nama", "Tanggal"}.issubset(absensi.columns):
            data_hari_ini = absensi[
                absensi["Tanggal"].astype(str) == tanggal
            ]
            for _, row in data_hari_ini.iterrows():
                kunci = str(row.get("Nama", "")).strip().casefold()
                hadir_hari_ini[kunci] = str(row.get("Waktu", "-"))

        if mahasiswa.empty:
            messagebox.showwarning(
                "Peringatan",
                "Belum ada data mahasiswa untuk dibuat laporan."
            )
            return

        daftar_rekap = []
        for _, row in mahasiswa.iterrows():
            nama = str(row.get("Nama", "")).strip()
            kunci = nama.casefold()
            waktu = hadir_hari_ini.get(kunci, "-")
            daftar_rekap.append({
                "Tanggal": tanggal,
                "NIM": row.get("NIM", ""),
                "Nama": nama,
                "Kelas": row.get("Kelas", ""),
                "Prodi": row.get("Prodi", ""),
                "Status": "Hadir" if waktu != "-" else "Belum Hadir",
                "Waktu": waktu
            })

        data_laporan = pd.DataFrame(daftar_rekap)
        nama_file = os.path.join(BASE_DIR, "laporan_absensi.xlsx")

        try:
            data_laporan.to_excel(nama_file, index=False)
            messagebox.showinfo(
                "Berhasil",
                "Rekap kehadiran hari ini berhasil diekspor ke Excel!\\n\\n"
                + nama_file
            )
        except Exception as error:
            messagebox.showerror("Error", str(error))


    # ======================================
    # KELUAR
    # ======================================

    def keluar(self):

        if messagebox.askyesno(
            "Konfirmasi",
            "Apakah kamu yakin ingin keluar?"
        ):

            self.hentikan_kamera()
            self.root.destroy()


# ==========================================
# MENJALANKAN APLIKASI
# ==========================================

if __name__ == "__main__":

    root = tk.Tk()

    app = DashboardAbsensi(root)

    root.mainloop()