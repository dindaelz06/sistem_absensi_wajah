
import cv2
import numpy as np
import pandas as pd
import os
import csv
import json

from datetime import datetime


# ==========================================
# 1. PERSIAPAN SISTEM
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "model")

FILE_MODEL = os.path.join(MODEL_DIR, "model_wajah.yml")
FILE_LABEL = os.path.join(MODEL_DIR, "label_map.json")
FILE_ABSENSI = os.path.join(BASE_DIR, "absensi.csv")

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

print("Sistem Absensi Wajah Siap!")


# ==========================================
# 2. PENGAMBILAN DATASET WAJAH
# ==========================================

def ambil_dataset(nama, jumlah_foto=30):

    folder = os.path.join(DATASET_DIR, nama)
    os.makedirs(folder, exist_ok=True)

    kamera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not kamera.isOpened():
        kamera = cv2.VideoCapture(0)

    if not kamera.isOpened():
        print("Kamera tidak dapat dibuka!")
        return

    jumlah = 0

    print("\nPengambilan Dataset:", nama)
    print("Tekan SPASI untuk mengambil foto")
    print("Tekan Q untuk selesai")

    while jumlah < jumlah_foto:

        ret, frame = kamera.read()

        if not ret:
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(40, 40)
        )

        for (x, y, w, h) in faces:

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

        cv2.putText(
            frame,
            f"Foto: {jumlah}/{jumlah_foto}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Pengambilan Dataset", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 32 and len(faces) > 0:

            x, y, w, h = max(
                faces,
                key=lambda f: f[2] * f[3]
            )

            wajah = gray[y:y+h, x:x+w]
            wajah = cv2.resize(wajah, (200, 200))

            jumlah += 1

            path = os.path.join(
                folder,
                f"{jumlah}.jpg"
            )

            cv2.imwrite(path, wajah)

            print(f"Foto {jumlah} berhasil disimpan")

        elif key == ord("q"):
            break

    kamera.release()
    cv2.destroyAllWindows()

    print(f"Dataset {nama}: {jumlah} foto")


# ==========================================
# 3. TRAINING MODEL WAJAH
# ==========================================

def training_model():

    wajah_data = []
    label_data = []
    label_map = {}

    nama_mahasiswa = sorted(
        nama for nama in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, nama))
    )

    for label, nama in enumerate(nama_mahasiswa):

        folder = os.path.join(DATASET_DIR, nama)

        jumlah = 0

        for file in os.listdir(folder):

            if file.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):

                path = os.path.join(folder, file)

                gambar = cv2.imread(
                    path,
                    cv2.IMREAD_GRAYSCALE
                )

                if gambar is not None:

                    gambar = cv2.resize(
                        gambar,
                        (200, 200)
                    )

                    wajah_data.append(gambar)
                    label_data.append(label)

                    jumlah += 1

        if jumlah > 0:
            label_map[label] = nama

    if len(wajah_data) == 0:
        print("Dataset masih kosong!")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    recognizer.train(
        wajah_data,
        np.array(label_data)
    )

    recognizer.save(FILE_MODEL)

    with open(FILE_LABEL, "w") as file:
        json.dump(label_map, file)

    print("\nTraining Berhasil!")
    print("Jumlah foto:", len(wajah_data))
    print("Jumlah mahasiswa:", len(label_map))
    print("Identitas:", label_map)


# ==========================================
# 4. SISTEM ABSENSI REAL-TIME
# ==========================================

def mulai_absensi():

    if not os.path.exists(FILE_MODEL):
        print("Model belum tersedia! Lakukan training dahulu.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(FILE_MODEL)

    with open(FILE_LABEL, "r") as file:
        label_map = {
            int(k): v for k, v in json.load(file).items()
        }

    # Membuat file absensi jika belum ada
    if not os.path.exists(FILE_ABSENSI):

        with open(FILE_ABSENSI, "w", newline="") as file:
            writer = csv.writer(file)

            writer.writerow([
                "Nama",
                "Tanggal",
                "Waktu",
                "Status"
            ])

    tanggal_hari_ini = datetime.now().strftime("%Y-%m-%d")

    # Membaca data mahasiswa yang sudah absen
    sudah_absen = set()

    with open(FILE_ABSENSI, "r", newline="") as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row["Tanggal"] == tanggal_hari_ini:
                sudah_absen.add(row["Nama"])

    hitungan_wajah = {}

    kamera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not kamera.isOpened():
        kamera = cv2.VideoCapture(0)

    if not kamera.isOpened():
        print("Kamera tidak dapat dibuka!")
        return

    # Mengatur ukuran kamera
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\nSISTEM ABSENSI REAL-TIME AKTIF")
    print("Tekan Q pada jendela kamera untuk keluar")

    while True:

        ret, frame = kamera.read()

        if not ret:
            print("Gagal membaca kamera!")
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(40, 40)
        )

        for (x, y, w, h) in faces:

            wajah = gray[y:y+h, x:x+w]
            wajah = cv2.resize(wajah, (200, 200))

            label, confidence = recognizer.predict(wajah)

            if confidence < 70 and label in label_map:

                nama = label_map[label]

                hitungan_wajah[label] = (
                    hitungan_wajah.get(label, 0) + 1
                )

                if hitungan_wajah[label] >= 5:

                    if nama not in sudah_absen:

                        sekarang = datetime.now()

                        with open(
                            FILE_ABSENSI,
                            "a",
                            newline=""
                        ) as file:

                            writer = csv.writer(file)

                            writer.writerow([
                                nama,
                                sekarang.strftime("%Y-%m-%d"),
                                sekarang.strftime("%H:%M:%S"),
                                "Hadir"
                            ])

                        sudah_absen.add(nama)

                        print(nama, "berhasil melakukan absensi!")

                    status = "HADIR"

                else:
                    status = "Mengenali..."

                warna = (0, 255, 0)

            else:

                nama = "Tidak Dikenal"
                status = "Tidak Terdaftar"
                warna = (0, 0, 255)

            # Kotak wajah
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                warna,
                2
            )

            # Nama mahasiswa
            cv2.putText(
                frame,
                nama,
                (x, y-30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                warna,
                2
            )

            # Status kehadiran
            cv2.putText(
                frame,
                status,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                warna,
                2
            )

        # Judul pada kamera
        cv2.putText(
            frame,
            "SISTEM ABSENSI WAJAH",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.imshow("Absensi Wajah Real-Time", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    kamera.release()
    cv2.destroyAllWindows()

    print("Sistem absensi dihentikan!")


# ==========================================
# 5. MENAMPILKAN DATA ABSENSI
# ==========================================

def tampilkan_absensi():

    if not os.path.exists(FILE_ABSENSI):
        print("Belum ada data absensi!")
        return

    data = pd.read_csv(FILE_ABSENSI)

    if data.empty:
        print("Data absensi masih kosong!")
    else:
        print("\nDATA ABSENSI MAHASISWA")
        print(data.to_string(index=False))


# ==========================================
# 6. MENU UTAMA
# ==========================================

def menu_utama():

    while True:

        print("\n======================================")
        print("     SISTEM ABSENSI DETEKSI WAJAH")
        print("======================================")
        print("1. Ambil Dataset Wajah")
        print("2. Training Model")
        print("3. Mulai Absensi Real-Time")
        print("4. Lihat Data Absensi")
        print("5. Keluar")
        print("======================================")

        pilihan = input("Pilih menu (1-5): ")

        if pilihan == "1":

            nama = input("Nama mahasiswa: ").strip()

            if not nama:
                print("Nama tidak boleh kosong!")
                continue

            try:
                jumlah = int(input("Jumlah foto (misalnya 30): "))

                if jumlah <= 0:
                    print("Jumlah foto harus lebih dari 0!")
                    continue

                ambil_dataset(nama, jumlah)

            except ValueError:
                print("Masukkan jumlah berupa angka!")

        elif pilihan == "2":

            training_model()

        elif pilihan == "3":

            mulai_absensi()

        elif pilihan == "4":

            tampilkan_absensi()

        elif pilihan == "5":

            print("Program selesai!")
            break

        else:

            print("Pilihan tidak valid!")


# ==========================================
# 7. MENJALANKAN PROGRAM
# ==========================================

if __name__ == "__main__":
    menu_utama()