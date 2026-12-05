<p align="center">
  <img src="logo/logo.png" alt="FruitSnap Logo" width="160" />
</p>

<h1 align="center">FruitSnap</h1>

<p align="center">
  Aplikasi Android pengenalan jenis buah berbasis <strong>TensorFlow Lite</strong> yang menampilkan informasi <strong>manfaat</strong> dan <strong>efek samping</strong> buah dalam Bahasa Indonesia.
</p>

---

## Fitur Utama

- **Klasifikasi Gambar Buah via Kamera**: Mengambil foto langsung dari kamera perangkat lalu melakukan inferensi *on-device* menggunakan model TensorFlow Lite (`app/src/main/ml/model.tflite`).
- **5 Kelas Buah yang Didukung**:
  - `APEL`
  - `NANAS`
  - `PEPAYA`
  - `JAMBU`
  - `JERUK`
- **Informasi Kesehatan Buah**: Menampilkan ringkasan **Manfaat** dan **Efek Samping** sesuai jenis buah yang terdeteksi.

## Spesifikasi Teknis

| Komponen | Keterangan |
| :--- | :--- |
| Bahasa | Java (Java 8 compatibility) |
| Android Gradle Plugin | `7.0.2` |
| Gradle Wrapper | `7.2` |
| SDK | `minSdk 23`, `compileSdk 30`, `targetSdk 30` |
| Machine Learning | TensorFlow Lite (`tensorflow-lite-support:0.1.0`, `tensorflow-lite-metadata:0.1.0`, `mlModelBinding`) |
| Input Model | Citra RGB `224 x 224` (`FLOAT32`, normalisasi `1 / 255`) |
| Izin Aplikasi | `android.permission.CAMERA` |

## Struktur Project

```text
fruit-recognition/
├── app/
│   ├── .gitignore
│   ├── build.gradle
│   ├── proguard-rules.pro
│   └── src/
│       ├── main/
│       │   ├── AndroidManifest.xml
│       │   ├── java/app/ij/mlwithtensorflowlite/
│       │   │   └── MainActivity.java
│       │   ├── ml/
│       │   │   └── model.tflite
│       │   └── res/
│       ├── test/
│       └── androidTest/
├── gradle/
│   └── wrapper/
├── logo/
│   └── logo.png
├── .gitignore
├── build.gradle
├── gradle.properties
├── gradlew
├── gradlew.bat
├── settings.gradle
├── LICENSE
└── README.md
```

## Cara Menjalankan

1. **Clone repository**
   ```bash
   git clone https://github.com/fathur8790-thur/fruit-recognition.git
   cd fruit-recognition
   ```
2. **Buka di Android Studio**
   - Pilih **Open** dan arahkan ke folder root repository (`fruit-recognition`).
   - Android Studio akan otomatis membuat file `local.properties` sesuai lokasi Android SDK di mesin Anda dan melakukan *Gradle Sync*.
3. **Atau build via terminal**
   Pastikan `JAVA_HOME` dan Android SDK (`ANDROID_HOME` atau `local.properties`) sudah dikonfigurasi, lalu jalankan:
   ```bash
   # Windows
   .\gradlew.bat assembleDebug

   # macOS / Linux
   ./gradlew assembleDebug
   ```
4. **Jalankan di perangkat / emulator** yang memiliki kamera aktif, lalu tekan tombol **Ambil Gambar Buah** dan berikan izin akses kamera.

## Lisensi & Atribusi

- Proyek ini menggunakan dasar kode dari template [Image Classification App with Teachable Machine](https://youtu.be/jhGm4KDafKU) oleh **IJ Apps** di bawah lisensi [MIT](LICENSE).
