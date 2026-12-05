<p align="center">
  <img src="logo/logo.png" alt="FruitSnap Logo" width="160" />
</p>

<h1 align="center">FruitSnap</h1>

<p align="center">
  Aplikasi Android pengenalan jenis buah berbasis <strong>TensorFlow Lite</strong> yang menampilkan tingkat keyakinan prediksi, <strong>manfaat</strong>, dan <strong>efek samping</strong> buah dalam Bahasa Indonesia.
</p>

---

## Fitur Utama

- **Klasifikasi Buah via Kamera & Galeri**: Mendukung pengambilan foto penuh via kamera (`FileProvider` + `ActivityResultContracts.TakePicture`) maupun pemilihan gambar dari galeri (`ActivityResultContracts.GetContent`).
- **5 Kelas Buah yang Didukung**:
  - `APEL`
  - `NANAS`
  - `PEPAYA`
  - `JAMBU`
  - `JERUK`
- **Confidence Score & Ambang Batas**: Menampilkan persentase keyakinan model serta status **Buah Tidak Dikenali** jika skor di bawah ambang batas (`60%`).
- **Informasi Kesehatan Buah**: Menampilkan ringkasan **Manfaat** dan **Efek Samping** sesuai jenis buah yang terdeteksi, dalam tata letak *scrollable* yang mendukung mode terang & gelap (*DayNight*).

## Spesifikasi Teknis

| Komponen | Keterangan |
| :--- | :--- |
| Bahasa | Java (Java 8 compatibility) |
| Android Gradle Plugin | `7.4.2` |
| Gradle Wrapper | `7.5` |
| SDK | `minSdk 23`, `compileSdk 33`, `targetSdk 33` |
| Machine Learning | TensorFlow Lite (`tensorflow-lite-support:0.1.0`, `tensorflow-lite-metadata:0.1.0`, `mlModelBinding`) |
| Input Model | Citra RGB `224 x 224` (`FLOAT32`, normalisasi `1 / 255`) |
| Izin Aplikasi | `android.permission.CAMERA` (opsional, galeri tidak membutuhkan izin tambahan) |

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
│       │   │   ├── FruitClassifier.java
│       │   │   └── MainActivity.java
│       │   ├── ml/
│       │   │   └── model.tflite
│       │   └── res/
│       │       ├── layout/activity_main.xml
│       │       ├── values/ & values-night/
│       │       └── xml/file_paths.xml
│       ├── test/java/app/ij/mlwithtensorflowlite/
│       │   └── FruitClassifierTest.java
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
   - Android Studio akan membuat file `local.properties` sesuai lokasi Android SDK di mesin Anda dan melakukan *Gradle Sync*.
3. **Build & jalankan unit test via terminal**
   Pastikan `JAVA_HOME` dan Android SDK (`ANDROID_HOME` atau `local.properties`) sudah dikonfigurasi, lalu jalankan:
   ```bash
   # Windows
   .\gradlew.bat testDebugUnitTest assembleDebug

   # macOS / Linux
   ./gradlew testDebugUnitTest assembleDebug
   ```
4. **Jalankan di perangkat / emulator**, lalu gunakan tombol **Kamera** atau **Galeri** untuk mengklasifikasikan gambar buah.

## Lisensi & Atribusi

- Proyek ini menggunakan dasar kode dari template [Image Classification App with Teachable Machine](https://youtu.be/jhGm4KDafKU) oleh **IJ Apps** di bawah lisensi [MIT](LICENSE).
