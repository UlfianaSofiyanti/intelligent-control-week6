import cv2
import os
import matplotlib.pyplot as plt

# Path ke folder gambar train (hasil download dari Roboflow)
# Beberapa project/ekspor Roboflow mungkin menaruh folder dataset dengan nama berbeda.
# Kita coba beberapa lokasi umum dan pilih yang pertama ditemukan.
candidate_folders = [
    "Bismillah-Skripsi-Allahuakbar-1/train/images",
    "dataset/rail_segmentation/train/images",
    "dataset/train/images",
    "train/images",
    "dataset/rail_segmentation/test/images",
    "dataset/rail_segmentation/valid/images",
]

image_folder = None
for p in candidate_folders:
    if os.path.exists(p):
        image_folder = p
        break

# Jika tidak ditemukan, berikan pesan yang lebih informatif dan daftar folder 'images' yang ada
if image_folder is None:
    print("❌ ERROR: Folder dataset tidak ditemukan!")
    print("Kami mencoba beberapa lokasi umum, tetapi tidak ada yang ditemukan.")
    print("Coba salah satu dari langkah berikut:")
    print("  1) Pastikan kamu sudah menjalankan script download dataset (mis. 'python download_dataset.py') jika ada.")
    print("  2) Atau ubah variabel 'image_folder' di file ini ke path tempat dataset-mu berada.")
    print("")
    print("Lokasi yang dicoba:")
    for p in candidate_folders:
        print(f"  - {p}")

    # Tampilkan beberapa folder yang ada yang mengandung 'images' untuk membantu debugging
    found = []
    for root, dirs, files in os.walk('.'):
        for d in dirs:
            if d.lower() == 'images' or d.lower().endswith('images'):
                found_path = os.path.join(root, d)
                found.append(found_path)
                if len(found) >= 20:
                    break
        if len(found) >= 20:
            break

    if found:
        print("")
        print("Contoh folder 'images' yang ditemukan di workspace:")
        for f in found[:20]:
            print(f"  - {f}")
    else:
        print("")
        print("Tidak ada folder dengan nama 'images' yang ditemukan di bawah direktori kerja saat ini.")

    print("")
    print("Jika kamu ingin, saya bisa bantu mengubah 'image_folder' di file ini ke path yang benar."
          " Sebutkan path dataset kamu atau jalankan skrip download jika perlu.")
    exit()

# Ambil semua file gambar (.jpg, .png) di folder tersebut
images = [f for f in os.listdir(image_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

# Jika tidak ada gambar, hentikan program
if not images:
    print("❌ Tidak ada gambar di folder train/images!")
    exit()

# Ambil gambar pertama
first_image = os.path.join(image_folder, images[0])
print(f"✅ Memproses gambar: {first_image}")

# Baca gambar dalam mode grayscale (hitam putih)
img = cv2.imread(first_image, cv2.IMREAD_GRAYSCALE)
if img is None:
    print("❌ Gagal membaca gambar — mungkin file rusak atau format tidak didukung.")
    exit()

# Proses Canny Edge Detection
blurred = cv2.GaussianBlur(img, (5, 5), 0)  # Blur untuk kurangi noise
edges = cv2.Canny(blurred, 50, 150)         # Deteksi tepi

# Simpan hasil ke file
cv2.imwrite("canny_result.jpg", edges)
print("✅ Hasil disimpan sebagai: canny_result.jpg")

# Tampilkan hasil di VS Code (gunakan matplotlib — aman, tidak error)
plt.figure(figsize=(8, 6))
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')  # Hilangkan sumbu x dan y
plt.show()       # Tampilkan gambar

print("✅ Program selesai. Gambar juga tersimpan di folder ini sebagai 'canny_result.jpg'.")