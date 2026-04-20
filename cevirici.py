import os
from PIL import Image

# Dönüştürülecek dosyaların listesi (Uzantısız)
dosyalar = ["orijinal", "output_standard", "output_tiled"]

print("PGM -> PNG Dönüştürme İşlemi Başlıyor...\n")

for ad in dosyalar:
    pgm_dosya = f"{ad}.pgm"
    png_dosya = f"{ad}.png"
    
    # Dosyanın o klasörde var olup olmadığını kontrol et
    if os.path.exists(pgm_dosya):
        try:
            # PGM'yi aç ve PNG olarak kaydet
            img = Image.open(pgm_dosya)
            img.save(png_dosya)
            print(f"✅ Başarılı: '{pgm_dosya}' -> '{png_dosya}' olarak kaydedildi.")
        except Exception as e:
            print(f"❌ Hata: '{pgm_dosya}' dönüştürülürken bir sorun oluştu. Detay: {e}")
    else:
        print(f"⚠️ Uyarı: '{pgm_dosya}' bulunamadı. Lütfen önce C++ kodunu (exe) çalıştırdığınızdan emin olun.")

print("\nİşlem Tamamlandı! Artık resimlere tıklayıp normal bir şekilde görebilirsiniz.")