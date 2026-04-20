#include <iostream>
#include <vector>
#include <cmath>
#include <omp.h>
#include <algorithm>
#include <fstream>

#define ORIG_W 1024
#define ORIG_H 1024
#define SCALE_FACTOR 2.0f // Görüntüyü 2 kat büyüteceğiz
#define TILE_SIZE 32      // Cache (Önbellek) Karo Boyutu

using namespace std;

// PGM Görüntü Kaydetme Fonksiyonu
void save_pgm(const string& filename, const vector<unsigned char>& data, int w, int h) {
    ofstream file(filename, ios::binary);
    file << "P5\n" << w << " " << h << "\n255\n";
    file.write(reinterpret_cast<const char*>(data.data()), data.size());
    file.close();
}

// Test için ızgara desenli görüntü oluşturma
void generate_test_image(vector<unsigned char>& data, int w, int h) {
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            if ((x / 16) % 2 == (y / 16) % 2) data[y * w + x] = 255;
            else data[y * w + x] = 50;
        }
    }
}

// =================================================================================
// YAZILIMSAL (MANUAL) BİLİNEAR INTERPOLATION VE SINIR KONTROLÜ (CLAMPING)
// =================================================================================
inline unsigned char bilinear_interpolate(const vector<unsigned char>& img, float src_x, float src_y, int w, int h) {
    // 1. Adım: Koordinatların tam sayı kısımlarını (komşu pikselleri) bul
    int x1 = (int)floor(src_x);
    int y1 = (int)floor(src_y);
    int x2 = x1 + 1;
    int y2 = y1 + 1;

    // 2. Adım: Sınır Kontrolü (Clamping) - PDF'teki İpucu!
    // Eğer hesaplanan piksel resmin dışına taşıyorsa, onu resmin kenarına sabitle (clamp)
    x1 = max(0, min(x1, w - 1));
    x2 = max(0, min(x2, w - 1));
    y1 = max(0, min(y1, h - 1));
    y2 = max(0, min(y2, h - 1));

    // 3. Adım: Ağırlıkları (kesirli kısımları) hesapla
    float wx = src_x - floor(src_x);
    float wy = src_y - floor(src_y);

    // 4. Adım: Komşu 4 pikselin (Q) değerlerini oku
    float q11 = img[y1 * w + x1]; // Sol üst
    float q21 = img[y1 * w + x2]; // Sağ üst
    float q12 = img[y2 * w + x1]; // Sol alt
    float q22 = img[y2 * w + x2]; // Sağ alt

    // 5. Adım: Matematiksel Bilinear formülünü uygula (PDF'teki formülün koda dökülmüş hali)
    float interp_val = q11 * (1.0f - wx) * (1.0f - wy) +
                       q21 * wx * (1.0f - wy) +
                       q12 * (1.0f - wx) * wy +
                       q22 * wx * wy;

    return (unsigned char)interp_val;
}

int main() {
    int out_w = ORIG_W * SCALE_FACTOR;
    int out_h = ORIG_H * SCALE_FACTOR;

    vector<unsigned char> input(ORIG_W * ORIG_H);
    vector<unsigned char> output_standard(out_w * out_h);
    vector<unsigned char> output_tiled(out_w * out_h);

    generate_test_image(input, ORIG_W, ORIG_H);
    save_pgm("orijinal.pgm", input, ORIG_W, ORIG_H);
    cout << "Orijinal Goruntu uretildi (" << ORIG_W << "x" << ORIG_H << ")\n";
    cout << "Olceklenmis Goruntu Hedefi (" << out_w << "x" << out_h << ")\n\n";

    double start_time, end_time;
    double time_std, time_tiled;

    // =================================================================================
    // KERNEL 1: STANDART İÇ İÇE DÖNGÜLER İLE PARALEL ÖLÇEKLENDİRME
    // =================================================================================
    start_time = omp_get_wtime();
    
    // PDF İsteri: OpenMP pragma ile döngü birleştirme (collapse)
    #pragma omp parallel for collapse(2)
    for (int y = 0; y < out_h; y++) {
        for (int x = 0; x < out_w; x++) {
            float src_x = x / SCALE_FACTOR;
            float src_y = y / SCALE_FACTOR;
            output_standard[y * out_w + x] = bilinear_interpolate(input, src_x, src_y, ORIG_W, ORIG_H);
        }
    }
    
    end_time = omp_get_wtime();
    time_std = end_time - start_time;

    // =================================================================================
    // KERNEL 2: CACHE TILING (BLOKLAMA) İLE ÖNBELLEK DOSTU PARALEL ÖLÇEKLENDİRME
    // =================================================================================
    start_time = omp_get_wtime();
    
    // Resmi TILE_SIZE (Örn: 32x32) boyutunda karelere bölerek işliyoruz
    #pragma omp parallel for collapse(2)
    for (int tile_y = 0; tile_y < out_h; tile_y += TILE_SIZE) {
        for (int tile_x = 0; tile_x < out_w; tile_x += TILE_SIZE) {
            
            // TILE içindeki pikselleri işleme (Önbellek isabetini - Cache Hit artırır)
            for (int y = tile_y; y < tile_y + TILE_SIZE && y < out_h; y++) {
                for (int x = tile_x; x < tile_x + TILE_SIZE && x < out_w; x++) {
                    float src_x = x / SCALE_FACTOR;
                    float src_y = y / SCALE_FACTOR;
                    output_tiled[y * out_w + x] = bilinear_interpolate(input, src_x, src_y, ORIG_W, ORIG_H);
                }
            }
        }
    }
    
    end_time = omp_get_wtime();
    time_tiled = end_time - start_time;

    // =================================================================================
    // SONUÇLAR VE RAPORLAMA
    // =================================================================================
    save_pgm("output_standard.pgm", output_standard, out_w, out_h);
    save_pgm("output_tiled.pgm", output_tiled, out_w, out_h);

    cout << "--- PERFORMANS KARSILASTIRMASI ---\n";
    cout << "Kullanilan Is Parcacigi (Thread) : " << omp_get_max_threads() << "\n";
    cout << "Standart Yaklasim Suresi         : " << time_std * 1000.0 << " ms\n";
    cout << "Cache Tiled Yaklasim Suresi      : " << time_tiled * 1000.0 << " ms\n";
    
    if (time_tiled < time_std) {
        cout << "Hizlanma Orani (Tiling vs Std)   : " << time_std / time_tiled << "x daha hizli!\n";
    } else {
        cout << "Hizlanma Orani (Tiling vs Std)   : Fark yok veya onemsiz. (Sebebini asagida okuyun)\n";
    }

    return 0;
}