#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#define WIDTH 1024
#define HEIGHT 1024
#define ANGLE 45.0f // Döndürme açısı (Derece)
#define PI 3.14159265359f

// CUDA Hata Kontrol Makrosu
#define checkCudaErrors(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA Hatası: %s dosya %s satır %d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

// PGM formatında görüntü kaydetme fonksiyonu
void save_pgm(const char *filename, unsigned char *data, int w, int h) {
    FILE *f = fopen(filename, "wb");
    if (!f) { printf("Dosya oluşturulamadı!\n"); return; }
    fprintf(f, "P5\n%d %d\n255\n", w, h);
    fwrite(data, 1, w * h, f);
    fclose(f);
}

// Test için kareli/ızgaralı bir görüntü oluşturalım (Rotasyon farkını net görmek için)
void generate_test_image(unsigned char *data, int w, int h) {
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            if ((x / 32) % 2 == (y / 32) % 2) data[y * w + x] = 255; // Beyaz
            else data[y * w + x] = 50; // Koyu Gri
        }
    }
}

// ======================================================================================
// KERNEL 1: TEXTURE OBJECT İLE DÖNDÜRME VE DONANIMSAL INTERPOLATION
// ======================================================================================
__global__ void rotate_texture_kernel(cudaTextureObject_t texObj, unsigned char* output, int w, int h, float angle_rad) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    float cx = w / 2.0f;
    float cy = h / 2.0f;
    
    // Merkez referanslı koordinatlar
    float dx = x - cx;
    float cy_diff = y - cy;

    float cos_a = cosf(angle_rad);
    float sin_a = sinf(angle_rad);

    // Kaynak piksel koordinatını hesapla (Ters rotasyon)
    float src_x = dx * cos_a + cy_diff * sin_a + cx;
    float src_y = -dx * sin_a + cy_diff * cos_a + cy;

    // Texture Object normalized coordinates (0.0 - 1.0) istediği için bölüyoruz
    float u = src_x / w;
    float v = src_y / h;

    // cudaReadModeNormalizedFloat aktif olduğu için dönen değer 0.0f ile 1.0f arasındadır.
    // Orijinal 0-255 formatına çevirmek için 255 ile çarpıyoruz.
    float val = tex2D<float>(texObj, u, v);
    output[y * w + x] = (unsigned char)(val * 255.0f);
}

// ======================================================================================
// KERNEL 2: GLOBAL MEMORY İLE DÖNDÜRME VE YAZILIMSAL (MANUAL) BİLİNEAR INTERPOLATION
// ======================================================================================
__global__ void rotate_global_kernel(unsigned char* input, unsigned char* output, int w, int h, float angle_rad) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    float cx = w / 2.0f;
    float cy = h / 2.0f;

    float dx = x - cx;
    float cy_diff = y - cy;

    float cos_a = cosf(angle_rad);
    float sin_a = sinf(angle_rad);

    float src_x = dx * cos_a + cy_diff * sin_a + cx;
    float src_y = -dx * sin_a + cy_diff * cos_a + cy;

    // Sınır kontrolü
    if (src_x < 0 || src_x >= w - 1 || src_y < 0 || src_y >= h - 1) {
        output[y * w + x] = 0; // Sınır dışı siyah
        return;
    }

    // Yazılımsal Bilinear Interpolation Hesaplaması
    int x0 = (int)floorf(src_x);
    int y0 = (int)floorf(src_y);
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    float wx = src_x - x0;
    float wy = src_y - y0;

    float v00 = input[y0 * w + x0];
    float v10 = input[y0 * w + x1];
    float v01 = input[y1 * w + x0];
    float v11 = input[y1 * w + x1];

    float interp_val = v00 * (1 - wx) * (1 - wy) +
                       v10 * wx * (1 - wy) +
                       v01 * (1 - wx) * wy +
                       v11 * wx * wy;

    output[y * w + x] = (unsigned char)interp_val;
}

int main() {
    int img_size = WIDTH * HEIGHT;
    float angle_rad = ANGLE * PI / 180.0f;

    // CPU Bellek Tahsisi
    unsigned char *h_input = (unsigned char*)malloc(img_size);
    unsigned char *h_output_tex = (unsigned char*)malloc(img_size);
    unsigned char *h_output_glob = (unsigned char*)malloc(img_size);

    generate_test_image(h_input, WIDTH, HEIGHT);
    save_pgm("orijinal.pgm", h_input, WIDTH, HEIGHT);
    printf("Orijinal görüntü oluşturuldu (1024x1024).\n");

    // ==========================================
    // GPU Bellek Tahsisi
    // ==========================================
    unsigned char *d_output_tex, *d_output_glob, *d_input_glob;
    checkCudaErrors(cudaMalloc(&d_output_tex, img_size));
    checkCudaErrors(cudaMalloc(&d_output_glob, img_size));
    checkCudaErrors(cudaMalloc(&d_input_glob, img_size));

    // Global Memory için veri kopyalama
    checkCudaErrors(cudaMemcpy(d_input_glob, h_input, img_size, cudaMemcpyHostToDevice));

    // ==========================================
    // ÖDEV İSTERİ: Texture Object Oluşturma
    // ==========================================
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKindUnsigned);
    cudaArray_t cuArray;
    checkCudaErrors(cudaMallocArray(&cuArray, &channelDesc, WIDTH, HEIGHT));
    checkCudaErrors(cudaMemcpy2DToArray(cuArray, 0, 0, h_input, WIDTH * sizeof(unsigned char), WIDTH * sizeof(unsigned char), HEIGHT, cudaMemcpyHostToDevice));

    cudaResourceDesc resDesc;
    memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = cuArray;

    cudaTextureDesc texDesc;
    memset(&texDesc, 0, sizeof(texDesc));
    texDesc.addressMode[0] = cudaAddressModeBorder; // Boşlukları siyah doldurur
    texDesc.addressMode[1] = cudaAddressModeBorder;
    texDesc.filterMode = cudaFilterModeLinear;      // Bilinear Interpolation (DONANIMSAL)
    texDesc.readMode = cudaReadModeNormalizedFloat; // Okunan int değerleri [0.0, 1.0] float'a çevir (ÖDEV İSTERİ)
    texDesc.normalizedCoords = 1;                   // Koordinatları normalize et (0-1 arası u,v)

    cudaTextureObject_t texObj = 0;
    checkCudaErrors(cudaCreateTextureObject(&texObj, &resDesc, &texDesc, NULL));

    // ==========================================
    // KERNEL ÇALIŞTIRMA VE ZAMAN ÖLÇÜMÜ
    // ==========================================
    dim3 threads(16, 16);
    dim3 blocks((WIDTH + threads.x - 1) / threads.x, (HEIGHT + threads.y - 1) / threads.y);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float ms_tex = 0, ms_glob = 0;

    // 1. TEXTURE KERNEL
    cudaEventRecord(start);
    rotate_texture_kernel<<<blocks, threads>>>(texObj, d_output_tex, WIDTH, HEIGHT, angle_rad);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms_tex, start, stop);

    // 2. GLOBAL KERNEL
    cudaEventRecord(start);
    rotate_global_kernel<<<blocks, threads>>>(d_input_glob, d_output_glob, WIDTH, HEIGHT, angle_rad);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms_glob, start, stop);

    // Sonuçları host'a geri alma
    checkCudaErrors(cudaMemcpy(h_output_tex, d_output_tex, img_size, cudaMemcpyDeviceToHost));
    checkCudaErrors(cudaMemcpy(h_output_glob, d_output_glob, img_size, cudaMemcpyDeviceToHost));

    // Sonuçları kaydetme
    save_pgm("output_texture.pgm", h_output_tex, WIDTH, HEIGHT);
    save_pgm("output_global.pgm", h_output_glob, WIDTH, HEIGHT);

    // Performans Raporu
    printf("\n--- KARŞILAŞTIRMA SONUÇLARI ---\n");
    printf("Texture Memory Kernel Süresi : %f ms\n", ms_tex);
    printf("Global Memory Kernel Süresi  : %f ms\n", ms_glob);
    printf("Hızlanma Oranı               : %.2fx daha hızlı\n", ms_glob / ms_tex);
    printf("Görüntüler 'output_texture.pgm' ve 'output_global.pgm' olarak kaydedildi.\n");

    // Temizlik
    cudaDestroyTextureObject(texObj);
    cudaFreeArray(cuArray);
    cudaFree(d_output_tex);
    cudaFree(d_output_glob);
    cudaFree(d_input_glob);
    free(h_input);
    free(h_output_tex);
    free(h_output_glob);

    return 0;
}