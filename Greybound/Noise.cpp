#include "Noise.h"
#include <immintrin.h>

static inline __m128i hash32_sse(__m128i x) {
    x = _mm_xor_si128(x, _mm_srli_epi32(x, 16));
    x = _mm_mullo_epi32(x, _mm_set1_epi32(0x7feb352d));
    x = _mm_xor_si128(x, _mm_srli_epi32(x, 15));
    x = _mm_mullo_epi32(x, _mm_set1_epi32(0x846ca68b));
    x = _mm_xor_si128(x, _mm_srli_epi32(x, 16));
    return x;
}

static inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16;
    return x;
}

static inline float rand01(int x, int y, int z, int seed) {
    uint32_t h = hash32(uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u ^ uint32_t(z) * 83492791u ^ uint32_t(seed));
    return (h & 0x00FFFFFF) / float(0x01000000);
}

static inline float fade(float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }
static inline float lerp(float a, float b, float t) { return a + (b - a) * t; }

// SSE fade function
static inline __m128 fade_sse(__m128 t) {
    __m128 t2 = _mm_mul_ps(t, t);
    __m128 t3 = _mm_mul_ps(t2, t);
    __m128 inner = _mm_add_ps(_mm_mul_ps(t, _mm_set1_ps(6.0f)), _mm_set1_ps(-15.0f));
    inner = _mm_add_ps(_mm_mul_ps(t, inner), _mm_set1_ps(10.0f));
    return _mm_mul_ps(t3, inner);
}

// SSE lerp
static inline __m128 lerp_sse(__m128 a, __m128 b, __m128 t) {
    return _mm_add_ps(a, _mm_mul_ps(_mm_sub_ps(b, a), t));
}

static inline __m128 rand01_sse4(__m128i x, __m128i y, __m128i z, __m128i seed) {
    __m128i h = _mm_xor_si128(
        _mm_xor_si128(
            _mm_mullo_epi32(x, _mm_set1_epi32(73856093u)),
            _mm_mullo_epi32(y, _mm_set1_epi32(19349663u))
        ),
        _mm_xor_si128(
            _mm_mullo_epi32(z, _mm_set1_epi32(83492791u)),
            seed
        )
    );
    h = hash32_sse(h);
    __m128i masked = _mm_and_si128(h, _mm_set1_epi32(0x00FFFFFF));
    return _mm_mul_ps(_mm_cvtepi32_ps(masked), _mm_set1_ps(1.0f / float(0x01000000)));
}

// 4-wide noise3 computation
static void noise3_sse4(
    __m128 x, __m128 y, __m128 z, __m128i seed,
    __m128& result
) {
    // Floor to get integer coords
    __m128 x0f = _mm_floor_ps(x);
    __m128 y0f = _mm_floor_ps(y);
    __m128 z0f = _mm_floor_ps(z);
    
    __m128i x0 = _mm_cvtps_epi32(x0f);
    __m128i y0 = _mm_cvtps_epi32(y0f);
    __m128i z0 = _mm_cvtps_epi32(z0f);
    __m128i x1 = _mm_add_epi32(x0, _mm_set1_epi32(1));
    __m128i y1 = _mm_add_epi32(y0, _mm_set1_epi32(1));
    __m128i z1 = _mm_add_epi32(z0, _mm_set1_epi32(1));
    
    // Fractional parts
    __m128 tx = _mm_sub_ps(x, x0f);
    __m128 ty = _mm_sub_ps(y, y0f);
    __m128 tz = _mm_sub_ps(z, z0f);
    
    // Fade curves
    __m128 u = fade_sse(tx);
    __m128 v = fade_sse(ty);
    __m128 w = fade_sse(tz);
    
    // 8 corner values
    __m128 c000 = rand01_sse4(x0, y0, z0, seed);
    __m128 c100 = rand01_sse4(x1, y0, z0, seed);
    __m128 c010 = rand01_sse4(x0, y1, z0, seed);
    __m128 c110 = rand01_sse4(x1, y1, z0, seed);
    __m128 c001 = rand01_sse4(x0, y0, z1, seed);
    __m128 c101 = rand01_sse4(x1, y0, z1, seed);
    __m128 c011 = rand01_sse4(x0, y1, z1, seed);
    __m128 c111 = rand01_sse4(x1, y1, z1, seed);
    
    // Trilinear interpolation
    __m128 x00 = lerp_sse(c000, c100, u);
    __m128 x10 = lerp_sse(c010, c110, u);
    __m128 x01 = lerp_sse(c001, c101, u);
    __m128 x11 = lerp_sse(c011, c111, u);
    
    __m128 y0v = lerp_sse(x00, x10, v);
    __m128 y1v = lerp_sse(x01, x11, v);
    
    result = _mm_sub_ps(_mm_mul_ps(lerp_sse(y0v, y1v, w), _mm_set1_ps(2.0f)), _mm_set1_ps(1.0f));
}

static float noise3(float x, float y, float z, int seed) {
    int x0 = (int)std::floor(x), y0 = (int)std::floor(y), z0 = (int)std::floor(z);
    int x1 = x0 + 1, y1 = y0 + 1, z1 = z0 + 1;
    float tx = x - x0, ty = y - y0, tz = z - z0;
    float u = fade(tx), v = fade(ty), w = fade(tz);

    float c000 = rand01(x0, y0, z0, seed);
    float c100 = rand01(x1, y0, z0, seed);
    float c010 = rand01(x0, y1, z0, seed);
    float c110 = rand01(x1, y1, z0, seed);
    float c001 = rand01(x0, y0, z1, seed);
    float c101 = rand01(x1, y0, z1, seed);
    float c011 = rand01(x0, y1, z1, seed);
    float c111 = rand01(x1, y1, z1, seed);

    float x00 = lerp(c000, c100, u);
    float x10 = lerp(c010, c110, u);
    float x01 = lerp(c001, c101, u);
    float x11 = lerp(c011, c111, u);

    float y0v = lerp(x00, x10, v);
    float y1v = lerp(x01, x11, v);

    return lerp(y0v, y1v, w) * 2.f - 1.f;
}

void fbm2_sse4(
    const float* __restrict wx,  // 4 x-coords
    float wz,                     // Shared z-coord  
    int seed, int octaves,
    float* __restrict out        // 4 output heights
) {
    __m128 sum = _mm_setzero_ps();
    __m128 amp = _mm_set1_ps(1.0f);
    __m128 freq = _mm_set1_ps(1.0f);
    
    __m128 xBase = _mm_loadu_ps(wx);
    __m128 zBase = _mm_set1_ps(wz);
    __m128 yBase = _mm_setzero_ps();
    
    for (int i = 0; i < octaves; i++) {
        __m128 x = _mm_mul_ps(xBase, freq);
        __m128 z = _mm_mul_ps(zBase, freq);
        
        __m128 noise;
        noise3_sse4(x, yBase, z, _mm_set1_epi32(seed + i * 101), noise);
        
        // sum += noise^2 * amp
        sum = _mm_add_ps(sum, _mm_mul_ps(_mm_mul_ps(noise, noise), amp));
        
        freq = _mm_mul_ps(freq, _mm_set1_ps(2.0f));
        amp = _mm_mul_ps(amp, _mm_set1_ps(0.5f));
    }
    
    _mm_storeu_ps(out, sum);
}

// Original scalar implementations for compatibility
float fbm3(float x, float y, float z, int seed, int octaves, float lac, float gain) {
    float sum = 0.f, amp = 1.f, freq = 1.f;
    for (int i = 0; i < octaves; i++) {
        float height = noise3(x * freq, y * freq, z * freq, seed + i * 101);
        sum += height * height * amp;
        freq *= lac;
        amp *= gain;
    }
    return sum;
}

float fbm2(float x, float z, int seed, int octaves, float lac, float gain) {
    return fbm3(x, 0.0f, z, seed, octaves, lac, gain);
}
