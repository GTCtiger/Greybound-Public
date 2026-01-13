#pragma once
#include "Common.h"

float fbm3(float x, float y, float z, int seed, int octaves, float lac = 2.f, float gain = 0.5f);
float fbm2(float x, float z, int seed, int octaves, float lac = 2.f, float gain = 0.5f);

void fbm2_sse4(const float* wx, float wz, int seed, int octaves, float* out);
