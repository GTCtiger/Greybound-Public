#include "Utils.h"

std::vector<char> readFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open file: " + path);
    size_t sz = (size_t)f.tellg();
    std::vector<char> data(sz);
    f.seekg(0);
    f.read(data.data(), sz);
    return data;
}

uint32_t mix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x7feb352dU;
    h ^= h >> 15;
    h *= 0x846ca68bU;
    h ^= h >> 16;
    return h;
}

uint32_t hashCoord(int x, int y, int z) {
    uint32_t ux = (uint32_t)x * 0x9e3779b1U;
    uint32_t uy = (uint32_t)y * 0x85ebca6bU;
    uint32_t uz = (uint32_t)z * 0xc2b2ae35U;
    return mix32(ux ^ uy ^ uz);
}

uint32_t nextPow2_u32(uint32_t v) {
    if (v <= 1u) return 1u;
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}
