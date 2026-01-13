#pragma once
#include "Common.h"

static constexpr int BRICK_SIZE = 8;           // 8x8x8 voxels per brick
static constexpr int BRICK_VOXELS = BRICK_SIZE * BRICK_SIZE * BRICK_SIZE; // 512
static constexpr int BRICK_SIZE_SHIFT = 3;     // log2(8)

static constexpr uint32_t BRICK_EMPTY = 0xFFFFFFFFu;
static constexpr uint32_t BRICK_SOLID_FLAG = 0x80000000u;

// Voxel data
struct VoxelWorld {
    int N;
    std::vector<uint8_t> mat;

    uint8_t at(int x, int y, int z) const { return mat[(z * N + y) * N + x]; }
    void set(int x, int y, int z, uint8_t m) { mat[(z * N + y) * N + x] = m; }
};

// Brickmap chunk data with hierarchical acceleration structures
struct BrickmapChunk {
    int bricksPerAxis;  // chunk size / BRICK_SIZE

    std::vector<uint32_t> brickPointers;
    std::vector<uint8_t> brickData; 
  
    std::vector<uint64_t> brickOccupancy;
    
    uint64_t chunkOccupancy = 0;
    
    std::vector<uint8_t> superCellMasks;
};

BrickmapChunk buildBrickmap(const VoxelWorld& w);

uint64_t computeBrickOccupancy(const uint8_t* brickData);
