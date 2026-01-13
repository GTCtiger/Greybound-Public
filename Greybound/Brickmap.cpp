#include "Brickmap.h"
#include <cstring>

#if defined(_MSC_VER)
#if defined(_M_IX86) || defined(_M_X64)
#include <immintrin.h>
inline void prefetch_read(const void* p) {
    _mm_prefetch((const char*)p, _MM_HINT_T2);
}
#elif defined(_M_ARM) || defined(_M_ARM64)
#include <intrin.h>
inline void prefetch_read(const void* p) { __prefetch(p); }
#else
inline void prefetch_read(const void*) {}
#endif
#elif defined(__clang__) || defined(__GNUC__)
inline void prefetch_read(const void* p) { __builtin_prefetch(p, 0, 1); }
#else
inline void prefetch_read(const void*) {}
#endif

// 64-bit occupancy mask for a brick
uint64_t computeBrickOccupancy(const uint8_t* brickData) {
    uint64_t mask = 0;
    
    // Iterate through 4x4x4 sub-cells
    for (int sz = 0; sz < 4; ++sz) {
        for (int sy = 0; sy < 4; ++sy) {
            for (int sx = 0; sx < 4; ++sx) {
                // Check 2x2x2 voxels in this sub-cell
                bool hasVoxel = false;
                
                int baseX = sx * 2;
                int baseY = sy * 2;
                int baseZ = sz * 2;
                
                for (int dz = 0; dz < 2 && !hasVoxel; ++dz) {
                    for (int dy = 0; dy < 2 && !hasVoxel; ++dy) {
                        for (int dx = 0; dx < 2 && !hasVoxel; ++dx) {
                            int x = baseX + dx;
                            int y = baseY + dy;
                            int z = baseZ + dz;
                            int idx = (z << 6) | (y << 3) | x;  // z*64 + y*8 + x
                            if (brickData[idx] != 0) {
                                hasVoxel = true;
                            }
                        }
                    }
                }
                
                if (hasVoxel) {
                    int bitIdx = (sz << 4) | (sy << 2) | sx;  // sz*16 + sy*4 + sx
                    mask |= (1ULL << bitIdx);
                }
            }
        }
    }
    
    return mask;
}


BrickmapChunk buildBrickmap(const VoxelWorld& w) {
    BrickmapChunk bm;
    bm.bricksPerAxis = w.N / BRICK_SIZE;
    const int bpa = bm.bricksPerAxis;
    const int totalBricks = bpa * bpa * bpa;

    bm.brickPointers.resize(totalBricks, BRICK_EMPTY);
    bm.brickOccupancy.resize(totalBricks, 0);
    bm.brickData.clear();
    
    // Initialize hierarchical structures
    // For chunk sizes up to 64 (8 bricks per axis), we have 4x4x4 = 64 super-cells
    const int superCellsPerAxis = (bpa + 1) / 2;  // Ceil division
    const int totalSuperCells = superCellsPerAxis * superCellsPerAxis * superCellsPerAxis;
    bm.superCellMasks.resize(64, 0);  // Fixed 64 for 4x4x4 super-cells
    bm.chunkOccupancy = 0;
    
    const size_t estimatedNonEmpty = (size_t)totalBricks / 8;
    bm.brickData.reserve(estimatedNonEmpty * BRICK_VOXELS);

    const int N = w.N;
    const uint8_t* __restrict mat = w.mat.data();

    uint32_t brickDataOffset = 0;

    // Temporary buffer for brick data
    alignas(64) uint8_t tempBrick[BRICK_VOXELS];

    for (int bz = 0; bz < bpa; ++bz) {
        const int voxZ = bz * BRICK_SIZE;
        
        for (int by = 0; by < bpa; ++by) {
            const int voxY = by * BRICK_SIZE;
            
            for (int bx = 0; bx < bpa; ++bx) {
                const int voxX = bx * BRICK_SIZE;
                const int brickIdx = (bz * bpa + by) * bpa + bx;

                const uint8_t m000 = mat[(size_t)(voxZ * N + voxY) * N + voxX];
                const uint8_t m777 = mat[(size_t)((voxZ + 7) * N + (voxY + 7)) * N + (voxX + 7)];
                
                // if corners differ, brick is non-trivial
                bool quickNonTrivial = (m000 != m777);
                
                if (!quickNonTrivial) {
                    // Full scan needed
                    const uint8_t firstMat = m000;
                    bool allSame = true;
                    bool allEmpty = (firstMat == 0);
                    
                    // Process 8 bytes at a time
                    for (int lz = 0; lz < BRICK_SIZE && (allSame || allEmpty); ++lz) {
                        for (int ly = 0; ly < BRICK_SIZE && (allSame || allEmpty); ++ly) {
                            const size_t rowBase = (size_t)((voxZ + lz) * N + (voxY + ly)) * N + voxX;
                            
                            uint64_t row;
                            std::memcpy(&row, &mat[rowBase], 8);
                            
                            if (allEmpty && row != 0) allEmpty = false;
                            
                            if (allSame) {
                                uint64_t pattern = (uint64_t)firstMat * 0x0101010101010101ULL;
                                if (row != pattern) allSame = false;
                            }
                        }
                    }

                    if (allEmpty) {
                        bm.brickPointers[brickIdx] = BRICK_EMPTY;
                        bm.brickOccupancy[brickIdx] = 0;
                        continue;
                    }
                    
                    if (allSame) {
                        bm.brickPointers[brickIdx] = BRICK_SOLID_FLAG | firstMat;
                        bm.brickOccupancy[brickIdx] = 0xFFFFFFFFFFFFFFFFULL;  // All sub-cells occupied
                        
                        // Update hierarchical structures
                        int scx = bx / 2, scy = by / 2, scz = bz / 2;
                        int superCellIdx = (scz * 4 + scy) * 4 + scx;
                        if (superCellIdx < 64) {
                            int localBrickIdx = ((bz & 1) << 2) | ((by & 1) << 1) | (bx & 1);
                            bm.superCellMasks[superCellIdx] |= (1 << localBrickIdx);
                            bm.chunkOccupancy |= (1ULL << superCellIdx);
                        }
                        continue;
                    }
                }
                
                int di = 0;
                for (int lz = 0; lz < BRICK_SIZE; ++lz) {
                    for (int ly = 0; ly < BRICK_SIZE; ++ly) {
                        const size_t srcBase = (size_t)((voxZ + lz) * N + (voxY + ly)) * N + voxX;
                        
                        if (ly < BRICK_SIZE - 1) {
                            prefetch_read(&mat[srcBase + N]);
                        }
                        
                        std::memcpy(&tempBrick[di], &mat[srcBase], 8);
                        di += 8;
                    }
                }
                
                // Compute occupancy mask
                uint64_t occMask = computeBrickOccupancy(tempBrick);
                
                // If occupancy is zero, the brick is empty
                if (occMask == 0) {
                    bm.brickPointers[brickIdx] = BRICK_EMPTY;
                    bm.brickOccupancy[brickIdx] = 0;
                    continue;
                }
                
                // Store brick data
                bm.brickPointers[brickIdx] = brickDataOffset;
                bm.brickOccupancy[brickIdx] = occMask;

                const size_t oldSize = bm.brickData.size();
                bm.brickData.resize(oldSize + BRICK_VOXELS);
                std::memcpy(bm.brickData.data() + oldSize, tempBrick, BRICK_VOXELS);
                
                brickDataOffset += BRICK_VOXELS;
                
                // Update hierarchical structures
                int scx = bx / 2, scy = by / 2, scz = bz / 2;
                int superCellIdx = (scz * 4 + scy) * 4 + scx;
                if (superCellIdx < 64) {
                    int localBrickIdx = ((bz & 1) << 2) | ((by & 1) << 1) | (bx & 1);
                    bm.superCellMasks[superCellIdx] |= (1 << localBrickIdx);
                    bm.chunkOccupancy |= (1ULL << superCellIdx);
                }
            }
        }
    }

    // Shrink to fit
    bm.brickData.shrink_to_fit();
    
    return bm;
}
