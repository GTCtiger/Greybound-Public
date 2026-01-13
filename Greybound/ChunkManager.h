#pragma once
#include "Common.h"
#include "ThreadPool.h"
#include "Noise.h"
#include "Brickmap.h"
#include "VoxelModel.h"
#include "Utils.h"

// External SIMD FBM function
extern void fbm2_sse4(const float* wx, float wz, int seed, int octaves, float* out);

// GPU chunk structure
struct alignas(16) ChunkGPU {
    glm::ivec4 coord_bricksPerAxis;
    glm::uvec4 ptrBase_dataBase_ptrCount_dataSize;
    glm::uvec4 occBase_superCellBase_chunkOccLo_chunkOccHi;
};
static_assert(sizeof(ChunkGPU) == 48);

struct GeneratedChunkData {
    glm::ivec3 coord;
    BrickmapChunk brickmap;
    int lodLevel;
};

struct IVec3Hash {
    size_t operator()(const glm::ivec3& v) const noexcept {
        size_t h1 = std::hash<int>()(v.x);
        size_t h2 = std::hash<int>()(v.y);
        size_t h3 = std::hash<int>()(v.z);
        return h1 ^ (h2 << 1) ^ (h3 << 2);
    }
};

static inline int calculateLODLevel(int, int = 0) { return 0; }

static inline VoxelWorld generateTerrainSerial(int N, int seed, int worldOffX, int worldOffY, int worldOffZ, int lodLevel = 0) {
    VoxelWorld w{};
    w.N = N;
    w.mat.assign((size_t)N * N * N, 0u);

    const int baseHeight = 64;
    const int heightAmp = 200;
    const int snowLine = baseHeight + (int)(heightAmp * 0.75f);

    const float freq = 1.0f / 512.0f;

    const int heightOctaves = (lodLevel <= 0) ? 6 : (lodLevel == 1) ? 5 : (lodLevel == 2) ? 4 : 3;
    const int caveOctaves = (lodLevel <= 0) ? 5 : (lodLevel == 1) ? 3 : (lodLevel == 2) ? 2 : 0;
    const bool doCaves = (caveOctaves > 0);

    const float caveFreq = freq * 3.0f;
    const float caveThresh = 0.8f;

    // Precompute heightmap for all XZ positions
    std::vector<int> heightMap(N * N);
    
    // Process 4 columns at a time with SIMD
    for (int z = 0; z < N; z++) {
        const int wz = worldOffZ + z;
        const float wzf = float(wz) * freq;
        
        int x = 0;
        // SIMD path: 4 columns at a time
        for (; x + 3 < N; x += 4) {
            float wxArr[4] = {
                float(worldOffX + x) * freq,
                float(worldOffX + x + 1) * freq,
                float(worldOffX + x + 2) * freq,
                float(worldOffX + x + 3) * freq
            };
            float hArr[4];
            
            fbm2_sse4(wxArr, wzf, seed, heightOctaves, hArr);
            
            heightMap[z * N + x + 0] = (int)std::floor(float(baseHeight) + hArr[0] * float(heightAmp));
            heightMap[z * N + x + 1] = (int)std::floor(float(baseHeight) + hArr[1] * float(heightAmp));
            heightMap[z * N + x + 2] = (int)std::floor(float(baseHeight) + hArr[2] * float(heightAmp));
            heightMap[z * N + x + 3] = (int)std::floor(float(baseHeight) + hArr[3] * float(heightAmp));
        }
        
        // Scalar fallback for remaining columns
        for (; x < N; x++) {
            const float h = float(baseHeight) + fbm2(float(worldOffX + x) * freq, wzf, seed, heightOctaves) * float(heightAmp);
            heightMap[z * N + x] = (int)std::floor(h);
        }
    }

    // Fill voxels using precomputed heights
    for (int z = 0; z < N; z++) {
        const int wz = worldOffZ + z;
        const float wz3 = float(wz) * caveFreq;
        
        for (int x = 0; x < N; x++) {
            const int wx = worldOffX + x;
            const float wx3 = float(wx) * caveFreq;
            
            const int H = heightMap[z * N + x];
            const int yMinLocal = std::max(0, -worldOffY);
            const int yMaxLocal = std::min(N - 1, H - worldOffY);

            if (yMaxLocal < yMinLocal) {
                if (H > snowLine) {
                    const int sy = H + 1;
                    if (sy >= worldOffY && sy < worldOffY + N) {
                        w.mat[(size_t)(z * N + (sy - worldOffY)) * N + x] = MAT_SNOW;
                    }
                }
                continue;
            }

            for (int y = yMinLocal; y <= yMaxLocal; ++y) {
                const int wy = worldOffY + y;

                if (doCaves && (wy < H - 7)) {
                    const float c = fbm3(wx3, float(wy) * caveFreq, wz3, seed + 1337, caveOctaves);
                    if (c > caveThresh) continue;
                }

                uint8_t m;
                if (wy >= H - 1) m = MAT_GRASS;
                else if (wy >= H - 4) m = MAT_DIRT;
                else m = MAT_STONE;
                
                if (wy > snowLine - 25) m = MAT_STONE;

                w.mat[(z * N + y) * N + x] = m;
            }

            if (H > snowLine) {
                const int sy = H + 1;
                if (sy >= worldOffY && sy < worldOffY + N) {
                    w.mat[(size_t)(z * N + (sy - worldOffY)) * N + x] = MAT_SNOW;
                }
            }
        }
    }

    // Spawn 6-voxel-tall grass blades on top of grass blocks
    if (lodLevel == 0) {
        // Probability is deterministic per XZ column.
        const uint32_t thresh = (uint32_t)(0.12f * 4294967295.0f);

        for (int z = 0; z < N; ++z) {
            for (int x = 0; x < N; ++x) {
                const int H = heightMap[z * N + x];

                // Don't grow grass above snow.
                if (H >= snowLine - 4) continue;

                const int wySurface = H;
                if (wySurface < worldOffY || wySurface >= worldOffY + N) continue;

                const int ySurfaceLocal = wySurface - worldOffY;
                // Keep blades entirely inside the same 8-voxel brick as the surface to avoid turning lots of otherwise-empty air bricks into stored bricks.
                if ((ySurfaceLocal & 7) > 1) continue;
                const size_t surfaceIdx = (size_t)(z * N + ySurfaceLocal) * N + x;
                if (w.mat[surfaceIdx] != MAT_GRASS) continue;

                // Deterministic chance
                const int wx = worldOffX + x;
                const int wz = worldOffZ + z;
                uint32_t h = hashCoord(wx, 0, wz) ^ (uint32_t)seed;
                if (h > thresh) continue;

                // Need at least 1 air voxel above surface to place the blade
                bool anyPlaced = false;
                for (int i = 1; i <= 6; ++i) {
                    const int wy = wySurface + i;
                    if (wy < worldOffY || wy >= worldOffY + N) continue;
                    const int yLocal = wy - worldOffY;
                    const size_t idx = (size_t)(z * N + yLocal) * N + x;
                    if (w.mat[idx] != MAT_AIR) break; // blocked
                    w.mat[idx] = MAT_TALL_GRASS;
                    anyPlaced = true;
                }

                // If the base voxel couldn't be placed, nothing to do.
                (void)anyPlaced;
            }
        }
    }
    
    return w;
}

class ChunkManager {
public:
    int maxActiveChunks = 8192;
    std::unordered_set<glm::ivec3, IVec3Hash> loadedChunks;
    std::unordered_map<glm::ivec3, int, IVec3Hash> loadedChunkLOD;
    std::unordered_set<glm::ivec3, IVec3Hash> pendingChunks;

    std::mutex queueMutex;
    std::vector<GeneratedChunkData> uploadQueue;

    int renderRadius = 15;
    int verticalRadius = 3;
    std::vector<glm::ivec3> unloadQueue;
    int chunkSize = 64;
    int seed = 1337;
    int lodBias = 0;

    StructureSpawner spawner;

    glm::ivec3 lastCenter = glm::ivec3(std::numeric_limits<int>::max());
    int lastRenderRadius = -1;
    int lastVerticalRadius = -1;
    int lastChunkSize = -1;
    std::vector<glm::ivec3> cachedNeeded;
    size_t scanCursor = 0;

    static uint32_t defaultWorkerCount() {
        uint32_t hc = std::thread::hardware_concurrency();
        return std::max(1u, hc > 5 ? hc - 5u : 1u);
    }

    ThreadPool pool;
    ChunkManager() : pool(defaultWorkerCount()) {}

    void update(glm::vec3 camPos, int chunksPerFrameLimit) {
        const glm::ivec3 center(
            (int)std::floor(camPos.x / chunkSize),
            (int)std::floor(camPos.y / chunkSize),
            (int)std::floor(camPos.z / chunkSize));

        const bool topologyChanged =
            (center != lastCenter) ||
            (renderRadius != lastRenderRadius) ||
            (verticalRadius != lastVerticalRadius) ||
            (chunkSize != lastChunkSize);

        const int layers = 2 * verticalRadius + 1;
        const double safeR = std::sqrt((double)maxActiveChunks / (layers * 3.141592653589793));
        const int maxSafeRenderRadius = std::max(1, (int)std::floor(safeR));
        renderRadius = std::min(renderRadius, maxSafeRenderRadius);

        if (topologyChanged) {
            lastCenter = center;
            lastRenderRadius = renderRadius;
            lastVerticalRadius = verticalRadius;
            lastChunkSize = chunkSize;
            scanCursor = 0;

            cachedNeeded.clear();
            cachedNeeded.reserve((size_t)(2 * renderRadius + 1) * (2 * renderRadius + 1) * (2 * verticalRadius + 1));
            const int64_t r2 = (int64_t)renderRadius * (int64_t)renderRadius;

            for (int y = -verticalRadius; y <= verticalRadius; ++y) {
                for (int z = -renderRadius; z <= renderRadius; ++z) {
                    for (int x = -renderRadius; x <= renderRadius; ++x) {
                        if (x * x + z * z <= r2) {
                            cachedNeeded.push_back({ center.x + x, center.y + y, center.z + z });
                        }
                    }
                }
            }

            std::sort(cachedNeeded.begin(), cachedNeeded.end(), [&center](glm::ivec3 a, glm::ivec3 b) {
                const int da = (a.x - center.x) * (a.x - center.x) + (a.y - center.y) * (a.y - center.y) + (a.z - center.z) * (a.z - center.z);
                const int db = (b.x - center.x) * (b.x - center.x) + (b.y - center.y) * (b.y - center.y) + (b.z - center.z) * (b.z - center.z);
                return da < db;
            });

            std::vector<glm::ivec3> toUnload;
            const int64_t rr2 = (int64_t)renderRadius * (int64_t)renderRadius;

            for (auto& c : loadedChunks) {
                const int dx = c.x - center.x;
                const int dy = c.y - center.y;
                const int dz = c.z - center.z;
                if (std::abs(dy) > verticalRadius || (int64_t)dx * dx + (int64_t)dz * dz > rr2) {
                    toUnload.push_back(c);
                }
            }

            if (!toUnload.empty()) {
                for (auto& c : toUnload) {
                    loadedChunks.erase(c);
                    loadedChunkLOD.erase(c);
                }
                std::lock_guard<std::mutex> lock(queueMutex);
                for (auto& c : toUnload) unloadQueue.push_back(c);
            }
        }

        int queuedCount = 0;
        size_t i = scanCursor;

        for (; i < cachedNeeded.size() && queuedCount < chunksPerFrameLimit; ++i) {
            const glm::ivec3 c = cachedNeeded[i];
            if (pendingChunks.find(c) != pendingChunks.end()) continue;

            const int dx = c.x - center.x;
            const int dz = c.z - center.z;
            const int distSqXZ = dx * dx + dz * dz;
            int desiredLOD = calculateLODLevel(distSqXZ);
            if (distSqXZ <= 1) desiredLOD = 0;
            desiredLOD = std::clamp(desiredLOD + lodBias, 0, 3);

            auto itLoaded = loadedChunks.find(c);
            if (itLoaded != loadedChunks.end()) {
                auto itLOD = loadedChunkLOD.find(c);
                const int curLOD = (itLOD != loadedChunkLOD.end()) ? itLOD->second : 0;
                if (curLOD == desiredLOD) continue;
            }

            pendingChunks.insert(c);
            queuedCount++;

            const int cs = chunkSize;
            const int sd = seed;
            const int lodLevel = desiredLOD;

            pool.enqueue([this, c, cs, sd, lodLevel]() {
                const int worldX = c.x * cs;
                const int worldY = c.y * cs;
                const int worldZ = c.z * cs;

                VoxelWorld w = generateTerrainSerial(cs, sd, worldX, worldY, worldZ, lodLevel);

                if (this->spawner.hasContent()) {
                    this->spawner.applyToChunk(w, worldX, worldY, worldZ, sd, lodLevel);
                }

                GeneratedChunkData data;
                data.coord = c;
                data.lodLevel = lodLevel;
                data.brickmap = buildBrickmap(w);

                {
                    std::lock_guard<std::mutex> lock(queueMutex);
                    uploadQueue.push_back(std::move(data));
                }
            });
        }
        scanCursor = i;
    }

    bool popUnload(glm::ivec3& out) {
        std::lock_guard<std::mutex> lock(queueMutex);
        if (unloadQueue.empty()) return false;
        out = unloadQueue.back();
        unloadQueue.pop_back();
        return true;
    }

    bool popUpload(GeneratedChunkData& out) {
        std::lock_guard<std::mutex> lock(queueMutex);
        if (uploadQueue.empty()) return false;
        out = std::move(uploadQueue.back());
        uploadQueue.pop_back();
        return true;
    }
};
