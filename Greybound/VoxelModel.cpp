#include "VoxelModel.h"

#include "ObjMesh.h"
#include "Noise.h"

#include <deque>


template <typename T>
static void writePod(std::ofstream& o, const T& v) {
    o.write(reinterpret_cast<const char*>(&v), sizeof(T));
    if (!o) throw std::runtime_error("write failed");
}

template <typename T>
static void readPod(std::ifstream& i, T& v) {
    i.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!i) throw std::runtime_error("read failed");
}

static inline void findMinMax(float x0, float x1, float x2, float& min, float& max) {
    min = max = x0;
    if (x1 < min) min = x1; if (x1 > max) max = x1;
    if (x2 < min) min = x2; if (x2 > max) max = x2;
}

static inline bool planeBoxOverlap(const glm::vec3& normal, const glm::vec3& vert, const glm::vec3& maxbox) {
    glm::vec3 vmin, vmax;
    for (int q = 0; q < 3; q++) {
        float v = vert[q];
        if (normal[q] > 0.0f) {
            vmin[q] = -maxbox[q] - v;
            vmax[q] =  maxbox[q] - v;
        } else {
            vmin[q] =  maxbox[q] - v;
            vmax[q] = -maxbox[q] - v;
        }
    }
    if (glm::dot(normal, vmin) > 0.0f) return false;
    if (glm::dot(normal, vmax) >= 0.0f) return true;
    return false;
}

#define AXISTEST_X01(a, b, fa, fb) \
    p0 = a*v0.y - b*v0.z; \
    p2 = a*v2.y - b*v2.z; \
    if (p0 < p2) { min = p0; max = p2; } else { min = p2; max = p0; } \
    rad = fa*boxhalfsize.y + fb*boxhalfsize.z; \
    if (min > rad || max < -rad) return false;

#define AXISTEST_X2(a, b, fa, fb) \
    p0 = a*v0.y - b*v0.z; \
    p1 = a*v1.y - b*v1.z; \
    if (p0 < p1) { min = p0; max = p1; } else { min = p1; max = p0; } \
    rad = fa*boxhalfsize.y + fb*boxhalfsize.z; \
    if (min > rad || max < -rad) return false;

#define AXISTEST_Y02(a, b, fa, fb) \
    p0 = -a*v0.x + b*v0.z; \
    p2 = -a*v2.x + b*v2.z; \
    if (p0 < p2) { min = p0; max = p2; } else { min = p2; max = p0; } \
    rad = fa*boxhalfsize.x + fb*boxhalfsize.z; \
    if (min > rad || max < -rad) return false;

#define AXISTEST_Y1(a, b, fa, fb) \
    p0 = -a*v0.x + b*v0.z; \
    p1 = -a*v1.x + b*v1.z; \
    if (p0 < p1) { min = p0; max = p1; } else { min = p1; max = p0; } \
    rad = fa*boxhalfsize.x + fb*boxhalfsize.z; \
    if (min > rad || max < -rad) return false;

#define AXISTEST_Z12(a, b, fa, fb) \
    p1 = a*v1.x - b*v1.y; \
    p2 = a*v2.x - b*v2.y; \
    if (p2 < p1) { min = p2; max = p1; } else { min = p1; max = p2; } \
    rad = fa*boxhalfsize.x + fb*boxhalfsize.y; \
    if (min > rad || max < -rad) return false;

#define AXISTEST_Z0(a, b, fa, fb) \
    p0 = a*v0.x - b*v0.y; \
    p1 = a*v1.x - b*v1.y; \
    if (p0 < p1) { min = p0; max = p1; } else { min = p1; max = p0; } \
    rad = fa*boxhalfsize.x + fb*boxhalfsize.y; \
    if (min > rad || max < -rad) return false;

static bool triBoxOverlap(const glm::vec3& boxcenter, const glm::vec3& boxhalfsize, glm::vec3 triverts[3]) {
    // Move everything so boxcenter is in (0,0,0)
    glm::vec3 v0 = triverts[0] - boxcenter;
    glm::vec3 v1 = triverts[1] - boxcenter;
    glm::vec3 v2 = triverts[2] - boxcenter;

    // Compute edges
    glm::vec3 e0 = v1 - v0;
    glm::vec3 e1 = v2 - v1;
    glm::vec3 e2 = v0 - v2;

    float min, max, p0, p1, p2, rad;
    float fex = std::fabs(e0.x);
    float fey = std::fabs(e0.y);
    float fez = std::fabs(e0.z);
    AXISTEST_X01(e0.z, e0.y, fez, fey);
    AXISTEST_Y02(e0.z, e0.x, fez, fex);
    AXISTEST_Z12(e0.y, e0.x, fey, fex);

    fex = std::fabs(e1.x);
    fey = std::fabs(e1.y);
    fez = std::fabs(e1.z);
    AXISTEST_X01(e1.z, e1.y, fez, fey);
    AXISTEST_Y02(e1.z, e1.x, fez, fex);
    AXISTEST_Z0(e1.y, e1.x, fey, fex);

    fex = std::fabs(e2.x);
    fey = std::fabs(e2.y);
    fez = std::fabs(e2.z);
    AXISTEST_X2(e2.z, e2.y, fez, fey);
    AXISTEST_Y1(e2.z, e2.x, fez, fex);
    AXISTEST_Z12(e2.y, e2.x, fey, fex);

    // Test AABB overlap in the {x,y,z}-directions
    findMinMax(v0.x, v1.x, v2.x, min, max);
    if (min > boxhalfsize.x || max < -boxhalfsize.x) return false;
    findMinMax(v0.y, v1.y, v2.y, min, max);
    if (min > boxhalfsize.y || max < -boxhalfsize.y) return false;
    findMinMax(v0.z, v1.z, v2.z, min, max);
    if (min > boxhalfsize.z || max < -boxhalfsize.z) return false;

    // Test if the box intersects the plane of the triangle
    glm::vec3 normal = glm::cross(e0, e1);
    if (!planeBoxOverlap(normal, v0, boxhalfsize)) return false;

    return true;
}

#undef AXISTEST_X01
#undef AXISTEST_X2
#undef AXISTEST_Y02
#undef AXISTEST_Y1
#undef AXISTEST_Z12
#undef AXISTEST_Z0

// ------------------------------
// VoxelModel serialization
// ------------------------------

VoxelModel VoxelModel::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open VXM: " + path);

    char magic[4] = {};
    in.read(magic, 4);
    if (std::strncmp(magic, "VXM1", 4) != 0) throw std::runtime_error("Bad VXM magic: " + path);

    uint32_t version = 0;
    readPod(in, version);
    if (version != 1u) throw std::runtime_error("Unsupported VXM version: " + std::to_string(version));

    VoxelModel m;
    uint32_t dx, dy, dz;
    readPod(in, dx); readPod(in, dy); readPod(in, dz);
    m.dims = {dx, dy, dz};
    int32_t px = 0, py = 0, pz = 0;
    readPod(in, px);
    readPod(in, py);
    readPod(in, pz);
    m.pivot = { (int)px, (int)py, (int)pz };
    uint32_t brickCount = 0;
    readPod(in, brickCount);
    m.bricks.reserve(brickCount);

    for (uint32_t bi = 0; bi < brickCount; ++bi) {
        VoxelModel::Brick b;
        uint16_t bx, by, bz;
        readPod(in, bx); readPod(in, by); readPod(in, bz);
        b.b = {bx, by, bz};
        readPod(in, b.encoding);
        readPod(in, b.mat);
        uint16_t reserved;
        readPod(in, reserved);
        if (b.encoding == 0) {
            // solid
        } else if (b.encoding == 1) {
            in.read(reinterpret_cast<char*>(b.occ.data()), (std::streamsize)b.occ.size());
            if (!in) throw std::runtime_error("Bad VXM brick occ");
            uint32_t matCount = 0;
            readPod(in, matCount);
            b.mats.resize(matCount);
            if (matCount) {
                in.read(reinterpret_cast<char*>(b.mats.data()), matCount);
                if (!in) throw std::runtime_error("Bad VXM brick mats");
            }
        } else {
            throw std::runtime_error("Bad VXM encoding type");
        }
        m.bricks.push_back(std::move(b));
    }

    return m;
}

void VoxelModel::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Failed to write VXM: " + path);

    const char magic[4] = {'V','X','M','1'};
    out.write(magic, 4);
    const uint32_t version = 1;
    writePod(out, version);
    writePod(out, (uint32_t)dims.x);
    writePod(out, (uint32_t)dims.y);
    writePod(out, (uint32_t)dims.z);
    writePod(out, (int32_t)pivot.x);
    writePod(out, (int32_t)pivot.y);
    writePod(out, (int32_t)pivot.z);
    writePod(out, (uint32_t)bricks.size());

    for (const auto& b : bricks) {
        writePod(out, (uint16_t)b.b.x);
        writePod(out, (uint16_t)b.b.y);
        writePod(out, (uint16_t)b.b.z);
        writePod(out, (uint8_t)b.encoding);
        writePod(out, (uint8_t)b.mat);
        writePod(out, (uint16_t)0);
        if (b.encoding == 1) {
            out.write(reinterpret_cast<const char*>(b.occ.data()), (std::streamsize)b.occ.size());
            writePod(out, (uint32_t)b.mats.size());
            if (!b.mats.empty()) {
                out.write(reinterpret_cast<const char*>(b.mats.data()), (std::streamsize)b.mats.size());
            }
        }
    }
}


static inline bool testOccBit(const std::array<uint8_t, 64>& occ, int bit) {
    return (occ[(size_t)bit >> 3] >> (bit & 7)) & 1;
}

void VoxelModel::stampInto(VoxelWorld& w,
                           int worldOffX, int worldOffY, int worldOffZ,
                           const glm::ivec3& placeWorld,
                           bool overwrite) const {
    if (w.mat.empty() || bricks.empty()) return;

    const int N = w.N;
    const glm::ivec3 modelMinWorld = placeWorld - pivot;
    const glm::ivec3 chunkMinWorld{worldOffX, worldOffY, worldOffZ};
    const glm::ivec3 chunkMaxWorld{worldOffX + N, worldOffY + N, worldOffZ + N};

    // Fast reject: if model AABB doesn't overlap chunk AABB.
    const glm::ivec3 modelMaxWorld = modelMinWorld + glm::ivec3((int)dims.x, (int)dims.y, (int)dims.z);
    if (modelMaxWorld.x <= chunkMinWorld.x || modelMinWorld.x >= chunkMaxWorld.x) return;
    if (modelMaxWorld.y <= chunkMinWorld.y || modelMinWorld.y >= chunkMaxWorld.y) return;
    if (modelMaxWorld.z <= chunkMinWorld.z || modelMinWorld.z >= chunkMaxWorld.z) return;

    for (const auto& br : bricks) {
        const glm::ivec3 brickBaseModel((int)br.b.x * BRICK_SIZE,
                                       (int)br.b.y * BRICK_SIZE,
                                       (int)br.b.z * BRICK_SIZE);
        const glm::ivec3 brickBaseWorld = modelMinWorld + brickBaseModel;

        // Brick AABB overlap check.
        const glm::ivec3 brickMaxWorld = brickBaseWorld + glm::ivec3(BRICK_SIZE);
        if (brickMaxWorld.x <= chunkMinWorld.x || brickBaseWorld.x >= chunkMaxWorld.x) continue;
        if (brickMaxWorld.y <= chunkMinWorld.y || brickBaseWorld.y >= chunkMaxWorld.y) continue;
        if (brickMaxWorld.z <= chunkMinWorld.z || brickBaseWorld.z >= chunkMaxWorld.z) continue;

        if (br.encoding == 0) {
            const uint8_t m = br.mat;
            if (m == 0) continue;

            // Clip to chunk bounds.
            const int x0 = std::max(0, brickBaseWorld.x - worldOffX);
            const int y0 = std::max(0, brickBaseWorld.y - worldOffY);
            const int z0 = std::max(0, brickBaseWorld.z - worldOffZ);
            const int x1 = std::min(N, brickBaseWorld.x + BRICK_SIZE - worldOffX);
            const int y1 = std::min(N, brickBaseWorld.y + BRICK_SIZE - worldOffY);
            const int z1 = std::min(N, brickBaseWorld.z + BRICK_SIZE - worldOffZ);

            for (int z = z0; z < z1; ++z) {
                for (int y = y0; y < y1; ++y) {
                    size_t base = (size_t)(z * N + y) * N + x0;
                    if (overwrite) {
                        std::memset(&w.mat[base], m, (size_t)(x1 - x0));
                    } else {
                        for (int x = x0; x < x1; ++x) {
                            uint8_t& dst = w.mat[(size_t)(z * N + y) * N + x];
                            if (dst == 0) dst = m;
                        }
                    }
                }
            }
        } else {
            // Sparse decode.
            size_t mi = 0;
            for (int bit = 0; bit < BRICK_VOXELS; ++bit) {
                if (!testOccBit(br.occ, bit)) continue;
                if (mi >= br.mats.size()) break;
                const uint8_t m = br.mats[mi++];
                if (m == 0) continue;

                const int lx = (bit & 7);
                const int ly = (bit >> 3) & 7;
                const int lz = (bit >> 6);

                const int wx = brickBaseWorld.x + lx;
                const int wy = brickBaseWorld.y + ly;
                const int wz = brickBaseWorld.z + lz;

                const int cx = wx - worldOffX;
                const int cy = wy - worldOffY;
                const int cz = wz - worldOffZ;
                if ((unsigned)cx >= (unsigned)N || (unsigned)cy >= (unsigned)N || (unsigned)cz >= (unsigned)N) continue;

                uint8_t& dst = w.mat[(size_t)(cz * N + cy) * N + cx];
                if (overwrite || dst == 0) dst = m;
            }
        }
    }
}

int StructureSpawner::findModelIndex(const std::string& name) const {
    for (int i = 0; i < (int)models.size(); ++i) {
        if (models[i].name == name) return i;
    }
    return -1;
}

int StructureSpawner::loadModel(const std::string& name, const std::string& vxmPath) {
    NamedModel nm;
    nm.name = name;
    nm.model = VoxelModel::load(vxmPath);
    models.push_back(std::move(nm));
    return (int)models.size() - 1;
}

int StructureSpawner::tryLoadModel(const std::string& name, const std::string& vxmPath) noexcept {
    try {
        std::ifstream f(vxmPath, std::ios::binary);
        if (!f) return -1;
        f.close();
        return loadModel(name, vxmPath);
    } catch (...) {
        return -1;
    }
}

void StructureSpawner::addRule(const std::string& modelName, const VoxelSpawnRule& rule) {
    VoxelSpawnRule r = rule;
    r.modelIndex = findModelIndex(modelName);
    if (r.modelIndex < 0) throw std::runtime_error("Unknown voxel model: " + modelName);
    rules.push_back(r);
}

static inline int terrainHeightAt(int worldX, int worldZ, int seed, int lodLevel) {
    const int baseHeight = 64;
    const int heightAmp = 200;
    const float freq = 1.0f / 512.0f;
    const int heightOctaves = (lodLevel <= 0) ? 6 : (lodLevel == 1) ? 5 : (lodLevel == 2) ? 4 : 3;
    const float h = float(baseHeight) + fbm2(float(worldX) * freq, float(worldZ) * freq, seed, heightOctaves) * float(heightAmp);
    return (int)std::floor(h);
}

void StructureSpawner::applyToChunk(VoxelWorld& w,
                                   int worldOffX, int worldOffY, int worldOffZ,
                                   int seed,
                                   int lodLevel) const {
    if (models.empty() || rules.empty()) return;

    const int N = w.N;
    const glm::ivec3 chunkMin{worldOffX, worldOffY, worldOffZ};
    const glm::ivec3 chunkMax{worldOffX + N, worldOffY + N, worldOffZ + N};

    for (const auto& rule : rules) {
        if (rule.modelIndex < 0 || rule.modelIndex >= (int)models.size()) continue;
        const VoxelModel& model = models[rule.modelIndex].model;
        if (model.empty()) continue;

        const int cell = std::max(8, rule.cellSize);
        const glm::ivec3 modelDims((int)model.dims.x, (int)model.dims.y, (int)model.dims.z);

        // Expand search area so instances whose AABB intersects this chunk are considered.
        const int minX = chunkMin.x - modelDims.x;
        const int maxX = chunkMax.x + modelDims.x;
        const int minZ = chunkMin.z - modelDims.z;
        const int maxZ = chunkMax.z + modelDims.z;

        const int cellMinX = (int)std::floor((double)minX / (double)cell);
        const int cellMaxX = (int)std::floor((double)maxX / (double)cell);
        const int cellMinZ = (int)std::floor((double)minZ / (double)cell);
        const int cellMaxZ = (int)std::floor((double)maxZ / (double)cell);

        for (int cz = cellMinZ; cz <= cellMaxZ; ++cz) {
            for (int cx = cellMinX; cx <= cellMaxX; ++cx) {
                const uint32_t h = hashCoord(cx, seed, cz);
                const float r = float(h & 0x00FFFFFFu) / float(0x01000000u);
                if (r >= rule.probability) continue;

                const int spawnX = cx * cell + cell / 2;
                const int spawnZ = cz * cell + cell / 2;
                int spawnY = rule.followTerrain ? (terrainHeightAt(spawnX, spawnZ, seed, lodLevel) + rule.yOffset) : rule.yOffset;
                if (spawnY < rule.minY || spawnY > rule.maxY) continue;

                const glm::ivec3 placeWorld{spawnX, spawnY, spawnZ};

                // Quick AABB overlap test (stampInto repeats this but we avoid a bunch of calls).
                const glm::ivec3 modelMin = placeWorld - model.pivot;
                const glm::ivec3 modelMax = modelMin + modelDims;
                if (modelMax.x <= chunkMin.x || modelMin.x >= chunkMax.x) continue;
                if (modelMax.y <= chunkMin.y || modelMin.y >= chunkMax.y) continue;
                if (modelMax.z <= chunkMin.z || modelMin.z >= chunkMax.z) continue;

                model.stampInto(w, worldOffX, worldOffY, worldOffZ, placeWorld, rule.overwrite);
            }
        }
    }
}


static inline size_t idx3(int x, int y, int z, int dx, int dy) {
    return (size_t)(z * dy + y) * dx + x;
}

void voxelizeObjToVxm(const VoxelizeArgs& args) {
    ObjMesh mesh = loadObjMesh(args.inputObj);

    // Mesh AABB
    glm::vec3 mn( std::numeric_limits<float>::infinity());
    glm::vec3 mx(-std::numeric_limits<float>::infinity());
    for (auto& p : mesh.positions) {
        mn = glm::min(mn, p);
        mx = glm::max(mx, p);
    }
    glm::vec3 ext = mx - mn;
    float maxExt = std::max(ext.x, std::max(ext.y, ext.z));
    if (maxExt <= 0.0f) throw std::runtime_error("OBJ has degenerate bounds");

    const int margin = 2;
    const int res = std::max(8, args.resolution);
    const float scale = float(res - 2 * margin - 1) / maxExt;

    auto mapP = [&](const glm::vec3& p) {
        return (p - mn) * scale + glm::vec3((float)margin);
    };

    // Compute dims (pre-pad), then pad to BRICK_SIZE.
    glm::vec3 mappedExt = ext * scale + glm::vec3((float)(2 * margin + 1));
    int dx = (int)std::ceil(mappedExt.x);
    int dy = (int)std::ceil(mappedExt.y);
    int dz = (int)std::ceil(mappedExt.z);

    auto pad8 = [](int v) { return (v + (BRICK_SIZE - 1)) & ~(BRICK_SIZE - 1); };
    dx = std::max(BRICK_SIZE, pad8(dx));
    dy = std::max(BRICK_SIZE, pad8(dy));
    dz = std::max(BRICK_SIZE, pad8(dz));

    std::vector<uint8_t> vox((size_t)dx * dy * dz, 0u);

    // Voxelize triangle surfaces.
    const glm::vec3 half(0.5f);
    for (const auto& tri : mesh.triangles) {
        glm::vec3 tv[3] = {
            mapP(mesh.positions[tri.x]),
            mapP(mesh.positions[tri.y]),
            mapP(mesh.positions[tri.z])
        };

        glm::vec3 tmin = glm::min(tv[0], glm::min(tv[1], tv[2]));
        glm::vec3 tmax = glm::max(tv[0], glm::max(tv[1], tv[2]));

        int x0 = (int)std::floor(tmin.x - 0.5f);
        int y0 = (int)std::floor(tmin.y - 0.5f);
        int z0 = (int)std::floor(tmin.z - 0.5f);
        int x1 = (int)std::ceil (tmax.x + 0.5f);
        int y1 = (int)std::ceil (tmax.y + 0.5f);
        int z1 = (int)std::ceil (tmax.z + 0.5f);
        x0 = std::clamp(x0, 0, dx - 1);
        y0 = std::clamp(y0, 0, dy - 1);
        z0 = std::clamp(z0, 0, dz - 1);
        x1 = std::clamp(x1, 0, dx - 1);
        y1 = std::clamp(y1, 0, dy - 1);
        z1 = std::clamp(z1, 0, dz - 1);

        for (int z = z0; z <= z1; ++z) {
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    glm::vec3 c(float(x) + 0.5f, float(y) + 0.5f, float(z) + 0.5f);
                    glm::vec3 triLocal[3] = {tv[0], tv[1], tv[2]};
                    if (triBoxOverlap(c, half, triLocal)) {
                        vox[idx3(x, y, z, dx, dy)] = args.material;
                    }
                }
            }
        }
    }

    if (args.fillInterior) {
        // Flood fill outside air, then fill remaining air as interior.
        std::vector<uint8_t> vis((size_t)dx * dy * dz, 0u);
        std::deque<glm::ivec3> q;

        auto pushIfAir = [&](int x, int y, int z) {
            if ((unsigned)x >= (unsigned)dx || (unsigned)y >= (unsigned)dy || (unsigned)z >= (unsigned)dz) return;
            size_t id = idx3(x, y, z, dx, dy);
            if (vis[id]) return;
            if (vox[id] != 0) return;
            vis[id] = 1;
            q.push_back({x, y, z});
        };

        // Seed boundary.
        for (int z = 0; z < dz; ++z) {
            for (int y = 0; y < dy; ++y) {
                pushIfAir(0, y, z);
                pushIfAir(dx - 1, y, z);
            }
        }
        for (int z = 0; z < dz; ++z) {
            for (int x = 0; x < dx; ++x) {
                pushIfAir(x, 0, z);
                pushIfAir(x, dy - 1, z);
            }
        }
        for (int y = 0; y < dy; ++y) {
            for (int x = 0; x < dx; ++x) {
                pushIfAir(x, y, 0);
                pushIfAir(x, y, dz - 1);
            }
        }

        const int dirs[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
        while (!q.empty()) {
            glm::ivec3 p = q.front();
            q.pop_front();
            for (auto& d : dirs) {
                pushIfAir(p.x + d[0], p.y + d[1], p.z + d[2]);
            }
        }

        for (int z = 0; z < dz; ++z) {
            for (int y = 0; y < dy; ++y) {
                for (int x = 0; x < dx; ++x) {
                    size_t id = idx3(x, y, z, dx, dy);
                    if (vox[id] == 0 && !vis[id]) {
                        vox[id] = args.material;
                    }
                }
            }
        }
    }

    // Compute pivot (bottom center-ish).
    int minY = dy, minX = dx, minZ = dz;
    int maxX = 0, maxZ = 0;
    bool any = false;
    for (int z = 0; z < dz; ++z) {
        for (int y = 0; y < dy; ++y) {
            for (int x = 0; x < dx; ++x) {
                if (vox[idx3(x, y, z, dx, dy)] == 0) continue;
                any = true;
                minY = std::min(minY, y);
                minX = std::min(minX, x);
                minZ = std::min(minZ, z);
                maxX = std::max(maxX, x);
                maxZ = std::max(maxZ, z);
            }
        }
    }
    if (!any) throw std::runtime_error("Voxelization produced no voxels.");

    const int pivotX = (minX + maxX) / 2;
    const int pivotZ = (minZ + maxZ) / 2;
    const int pivotY = minY;

    VoxelModel model;
    model.dims = {(uint32_t)dx, (uint32_t)dy, (uint32_t)dz};
    model.pivot = {pivotX, pivotY, pivotZ};

    const int bpx = dx / BRICK_SIZE;
    const int bpy = dy / BRICK_SIZE;
    const int bpz = dz / BRICK_SIZE;
    std::array<uint8_t, BRICK_VOXELS> brick{};

    for (int bz = 0; bz < bpz; ++bz) {
        for (int by = 0; by < bpy; ++by) {
            for (int bx = 0; bx < bpx; ++bx) {
                // Copy brick and detect empty/solid.
                uint8_t first = 0;
                bool anyVoxel = false;
                bool allSame = true;
                bool allFilled = true;

                int di = 0;
                for (int lz = 0; lz < BRICK_SIZE; ++lz) {
                    for (int ly = 0; ly < BRICK_SIZE; ++ly) {
                        for (int lx = 0; lx < BRICK_SIZE; ++lx) {
                            int x = bx * BRICK_SIZE + lx;
                            int y = by * BRICK_SIZE + ly;
                            int z = bz * BRICK_SIZE + lz;

                            uint8_t v = vox[idx3(x, y, z, dx, dy)];
                            brick[di++] = v;

                            if (v == 0) {
                                allFilled = false;
                                continue;
                            }

                            if (!anyVoxel) { first = v; anyVoxel = true; }
                            if (v != first) allSame = false;
                        }
                    }
                }

                if (!anyVoxel) continue;

                VoxelModel::Brick br;
                br.b = { (uint16_t)bx, (uint16_t)by, (uint16_t)bz };

                if (allFilled && allSame) {
                    // Truly solid brick (every voxel filled)
                    br.encoding = 0;
                    br.mat = first;
                }
                else {
                    // Sparse brick (even if allSame but not allFilled!)
                    br.encoding = 1;
                    br.mat = 0;
                    br.occ.fill(0);
                    br.mats.clear();
                    br.mats.reserve(BRICK_VOXELS);

                    for (int bit = 0; bit < BRICK_VOXELS; ++bit) {
                        uint8_t v = brick[bit];
                        if (v == 0) continue;
                        br.occ[(size_t)bit >> 3] |= (uint8_t)(1u << (bit & 7));
                        br.mats.push_back(v);
                    }
                }

                model.bricks.push_back(std::move(br));

            }
        }
    }

    model.save(args.outputVxm);
}
