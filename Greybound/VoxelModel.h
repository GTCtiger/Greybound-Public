#pragma once
#include "Common.h"
#include "Brickmap.h"
#include "Utils.h"

// Pre-voxelized model asset, stored brick-wise in a compact binary format.
struct VoxelModel {
    struct Brick {
        glm::u16vec3 b;       // brick coordinate in model space
        uint8_t encoding = 0; // 0=solid,1=sparse
        uint8_t mat = 0;      // for solid
        std::array<uint8_t, 64> occ{};
        std::vector<uint8_t> mats;
    };

    glm::uvec3 dims{0, 0, 0};
    glm::ivec3 pivot{0, 0, 0};
    std::vector<Brick> bricks; // only non-empty bricks

    bool empty() const { return bricks.empty(); }

    // Writes voxels into a chunk-local VoxelWorld.
    // worldOff* are the world-space voxel coordinate of (0,0,0) in 'w'.
    // placeWorld is the world-space voxel coordinate where 'pivot' should land.
    // If overwrite==false, only writes into empty (mat==0) voxels.
    void stampInto(VoxelWorld& w,
                   int worldOffX, int worldOffY, int worldOffZ,
                   const glm::ivec3& placeWorld,
                   bool overwrite = true) const;

    static VoxelModel load(const std::string& path);
    void save(const std::string& path) const;
};

// Procedural placement rules for voxel models (deterministic from world seed).
struct VoxelSpawnRule {
    int modelIndex = -1;

    int cellSize = 64;
    float probability = 0.05f;

    int minY = -1000000;
    int maxY = 1000000;

    bool followTerrain = true;
    int yOffset = 1;


    bool overwrite = true;
};

class StructureSpawner {
public:
    // Load a .vxm and store it under a friendly name. Throws on failure.
    int loadModel(const std::string& name, const std::string& vxmPath);

    int tryLoadModel(const std::string& name, const std::string& vxmPath) noexcept;

    void addRule(const std::string& modelName, const VoxelSpawnRule& rule);

    void applyToChunk(VoxelWorld& w,
                      int worldOffX, int worldOffY, int worldOffZ,
                      int seed,
                      int lodLevel) const;

    bool hasContent() const { return !models.empty() && !rules.empty(); }

private:
    struct NamedModel { std::string name; VoxelModel model; };
    std::vector<NamedModel> models;
    std::vector<VoxelSpawnRule> rules;

    int findModelIndex(const std::string& name) const;
};

struct VoxelizeArgs {
    std::string inputObj;
    std::string outputVxm;
    int resolution = 128;    
    uint8_t material = 3;   
    bool fillInterior = true; 
};

void voxelizeObjToVxm(const VoxelizeArgs& args);
