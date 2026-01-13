#pragma once
#include "Common.h"

// OBJ loader

struct ObjMesh {
    std::vector<glm::vec3> positions;
    std::vector<glm::uvec3> triangles; // indices into positions
};

ObjMesh loadObjMesh(const std::string& path);
