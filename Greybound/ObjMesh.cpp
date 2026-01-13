#include "ObjMesh.h"

#include <sstream>

static inline bool isSpace(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static int parseObjIndex(const std::string& token, int vCount) {
    size_t slash = token.find('/');
    std::string vStr = (slash == std::string::npos) ? token : token.substr(0, slash);
    if (vStr.empty()) throw std::runtime_error("OBJ: invalid face index token: " + token);

    int idx = std::atoi(vStr.c_str());
    if (idx == 0) throw std::runtime_error("OBJ: invalid face index token: " + token);

    if (idx > 0) idx = idx - 1;
    else idx = vCount + idx;

    if (idx < 0 || idx >= vCount) throw std::runtime_error("OBJ: face index out of range");
    return idx;
}

ObjMesh loadObjMesh(const std::string& path) {
    ObjMesh mesh;
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Failed to open OBJ: " + path);

    std::string line;
    mesh.positions.reserve(1024);
    mesh.triangles.reserve(2048);

    while (std::getline(f, line)) {
        size_t p = 0;
        while (p < line.size() && isSpace(line[p])) ++p;
        if (p >= line.size() || line[p] == '#') continue;

        if (line.compare(p, 2, "v ") == 0) {
            std::istringstream iss(line.substr(p + 2));
            float x = 0, y = 0, z = 0;
            iss >> x >> y >> z;
            mesh.positions.push_back({x, y, z});
        } else if (line.compare(p, 2, "f ") == 0) {
            if (mesh.positions.empty()) continue;
            std::istringstream iss(line.substr(p + 2));
            std::vector<int> idx;
            std::string tok;
            while (iss >> tok) {
                idx.push_back(parseObjIndex(tok, (int)mesh.positions.size()));
            }
            if (idx.size() < 3) continue;
            // Triangulate fan: (0, i, i+1)
            for (size_t i = 1; i + 1 < idx.size(); ++i) {
                mesh.triangles.push_back(glm::uvec3((uint32_t)idx[0], (uint32_t)idx[i], (uint32_t)idx[i + 1]));
            }
        }
    }

    if (mesh.positions.empty() || mesh.triangles.empty()) {
        throw std::runtime_error("OBJ has no geometry: " + path);
    }
    return mesh;
}
