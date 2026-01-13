#include "App.h"
#include "VoxelModel.h"

#include <iostream>

static void printUsage(const char* exe) {
    std::cerr << "Usage:\n"
              << "  " << exe << "                # run the game\n"
              << "  " << exe << " --voxelize <in.obj> <out.vxm> [--res N] [--mat M] [--hollow|--solid]\n";
}

int main(int argc, char** argv) {
    try {
        // convert an OBJ mesh to a pre-voxelized .vxm asset.
        if (argc >= 2 && std::string(argv[1]) == "--voxelize") {
            if (argc < 4) {
                printUsage(argv[0]);
                return 2;
            }

            VoxelizeArgs args;
            args.inputObj = argv[2];
            args.outputVxm = argv[3];

            for (int i = 4; i < argc; ++i) {
                const std::string a = argv[i];
                if (a == "--res" && i + 1 < argc) {
                    args.resolution = std::max(8, std::atoi(argv[++i]));
                } else if (a == "--mat" && i + 1 < argc) {
                    args.material = (uint8_t)std::clamp(std::atoi(argv[++i]), 1, 255);
                } else if (a == "--hollow") {
                    args.fillInterior = false;
                } else if (a == "--solid") {
                    args.fillInterior = true;
                } else {
                    std::cerr << "Unknown arg: " << a << "\n";
                    printUsage(argv[0]);
                    return 2;
                }
            }

            voxelizeObjToVxm(args);
            std::cout << "Wrote voxel model: " << args.outputVxm << "\n";
            return 0;
        }

        // Normal runtime.
        App app;
        app.run();
    } catch (const std::exception& e) {
        std::cerr << "Fatal: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
