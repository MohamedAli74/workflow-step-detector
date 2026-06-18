#include "frame_extractor.h"

#include <iostream>
#include <stdexcept>
#include <string>

static void print_usage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0 << " <video_path> <output_dir> [target_fps]\n\n"
        << "  video_path   Input video file.\n"
        << "  output_dir   Directory for extracted JPEG frames.\n"
        << "  target_fps   Optional: frames per second to keep (default: native FPS).\n";
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        print_usage(argv[0]);
        return 1;
    }

    const std::string video_path = argv[1];
    const std::string output_dir = argv[2];
    const int target_fps = (argc >= 4) ? std::stoi(argv[3]) : -1;

    try {
        FrameExtractor extractor(video_path, target_fps);
        const auto records = extractor.extract(output_dir);
        std::cout << "Extracted " << records.size() << " frames -> " << output_dir << "\n";
        for (const auto& r : records) {
            std::cout << r.index << "\t" << r.timestamp_sec << "s\t" << r.output_path << "\n";
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}