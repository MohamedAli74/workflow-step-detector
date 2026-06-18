#include "frame_extractor.h"

#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;

FrameExtractor::FrameExtractor(const std::string& video_path, int target_fps)
    : video_path_(video_path), target_fps_(target_fps) {}

std::vector<FrameRecord> FrameExtractor::extract(const std::string& output_dir) {
    cv::VideoCapture cap(video_path_);
    if (!cap.isOpened()) {
        throw std::runtime_error("Cannot open video: " + video_path_);
    }

    const double native_fps = cap.get(cv::CAP_PROP_FPS);
    const int step = (target_fps_ > 0)
        ? std::max(1, static_cast<int>(native_fps / target_fps_))
        : 1;

    fs::create_directories(output_dir);

    std::vector<FrameRecord> records;
    cv::Mat frame;
    int idx = 0;

    while (cap.read(frame)) {
        if (idx % step == 0) {
            cv::Mat processed = preprocess(frame);
            std::string filename = output_dir + "/frame_" + std::to_string(idx) + ".jpg";
            cv::imwrite(filename, processed, {cv::IMWRITE_JPEG_QUALITY, 95});
            records.push_back({idx, idx / native_fps, filename});
        }
        ++idx;
    }

    return records;
}

cv::Mat FrameExtractor::preprocess(const cv::Mat& frame) const {
    return adjust_colors(reduce_noise(frame));
}

cv::Mat FrameExtractor::reduce_noise(const cv::Mat& frame) const {
    cv::Mat out;
    cv::GaussianBlur(frame, out, cv::Size(5, 5), 0);
    return out;
}

cv::Mat FrameExtractor::adjust_colors(const cv::Mat& frame) const {
    cv::Mat lab;
    cv::cvtColor(frame, lab, cv::COLOR_BGR2Lab);

    std::vector<cv::Mat> channels;
    cv::split(lab, channels);

    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
    clahe->apply(channels[0], channels[0]);

    cv::merge(channels, lab);

    cv::Mat result;
    cv::cvtColor(lab, result, cv::COLOR_Lab2BGR);
    return result;
}