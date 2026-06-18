#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

struct FrameRecord {
    int index;
    double timestamp_sec;
    std::string output_path;
};

/**
 * Extracts and preprocesses frames from a video file.
 *
 * Preprocessing pipeline:
 *   1. Gaussian blur        — noise reduction
 *   2. CLAHE on L* channel  — contrast / color normalization
 *
 * Frames are written as JPEG files to the specified output directory.
 * A FrameRecord is returned for each saved frame.
 */
class FrameExtractor {
public:
    FrameExtractor(const std::string& video_path, int target_fps = -1);

    std::vector<FrameRecord> extract(const std::string& output_dir);

private:
    std::string video_path_;
    int target_fps_;

    cv::Mat preprocess(const cv::Mat& frame) const;
    cv::Mat reduce_noise(const cv::Mat& frame) const;
    cv::Mat adjust_colors(const cv::Mat& frame) const;
};