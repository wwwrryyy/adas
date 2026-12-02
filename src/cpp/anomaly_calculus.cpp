#include "anomaly_calculus.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {

cv::Mat toUnitGrayscaleFloat(const cv::Mat& frame) {
    if (frame.dims != 2) {
        throw std::invalid_argument("AnomalyCalculus expects 2D matrices");
    }

    const int depth = frame.depth();
    if (depth != CV_8U && depth != CV_16U && depth != CV_32F) {
        throw std::invalid_argument("AnomalyCalculus supports only CV_8U, CV_16U, or CV_32F inputs");
    }

    const int ch = frame.channels();
    if (ch != 1 && ch != 3 && ch != 4) {
        throw std::invalid_argument("AnomalyCalculus supports only 1, 3, or 4 channel frames");
    }

    if (depth == CV_32F && !cv::checkRange(frame, true, nullptr)) {
        throw std::invalid_argument("AnomalyCalculus input contains NaN or Inf");
    }

    cv::Mat gray;
    if (ch == 3) {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    } else if (ch == 4) {
        cv::cvtColor(frame, gray, cv::COLOR_BGRA2GRAY);
    } else {
        gray = frame;
    }

    if (depth == CV_32F) {
        return gray;
    }
    if (depth == CV_8U) {
        cv::Mat out;
        gray.convertTo(out, CV_32FC1, 1.0 / 255.0);
        return out;
    }
    cv::Mat out;
    gray.convertTo(out, CV_32FC1, 1.0 / 65535.0);
    return out;
}

void validateMseMatrix(const cv::Mat& mse_matrix) {
    if (mse_matrix.dims != 2 || mse_matrix.type() != CV_32FC1) {
        throw std::invalid_argument("Expected single-channel 2D CV_32FC1 MSE matrix");
    }
    if (!cv::checkRange(mse_matrix, true, nullptr)) {
        throw std::invalid_argument("MSE matrix contains NaN or Inf");
    }
}

}  // namespace

AnomalyCalculus::AnomalyCalculus(float mse_threshold, float gaussian_sigma)
    : mse_threshold_(mse_threshold), gaussian_sigma_(gaussian_sigma) {
    if (!std::isfinite(mse_threshold_) || mse_threshold_ < 0.0f) {
        throw std::invalid_argument("mse_threshold must be finite and non-negative");
    }
    if (!std::isfinite(gaussian_sigma_) || gaussian_sigma_ < 0.0f) {
        throw std::invalid_argument("gaussian_sigma must be finite and non-negative");
    }
}

void AnomalyCalculus::setThreshold(float th) {
    if (!std::isfinite(th) || th < 0.0f) {
        throw std::invalid_argument("mse_threshold must be finite and non-negative");
    }
    mse_threshold_ = th;
}

float AnomalyCalculus::computePixelwiseMSE(
    const cv::Mat& raw_frame,
    const cv::Mat& recon_frame,
    cv::Mat& heatmap_out
) const {
    if (raw_frame.empty() || recon_frame.empty()) {
        heatmap_out.release();
        return 0.0f;
    }

    const cv::Mat raw_gray = toUnitGrayscaleFloat(raw_frame);
    cv::Mat recon_gray = toUnitGrayscaleFloat(recon_frame);

    if (raw_gray.size() != recon_gray.size()) {
        cv::Mat resized;
        cv::resize(recon_gray, resized, raw_gray.size(), 0, 0, cv::INTER_LINEAR);
        recon_gray = resized;
    }

    cv::Mat diff;
    cv::subtract(raw_gray, recon_gray, diff);
    cv::multiply(diff, diff, heatmap_out);

    if (gaussian_sigma_ > 0.0f) {
        cv::GaussianBlur(heatmap_out, heatmap_out, cv::Size(5, 5), gaussian_sigma_);
    }

    if (!cv::checkRange(heatmap_out, true, nullptr)) {
        heatmap_out.release();
        throw std::overflow_error("MSE heatmap overflowed to non-finite values");
    }

    const cv::Scalar mean_scalar = cv::mean(heatmap_out);
    if (!std::isfinite(mean_scalar[0])) {
        heatmap_out.release();
        throw std::overflow_error("Mean MSE overflowed to non-finite value");
    }
    return static_cast<float>(mean_scalar[0]);
}

void AnomalyCalculus::generateVisualHeatmap(
    const cv::Mat& mse_matrix,
    cv::Mat& visual_heatmap,
    bool apply_colormap
) const {
    if (mse_matrix.empty()) {
        visual_heatmap.release();
        return;
    }
    validateMseMatrix(mse_matrix);

    double min_val = 0.0;
    double max_val = 0.0;
    cv::minMaxLoc(mse_matrix, &min_val, &max_val);

    const double upper_bound = std::isfinite(max_val) ? std::max(max_val, 0.25) : 0.25;
    cv::Mat normalized;
    mse_matrix.convertTo(normalized, CV_8UC1, 255.0 / upper_bound);

    if (apply_colormap) {
        cv::applyColorMap(normalized, visual_heatmap, cv::COLORMAP_JET);
    } else {
        visual_heatmap = normalized;
    }
}

void AnomalyCalculus::computeBinaryAnomalyMask(
    const cv::Mat& mse_matrix,
    cv::Mat& mask_out
) const {
    if (mse_matrix.empty()) {
        mask_out.release();
        return;
    }
    validateMseMatrix(mse_matrix);
    cv::compare(mse_matrix, static_cast<double>(mse_threshold_), mask_out, cv::CMP_GT);
}

void AnomalyCalculus::getAnomalyStats(
    const cv::Mat& mse_matrix,
    float& mean_mse,
    float& max_mse,
    cv::Point& max_loc
) const {
    if (mse_matrix.empty()) {
        mean_mse = 0.0f;
        max_mse = 0.0f;
        max_loc = cv::Point(0, 0);
        return;
    }
    validateMseMatrix(mse_matrix);

    double min_v = 0.0;
    double max_v = 0.0;
    cv::minMaxLoc(mse_matrix, &min_v, &max_v, nullptr, &max_loc);
    const cv::Scalar avg_s = cv::mean(mse_matrix);

    mean_mse = static_cast<float>(avg_s[0]);
    max_mse = static_cast<float>(max_v);
}
