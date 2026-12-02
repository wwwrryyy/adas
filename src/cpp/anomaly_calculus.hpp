#ifndef ANOMALY_CALCULUS_HPP
#define ANOMALY_CALCULUS_HPP

#include <opencv2/opencv.hpp>

/**
 * @brief Anomaly Calculus Engine (Mathematical Detection)
 * Computes pixel-wise Mean Squared Error (MSE) between raw input frames and CNN reconstructed baselines.
 * Generates spatial anomaly heatmaps and binary anomaly masks for ADAS hazard detection.
 */
class AnomalyCalculus {
private:
    float mse_threshold_;
    float gaussian_sigma_;

public:
    explicit AnomalyCalculus(float mse_threshold = 0.08f, float gaussian_sigma = 1.5f);
    ~AnomalyCalculus() = default;

    /**
     * @brief Computes pixel-wise MSE heatmap matrix.
     * @param raw_frame Input OpenCV 2D frame (1, 3, or 4 channels; CV_8U, CV_16U, or CV_32F).
     * @param recon_frame Reconstructed baseline frame from CNN Autoencoder.
     * @param heatmap_out Output CV_32FC1 floating point MSE matrix (released if inputs empty).
     * @return Mean MSE score across the entire frame.
     */
    float computePixelwiseMSE(const cv::Mat& raw_frame, const cv::Mat& recon_frame, cv::Mat& heatmap_out) const;

    /**
     * @brief Generates normalized 8-bit visual heatmap (0-255 uint8) suitable for Python / UI display.
     */
    void generateVisualHeatmap(const cv::Mat& mse_matrix, cv::Mat& visual_heatmap, bool apply_colormap = false) const;

    /**
     * @brief Thresholds a CV_32FC1 MSE heatmap into a CV_8UC1 binary mask (0 or 255).
     */
    void computeBinaryAnomalyMask(const cv::Mat& mse_matrix, cv::Mat& mask_out) const;

    /**
     * @brief Computes summary statistics over spatial anomaly regions.
     */
    void getAnomalyStats(const cv::Mat& mse_matrix, float& mean_mse, float& max_mse, cv::Point& max_loc) const;

    void setThreshold(float th);
    float getThreshold() const { return mse_threshold_; }
};

#endif // ANOMALY_CALCULUS_HPP
