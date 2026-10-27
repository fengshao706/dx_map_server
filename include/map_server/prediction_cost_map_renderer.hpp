#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include <map_server/object_tracker.hpp>
#include <map_server/utils.hpp>

namespace map_server {

class PredictionCostMapRenderer {
public:
    PredictionCostMapRenderer(
        int map_width,
        int map_height,
        int prediction_steps,
        const map_utils::MapInflationParams& inflation_params
    );

    std::vector<cv::Mat> render(
        const ObjectTracker::PredictionResult& prediction_result
    ) const;

    /// 把所有运动航迹的全部预测位置合并进一张二值占用掩码。
    /// 与 render() 的区别：不膨胀（距离由 ESDF 负责），出图只有一张，
    /// 语义是「动态障碍在未来一段时间内可能到达的区域」。
    void merge_predictions_into(
        cv::Mat& merged_mask,
        const ObjectTracker::PredictionResult& prediction_result
    ) const;

private:
    cv::Mat inflate_local_footprint(const cv::Mat& footprint_mask) const;

    int map_width_;
    int map_height_;
    int prediction_steps_;
    int cutoff_radius_px_;
    map_utils::MapInflationParams inflation_params_;
};

} // namespace map_server
