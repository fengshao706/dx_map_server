#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

namespace map_server::map_utils {

struct MapInflationParams {
    double full_cost_radius_m; // 满代价半径：该半径内障碍代价保持255（膨胀平台）
    double cutoff_radius_m;
    double decay_rate_per_m;
    double resolution = 0.0; // map resolution (m/px), must be set before calling inflation functions
};

struct GridTransform {
    double resolution = 0.0;
    double origin_x = 0.0;
    double origin_y = 0.0;
    int width = 0;
    int height = 0;

    int cell_x(double world_x) const {
        return static_cast<int>(std::floor((world_x - origin_x) / resolution));
    }

    int cell_y(double world_y) const {
        return static_cast<int>(std::floor((world_y - origin_y) / resolution));
    }

    double world_x(int cx) const {
        return origin_x + (cx + 0.5) * resolution;
    }

    double world_y(int cy) const {
        return origin_y + (cy + 0.5) * resolution;
    }

    bool in_bounds(int cx, int cy) const {
        return cx >= 0 && cx < width && cy >= 0 && cy < height;
    }

    double extent_x() const { return width * resolution; }
    double extent_y() const { return height * resolution; }
};

int containing_cell(double coordinate_m, double resolution);
int nearest_cell(double coordinate_m, double resolution);
double cell_center_coordinate(double cell_coordinate, double resolution);
int enclosing_radius_cells(double radius_m, double resolution);
int nearest_radius_cells(double radius_m, double resolution);
int morphology_kernel_size(double radius_m, double resolution);
int minimum_area_cells(double area_m2, double resolution);
int centered_extent_cells(double extent_m, double resolution);
int minimum_density_count(double density_per_m2, double resolution);

cv::Mat inflate_cost_map(
    const cv::Mat& source,
    const MapInflationParams& params
);

/// Inflate only connected-component neighborhoods whose support can reach a
/// non-zero output. Falls back to the full-map transform when the aggregate
/// neighborhood area is not smaller than the source map.
cv::Mat inflate_cost_map_bounded(
    const cv::Mat& source,
    const MapInflationParams& params
);

} // namespace map_server::map_utils
