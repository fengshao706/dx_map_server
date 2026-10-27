#include <map_server/prediction_cost_map_renderer.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace map_server
{
  namespace
  {
    // 把小图 source 按左上角对齐到大图 destination 的 top_left 处，
    // 重叠区域逐像素取最大值（合并），落在图外的部分直接丢掉。
    void max_blit(const cv::Mat& source, cv::Mat& destination, const cv::Point& top_left)
    {
      // 两张图都得是「单通道 8 位」，因为下面要按字节逐像素比大小。
      CV_Assert(source.type() == CV_8UC1);
      CV_Assert(destination.type() == CV_8UC1);

      // ① 大图的「合法地盘」：从 (0,0) 开始，铺满整张大图。
      const cv::Rect destination_bounds(0, 0, destination.cols, destination.rows);

      // ② 「我希望贴到哪」：左上角放在 top_left，尺寸就是小图自己的尺寸。
      //    这个矩形可能有一半落在图外（top_left 为负，或者太靠右下）。
      const cv::Rect requested_region(top_left.x, top_left.y, source.cols, source.rows);

      // ③ 求交集 =「实际能贴的区域」：左边界取大的、右边界取小的，
      //    落在图外的部分自然被切掉。这一步就是「越界自动裁剪」。
      const cv::Rect destination_region = requested_region & destination_bounds;

      // ④ 一块都不重叠（小图完全在图外）就直接走人。
      //    这不是错误——目标靠近地图边缘时这就是正常情况，不该报错。
      if (destination_region.empty()) return;

      // ⑤ 大图留下的这一块，对应小图的哪一块？
      //    左边被切掉几列，小图就从第几列开始取；上边同理。
      //    这一步不能省：只裁大图不裁小图的话，贴过去的内容会整体偏移。
      const cv::Rect source_region(
        destination_region.x - requested_region.x, // 小图要跳过的左边列数
        destination_region.y - requested_region.y, // 小图要跳过的上边行数
        destination_region.width, // 宽 = 交集宽
        destination_region.height // 高 = 交集高
      );

      // ⑥ 取两边的「视图」。cv::Mat 的 roi 是零拷贝的，只是换个头指向同一块内存，
      //    这样两边尺寸必然相同，才能逐像素比较。
      const cv::Mat source_roi = source(source_region);
      cv::Mat destination_roi = destination(destination_region);

      // ⑦ 逐像素取大，结果直接写回大图那块区域（原地更新）。
      //    用 max 而不是覆盖，是为了不冲掉：其他航迹先贴上去的结果、以及静态保底层。
      cv::max(source_roi, destination_roi, destination_roi);
    }
  } // anonymous namespace

  PredictionCostMapRenderer::PredictionCostMapRenderer(
    const int map_width,
    const int map_height,
    const int prediction_steps,
    const map_utils::MapInflationParams& inflation_params
  ) :
    map_width_(map_width),
    map_height_(map_height),
    prediction_steps_(prediction_steps),
    cutoff_radius_px_(0),
    inflation_params_(inflation_params)
  {
    if (map_width_ <= 0 || map_height_ <= 0)
    {
      throw std::invalid_argument("prediction renderer map dimensions must be positive");
    }
    if (prediction_steps_ < 0)
    {
      throw std::invalid_argument("prediction renderer step count must be non-negative");
    }
    if (!std::isfinite(inflation_params_.resolution)
      || inflation_params_.resolution <= 0.0)
    {
      throw std::invalid_argument("prediction renderer resolution must be positive");
    }
    cutoff_radius_px_ = std::min(
      map_utils::enclosing_radius_cells(
        inflation_params_.cutoff_radius_m,
        inflation_params_.resolution
      ),
      std::max(map_width_, map_height_)
    );
  }

  /**@brief 生成未来几帧的预测代价图
   * **/
  std::vector<cv::Mat> PredictionCostMapRenderer::render(
    const ObjectTracker::PredictionResult& prediction_result
  ) const
  {
    if (prediction_result.static_fallback_mask.type() != CV_8UC1
      || prediction_result.static_fallback_mask.cols != map_width_
      || prediction_result.static_fallback_mask.rows != map_height_)
    {
      throw std::invalid_argument("prediction fallback mask does not match the map");
    }

    const cv::Mat static_cost_map = map_utils::inflate_cost_map_bounded(
      prediction_result.static_fallback_mask,
      inflation_params_
    ); //对静态层做膨胀
    std::vector<cv::Mat> future_cost_maps(static_cast<size_t>(prediction_steps_)); //未来几帧的代价地图
    for (cv::Mat& cost_map : future_cost_maps)
    {
      //将静态代价地图拷入，作为未来几帧代价地图的初始代价地图
      cost_map = static_cost_map.clone();
    }

    for (const ObjectTracker::MotionPrediction& prediction
         : prediction_result.motion_predictions)
    {
      if (prediction.footprint_mask.type() != CV_8UC1)
      {
        throw std::invalid_argument("motion prediction footprint must be CV_8UC1");
      }
      if (prediction.future_centroids_px.size() != future_cost_maps.size())
      {
        throw std::logic_error("motion prediction length does not match prediction_steps");
      }
      if (cv::countNonZero(prediction.footprint_mask) == 0) continue; //footprint_mask为二值图

      const cv::Mat inflated_footprint = inflate_local_footprint(
        prediction.footprint_mask
      ); //将footprint_mask膨胀一次
      // inflated_footprint 相对质心的左上角偏移：轮廓半径 + 膨胀光环半径。
      const int offset_x = prediction.footprint_mask.cols / 2 + cutoff_radius_px_;
      const int offset_y = prediction.footprint_mask.rows / 2 + cutoff_radius_px_;

      // 完整轮廓只膨胀一次，越界由 max_blit 裁剪，使出图轮廓的光环仍能写入图内。
      for (size_t step = 0; step < future_cost_maps.size(); ++step)
      {
        const Eigen::Vector2i& centroid = prediction.future_centroids_px[step];
        max_blit(
          inflated_footprint,
          future_cost_maps[step],
          {centroid.x() - offset_x, centroid.y() - offset_y}
        );
      }
    }
    return future_cost_maps;
  }

  void PredictionCostMapRenderer::merge_predictions_into(
    cv::Mat& merged_mask,
    const ObjectTracker::PredictionResult& prediction_result
  ) const
  {
    if (merged_mask.type() != CV_8UC1
      || merged_mask.cols != map_width_
      || merged_mask.rows != map_height_)
    {
      throw std::invalid_argument("merged mask does not match the map");
    }

    for (const ObjectTracker::MotionPrediction& prediction
         : prediction_result.motion_predictions)
    {
      if (prediction.footprint_mask.type() != CV_8UC1)
      {
        throw std::invalid_argument("motion prediction footprint must be CV_8UC1");
      }
      if (cv::countNonZero(prediction.footprint_mask) == 0) continue;

      // 画原始轮廓，不做膨胀：距离场由 ESDF 承担，这里的膨胀纯属多余。
      const int offset_x = prediction.footprint_mask.cols / 2;
      const int offset_y = prediction.footprint_mask.rows / 2;

      for (const Eigen::Vector2i& centroid : prediction.future_centroids_px)
      {
        max_blit(
          prediction.footprint_mask,
          merged_mask,
          {centroid.x() - offset_x, centroid.y() - offset_y}
        );
      }
    }
  }

  cv::Mat PredictionCostMapRenderer::inflate_local_footprint(
    const cv::Mat& footprint_mask
  ) const
  {
    cv::Mat padded_mask;
    cv::copyMakeBorder(
      footprint_mask,
      padded_mask,
      cutoff_radius_px_,
      cutoff_radius_px_,
      cutoff_radius_px_,
      cutoff_radius_px_,
      cv::BORDER_CONSTANT,
      cv::Scalar(0)
    );
    return map_utils::inflate_cost_map(padded_mask, inflation_params_);
  }
} // namespace map_server
