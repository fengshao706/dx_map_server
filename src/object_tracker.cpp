#include <map_server/object_tracker.hpp>
#include <map_server/utils.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace map_server
{
  // ═══════════════ Hungarian Algorithm (Kuhn-Munkres, O(n³)) ═══════════════

  /**@brief 匈牙利算法
   *@return vector容器，元素定义为第i个索引所匹配到的目标
   * **/
  static std::vector<int>
  hungarian_solve(const std::vector<std::vector<double>>& cost, int n_rows, int n_cols, double gate)
  {
    if (n_rows == 0 || n_cols == 0) return std::vector<int>(static_cast<size_t>(n_rows), -1);

    const int n = std::max(n_rows, n_cols);
    const double BIG = gate + 1.0;
    const auto idx = [](int x) noexcept { return static_cast<size_t>(x); }; //将int转换为size_t

    // 1-indexed cost matrix, padded with BI
    std::vector<std::vector<double>> a(
      idx(n + 1),
      std::vector<double>(idx(n + 1), BIG)
    ); //将n+1 * n+1大小的代价矩阵的元素全部赋值为BIG
    for (int i = 0; i < n_rows; i++) //将传入的代价矩阵存入a矩阵中
    {
      for (int j = 0; j < n_cols; j++)
      {
        a[idx(i + 1)][idx(j + 1)] =
          std::min(cost[idx(i)][idx(j)], BIG);
      }
    }

    std::vector<double> u(idx(n + 1), 0.0);
    std::vector<double> v(idx(n + 1), 0.0);
    std::vector<int> p(idx(n + 1), 0);
    std::vector<int> way(idx(n + 1), 0);

    for (int i = 1; i <= n; i++)
    {
      p[0] = i;
      int j0 = 0;
      std::vector<double> minv(idx(n + 1), 1e18);
      std::vector<bool> used(idx(n + 1), false);

      do
      {
        used[idx(j0)] = true;
        int i0 = p[idx(j0)];
        int j1 = 0;
        double delta = 1e18;
        for (int j = 1; j <= n; j++)
        {
          if (used[idx(j)]) continue;
          double cur = a[idx(i0)][idx(j)] - u[idx(i0)] - v[idx(j)];
          if (cur < minv[idx(j)])
          {
            minv[idx(j)] = cur;
            way[idx(j)] = j0;
          }
          if (minv[idx(j)] < delta)
          {
            delta = minv[idx(j)];
            j1 = j;
          }
        }
        for (int j = 0; j <= n; j++)
        {
          if (used[idx(j)])
          {
            u[idx(p[idx(j)])] += delta;
            v[idx(j)] -= delta;
          }
          else
          {
            minv[idx(j)] -= delta;
          }
        }
        j0 = j1;
      }
      while (p[idx(j0)] != 0);

      do
      {
        int j1 = way[idx(j0)];
        p[idx(j0)] = p[idx(j1)];
        j0 = j1;
      }
      while (j0);
    }

    // Extract assignment, filter by gate
    std::vector<int> result(idx(n_rows), -1);
    for (int j = 1; j <= n; j++)
    {
      int row = p[idx(j)] - 1;
      int col = j - 1;
      if (row >= 0 && row < n_rows && col >= 0 && col < n_cols)
      {
        if (cost[idx(row)][idx(col)] < gate)
        {
          result[idx(row)] = col;
        }
      }
    }
    return result;
  }

  // ═══════════════ Constructor ═══════════════

  /**@brief 目标跟踪器构造函数
   *@param width 导航地图宽度（格）
   *@param height 导航地图高度（格）
   *@param resolution 导航地图分辨率（米/格）
   *@param params 参数配置结构体
   * **/
  ObjectTracker::ObjectTracker(int width, int height, double resolution, const ObjectTrackerParams& params) :
    width_(width),
    height_(height),
    resolution_(resolution),
    params_(params),
    morph_close_kernel_size_(0),
    min_tracking_component_cells_(0),
    local_grid_size_(0)
  {
    if (width_ <= 0 || height_ <= 0)
    {
      throw std::invalid_argument("object tracker map dimensions must be positive");
    }
    if (!std::isfinite(resolution_) || resolution_ <= 0.0)
    {
      throw std::invalid_argument("object tracker resolution must be finite and positive");
    }
    if (!std::isfinite(params_.morph_close_radius_m)
      || params_.morph_close_radius_m < 0.0
      || !std::isfinite(params_.min_tracking_component_area_m2)
      || params_.min_tracking_component_area_m2 < 0.0
      || !std::isfinite(params_.local_grid_extent_m)
      || params_.local_grid_extent_m <= 0.0)
    {
      throw std::invalid_argument("invalid metric object tracker parameters");
    }

    morph_close_kernel_size_ = map_utils::morphology_kernel_size( //闭运算半径
      params_.morph_close_radius_m,
      resolution_
    );
    min_tracking_component_cells_ = map_utils::minimum_area_cells( //最小跟踪面积
      params_.min_tracking_component_area_m2,
      resolution_
    );
    local_grid_size_ = map_utils::centered_extent_cells( //局部栅格小图边长
      params_.local_grid_extent_m,
      resolution_
    );
  }

  // ═══════════════ Main Update ═══════════════

  ObjectTracker::PredictionResult ObjectTracker::update(const cv::Mat& obstacle_mask, double dt)
  {
    const cv::Mat clean_mask = preprocess_mask(obstacle_mask); //闭运算之后的mask
    const std::vector<Detection> detections = detect(clean_mask); //结构化的目标观测数据

    // KF predict for all existing tracks
    for (auto& track : tracks_) //推算一次航迹
    {
      kf_predict(track, dt);
    }

    // Data association (Hungarian)
    const std::vector<int> assignment = associate(detections);

    // Track management: update matched, create new, delete lost
    const std::vector<bool> detections_with_motion_prediction = update_tracks(detections, assignment); //更新航迹

    PredictionResult result;
    result.static_fallback_mask = build_static_fallback_mask(
      obstacle_mask,
      detections,
      detections_with_motion_prediction
    );
    result.motion_predictions = build_motion_predictions();
    return result;
  }

  // ═══════════════ Preprocessing ═══════════════
  /**@brief 对输入的障碍物mask执行闭运算
   *@param mask 输入的障碍物mask
   *@return 闭运算之后的结果
   * **/
  cv::Mat ObjectTracker::preprocess_mask(const cv::Mat& mask) const
  {
    if (morph_close_kernel_size_ <= 1) return mask;
    cv::Mat cleaned;
    const cv::Mat kernel = cv::getStructuringElement(
      cv::MORPH_ELLIPSE,
      {morph_close_kernel_size_, morph_close_kernel_size_}
    );
    cv::morphologyEx(mask, cleaned, cv::MORPH_CLOSE, kernel);
    return cleaned;
  }

  // ═══════════════ Detection (Connected Component Analysis) ═══════════════

  /**@brief 将一张全局的二值障碍图，转换为一组结构化的目标观测Detection类型数据
   *@param mask 全局二值障碍图
   *@return 结构化的目标观测数据
   * **/
  std::vector<ObjectTracker::Detection> ObjectTracker::detect(const cv::Mat& mask) const
  {
    std::vector<Detection> detections;

    cv::Mat labels; //每个像素的归属标签，与mask同尺寸
    cv::Mat stats; //每个连通域的状态，大小为label_count * 5,五列为不同的状态
    cv::Mat centroids; //每个连通域的质心，大小为label_count * 2
    const int n_labels = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);

    const int half = local_grid_size_ / 2;
    const int grid_sz = local_grid_size_;

    // Label 0 is background
    for (int label = 1; label < n_labels; label++) //遍历所有标签
    {
      const int area = stats.at<int>(label, cv::CC_STAT_AREA);//提取连通域的面积
      if (area < min_tracking_component_cells_) continue;

      // Centroid (pixel, sub-pixel precision)
      const double cx_px = centroids.at<double>(label, 0); //质心x坐标
      const double cy_px = centroids.at<double>(label, 1); //质心y坐标

      Detection det;
      // 这里的米坐标不含全局 origin，只用于跟踪器内部；对外使用会被 map 系错开。
      det.centroid_m = { //将亚像素坐标转换为米坐标
        map_utils::cell_center_coordinate(cx_px, resolution_),
        map_utils::cell_center_coordinate(cy_px, resolution_)
      };

      // Extract local grid relative to rounded centroid
      const int cx_int = static_cast<int>(std::round(cx_px));
      const int cy_int = static_cast<int>(std::round(cy_px)); //将浮点型米坐标通过四舍五入法转换为整数
      det.centroid_px = {cx_int, cy_int};
      det.local_grid = cv::Mat::zeros(grid_sz, grid_sz, CV_32FC1);

      const int bb_left = stats.at<int>(label, cv::CC_STAT_LEFT); //最左列坐标
      const int bb_top = stats.at<int>(label, cv::CC_STAT_TOP); //最上行坐标
      const int bb_w = stats.at<int>(label, cv::CC_STAT_WIDTH);
      const int bb_h = stats.at<int>(label, cv::CC_STAT_HEIGHT);

      for (int gy = bb_top; gy < bb_top + bb_h; gy++) //行遍历
      {
        const int* label_row = labels.ptr<int>(gy);
        for (int gx = bb_left; gx < bb_left + bb_w; gx++) //列遍历
        {
          if (label_row[gx] != label) continue; //遇到不属于这个label的像素就跳过
          const int lx = gx - cx_int + half;
          const int ly = gy - cy_int + half; //将全局格坐标转换为局部栅格坐标
          if (lx >= 0 && lx < grid_sz && ly >= 0 && ly < grid_sz)
          {
            det.local_grid.at<float>(ly, lx) = 1.0f; //置为1,表示本帧确认该格被占据
          }
        }
      }

      detections.push_back(std::move(det));
    }
    return detections;
  }

  // ═══════════════ Kalman Filter: Constant Velocity Model ═══════════════

  /**@brief 按照匀速模型推算航迹，并加入噪声让它的不确定度逐渐变大
   * **/
  void ObjectTracker::kf_predict(Track& track, double dt) const
  {
    // State transition
    Eigen::Matrix4d F = Eigen::Matrix4d::Identity();
    F(0, 2) = dt;
    F(1, 3) = dt;

    // Process noise: discrete white-noise acceleration model
    const double dt2 = dt * dt;
    const double dt3 = dt2 * dt;
    const double dt4 = dt3 * dt;
    const double q = params_.process_noise_std * params_.process_noise_std;

    Eigen::Matrix4d Q = Eigen::Matrix4d::Zero();
    Q(0, 0) = dt4 / 4.0;
    Q(0, 2) = dt3 / 2.0;
    Q(1, 1) = dt4 / 4.0;
    Q(1, 3) = dt3 / 2.0;
    Q(2, 0) = dt3 / 2.0;
    Q(2, 2) = dt2;
    Q(3, 1) = dt3 / 2.0;
    Q(3, 3) = dt2;
    Q *= q;

    track.x = F * track.x;
    track.P = F * track.P * F.transpose() + Q;
  }

  /**@brief 使用卡尔曼滤波器更新目标
   *@param track 曾经的目标位置
   *@param z 本次观测到的目标位置
   * **/
  void ObjectTracker::kf_update(Track& track, const Eigen::Vector2d& z) const
  {
    // Observation model: H = [I₂ 0₂]
    Eigen::Matrix<double, 2, 4> H = Eigen::Matrix<double, 2, 4>::Zero();
    H(0, 0) = 1.0;
    H(1, 1) = 1.0; //观测模型

    const double rm = params_.measurement_noise_std * params_.measurement_noise_std;
    const Eigen::Matrix2d R = Eigen::Matrix2d::Identity() * rm; //量测噪声协方差（质心位置）

    // Innovation
    const Eigen::Vector2d y = z - H * track.x; //残差（观测值减去预测值）
    const Eigen::Matrix2d S = H * track.P * H.transpose() + R; //残差协方差矩阵

    // Kalman gain
    const Eigen::Matrix<double, 4, 2> K = track.P * H.transpose() * S.inverse();

    // State update
    track.x += K * y;

    // Covariance update (Joseph form for numerical stability)
    const Eigen::Matrix4d I_KH = Eigen::Matrix4d::Identity() - K * H;
    track.P = I_KH * track.P * I_KH.transpose() + K * R * K.transpose();
  }

  // ═══════════════ Data Association ═══════════════

  /**@brief 做帧间关联
   *@details 使用欧式距离构建代价矩阵，并使用匈牙利算法做帧间匹配
   *@param detections 当前帧探测到的目标集合
   *@return vector容器，元素定义为第i个索引所匹配到的目标
   * **/
  std::vector<int> ObjectTracker::associate(const std::vector<Detection>& detections) const
  {
    const int n_tracks = static_cast<int>(tracks_.size());
    const int n_dets = static_cast<int>(detections.size());

    if (n_tracks == 0 || n_dets == 0)
    {
      return std::vector<int>(static_cast<size_t>(n_tracks), -1);
    }

    // Cost matrix: Euclidean distance between predicted centroid and detection centroid
    std::vector<std::vector<double>> cost(
      static_cast<size_t>(n_tracks),
      std::vector<double>(static_cast<size_t>(n_dets))
    );  //行为已存在的航迹，列为当前帧探测到的目标

    for (int i = 0; i < n_tracks; i++) //计算欧氏距离作为代价矩阵
    {
      const Eigen::Vector2d pred = tracks_[static_cast<size_t>(i)].x.head<2>();
      for (int j = 0; j < n_dets; j++)
      {
        cost[static_cast<size_t>(i)][static_cast<size_t>(j)] =
          (pred - detections[static_cast<size_t>(j)].centroid_m).norm();
      }
    }

    return hungarian_solve(cost, n_tracks, n_dets, params_.max_association_dist);
  }

  // ═══════════════ Track Management ═══════════════

  /**@brief 航迹管理器
   *@param detections 当前帧探测到的目标
   *@param assignment 帧间目标关联集合，元素定义为第i个索引所匹配到的目标
   *@return 航迹是否被confirmed 航迹接管
   * **/
  std::vector<bool> ObjectTracker::update_tracks(const std::vector<Detection>& detections,
                                                 const std::vector<int>& assignment)
  {
    std::vector<bool> det_used(detections.size(), false);
    std::vector<bool> detections_with_motion_prediction(detections.size(), false);

    // Update matched tracks / age unmatched tracks
    for (size_t i = 0; i < tracks_.size(); i++)
    {
      if (assignment[i] >= 0)
      {
        const auto j = static_cast<size_t>(assignment[i]); //第i个索引所关联到的目标id
        det_used[j] = true;

        // Save predicted centroid before KF update (for local grid alignment)
        const Eigen::Vector2d centroid_before = tracks_[i].x.head<2>();

        // KF measurement update
        kf_update(tracks_[i], detections[j].centroid_m);

        // Compute centroid shift in pixels
        const Eigen::Vector2d centroid_after = tracks_[i].x.head<2>();
        const double dx_px = (centroid_after[0] - centroid_before[0]) / resolution_;
        const double dy_px = (centroid_after[1] - centroid_before[1]) / resolution_;

        // 将旧形状和当前量测都对齐到后验航迹坐标系，避免快速运动时出现形状/状态失配。
        const cv::Mat shifted_old = shift_local_grid(tracks_[i].local_grid, dx_px, dy_px); //平移之后的局部栅格地图
        const double meas_to_track_dx_px = (centroid_after[0] - detections[j].centroid_m[0]) / resolution_;
        const double meas_to_track_dy_px = (centroid_after[1] - detections[j].centroid_m[1]) / resolution_; //检测位置到航迹后验位置的偏移量
        const cv::Mat measurement_in_track_frame = shift_local_grid(
          detections[j].local_grid,
          meas_to_track_dx_px,
          meas_to_track_dy_px
        );

        // Blend: decayed shifted old + new observation (take element-wise max)
        cv::Mat decayed_old = shifted_old;
        decayed_old *= params_.local_grid_decay; //将旧形状衰减
        cv::max(decayed_old, measurement_in_track_frame, tracks_[i].local_grid);//最终输出航迹，并写回local_grid中

        tracks_[i].hit_streak++;
        tracks_[i].confirmed = tracks_[i].confirmed || tracks_[i].hit_streak >= params_.min_hits_to_confirm;
        tracks_[i].lost_frames = 0;
        if (tracks_[i].confirmed)
        {
          detections_with_motion_prediction[j] = true;
        }
      }
      else
      {
        tracks_[i].hit_streak = 0;
        tracks_[i].lost_frames++;
        tracks_[i].local_grid *= params_.local_grid_decay;
      }
      tracks_[i].age++;
    }

    // Remove dead tracks
    tracks_.erase(
      std::remove_if(
        tracks_.begin(),
        tracks_.end(),
        [this](const Track& t) { return t.lost_frames > params_.max_lost_frames; }
      ),
      tracks_.end()
    );

    // Create new tracks for unmatched detections
    for (size_t j = 0; j < detections.size(); j++)
    {
      if (det_used[j]) continue;

      Track t{};
      t.id = next_id_++;
      t.x << detections[j].centroid_m[0], detections[j].centroid_m[1], 0.0, 0.0;
      t.P = Eigen::Matrix4d::Zero();
      const double rm = params_.measurement_noise_std * params_.measurement_noise_std;
      t.P(0, 0) = rm;
      t.P(1, 1) = rm;
      t.P(2, 2) = 4.0; // initial velocity uncertainty: 2 m/s std
      t.P(3, 3) = 4.0;
      t.local_grid = detections[j].local_grid.clone();
      t.hit_streak = 1;
      t.confirmed = t.hit_streak >= params_.min_hits_to_confirm;
      t.lost_frames = 0;
      t.age = 1;
      tracks_.push_back(std::move(t));
    }
    return detections_with_motion_prediction;
  }

  // ═══════════════ Prediction Rendering ═══════════════

  /**@brief 将局部栅格整体平移
   *@param local_grid 局部栅格地图
   *@param dx_px x方向平移距离
   *@param dy_px y方向平移距离
   *@return 平移后的结果
   * **/
  cv::Mat ObjectTracker::shift_local_grid(const cv::Mat& local_grid, double dx_px, double dy_px) const
  {
    cv::Mat shifted;
    const cv::Mat shift_mat = (cv::Mat_<double>(2, 3) << 1.0, 0.0, -dx_px, 0.0, 1.0, -dy_px); //构造变换矩阵
    cv::warpAffine( //执行变换
      local_grid,
      shifted,
      shift_mat,
      local_grid.size(),
      cv::INTER_LINEAR,
      cv::BORDER_CONSTANT,
      cv::Scalar(0)
    );
    return shifted;
  }

  void ObjectTracker::rasterize_local_grid(
    cv::Mat& mask,
    const cv::Mat& local_grid,
    const Eigen::Vector2i& centroid_px,
    uint8_t value
  ) const
  {
    const int half = local_grid_size_ / 2;
    const int grid_sz = local_grid_size_;
    const float render_thresh = static_cast<float>(params_.local_grid_render_threshold);

    for (int ly = 0; ly < grid_sz; ly++)
    {
      const int gy = centroid_px.y() + ly - half;
      if (gy < 0 || gy >= height_) continue;
      const float* lg_row = local_grid.ptr<float>(ly);
      uint8_t* out_row = mask.ptr<uint8_t>(gy);
      for (int lx = 0; lx < grid_sz; lx++)
      {
        if (lg_row[lx] <= render_thresh) continue;
        const int gx = centroid_px.x() + lx - half;
        if (gx >= 0 && gx < width_)
        {
          out_row[gx] = value;
        }
      }
    }
  }

  std::vector<ObjectTracker::MotionPrediction> ObjectTracker::build_motion_predictions() const
  {
    std::vector<MotionPrediction> predictions;
    predictions.reserve(tracks_.size());
    for (const auto& track : tracks_)
    {
      if (!track.confirmed) continue;

      MotionPrediction prediction;
      cv::compare(
        track.local_grid,
        params_.local_grid_render_threshold,
        prediction.footprint_mask,
        cv::CMP_GT
      );
      prediction.future_centroids_px.reserve(static_cast<size_t>(params_.prediction_steps));

      Eigen::Vector2d velocity = track.x.tail<2>();
      const double speed = velocity.norm();
      if (params_.prediction_max_speed > 0.0 && speed > params_.prediction_max_speed)
      {
        velocity *= params_.prediction_max_speed / speed;
      }

      for (int step = 0; step < params_.prediction_steps; ++step)
      {
        const double t_future = static_cast<double>(step + 1) * params_.prediction_dt;
        const double prediction_time = params_.prediction_velocity_decay_tau > 0.0
                                         ? params_.prediction_velocity_decay_tau * (
                                           1.0 - std::exp(-t_future / params_.prediction_velocity_decay_tau)
                                         )
                                         : t_future;
        const Eigen::Vector2d pred_m = track.x.head<2>() + velocity * prediction_time; // 同样不含 origin
        prediction.future_centroids_px.emplace_back(
          map_utils::nearest_cell(pred_m.x(), resolution_),
          map_utils::nearest_cell(pred_m.y(), resolution_)
        );
      }
      predictions.push_back(std::move(prediction));
    }
    return predictions;
  }

  /**@brief 擦除已被动态预测接管的目标
   *@return 擦除后的障碍图
   * **/
  cv::Mat ObjectTracker::build_static_fallback_mask(
    const cv::Mat& obstacle_mask,
    const std::vector<Detection>& detections,
    const std::vector<bool>& detections_with_motion_prediction
  ) const
  {
    cv::Mat fallback_mask = obstacle_mask.clone();
    for (size_t i = 0; i < detections.size(); i++)
    {
      if (!detections_with_motion_prediction[i]) continue;
      rasterize_local_grid(fallback_mask, detections[i].local_grid, detections[i].centroid_px, 0);
    }
    return fallback_mask;
  }
} // namespace map_server
