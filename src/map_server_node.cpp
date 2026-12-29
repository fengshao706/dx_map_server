#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>
#include <opencv2/opencv.hpp>
#include <ros/ros.h>
#include <ros/console.h>
#include <ros/package.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/features/normal_3d.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/search/kdtree.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <std_msgs/Header.h>
#include <sensor_msgs/PointCloud2.h>
#include <nav_msgs/OccupancyGrid.h>
#include <dx_map_server/CostMaps.h>
#include <dx_map_server/CheckHoleBlocked.h>
#include <dx_map_server/EsdfMap.h>
#include <dx_map_server/SegmentCrossesObstacle.h>
#include <rm_msgs/SetVirtualWall.h>
#include <common_utils/convert.hpp>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <map_server/object_tracker.hpp>
#include <map_server/prediction_cost_map_renderer.hpp>
#include <map_server/utils.hpp>
#include <patchwork/patchworkpp.h>
#include "esdf/ESDFMap.h"

namespace map_server
{
  using PointT = pcl::PointXYZ;
  using PointCloud = pcl::PointCloud<PointT>;

  struct WithGlobalCloudParams
  {
    double distance_threshold;
    bool enable_prediction;
  };

  struct WithoutGlobalCloudParams
  {
    int normal_num_neighbors;
    double vertical_normal_abs_z_max;
    bool enable_prediction;
    bool use_patchworkpp;
  };

  struct LocalMapParams
  {
    size_t cloud_accumulate_frames;
    double roi_xy_radius_min;
    double roi_xy_radius_max;
    double roi_z_max;
    double roi_z_min;
    double downsample_voxel_size;
    WithGlobalCloudParams with_global_cloud;
    WithoutGlobalCloudParams without_global_cloud;
    int sor_num_neighbors;
    double sor_std_mul;
    double min_projected_point_density_per_m2;
    double min_obstacle_cluster_area_m2;
    double min_obstacle_column_thickness_m;
  };

  class MapServerNode
  {
  public:
    explicit MapServerNode(ros::NodeHandle nh, fiesta::ESDFMap& esdf_map,
                           const map_utils::GridTransform& grid,
                           const cv::Mat& esdf_static_mask);

  private:
    ros::NodeHandle nh_;
    ros::NodeHandle pnh_;
    fiesta::ESDFMap& esdf_map_;
    map_utils::GridTransform grid_;
    cv::Mat esdf_static_mask_;
    cv::Mat esdf_last_merged_mask_;
    cv::Mat virtual_wall_mask_;
    cv::Mat current_observed_mask_;
    double map_resolution_;
    int map_size_x_, map_size_y_;
    bool enable_debug_;
    LocalMapParams local_map_params_;
    int min_points_per_cell_ = 1;
    int min_obstacle_cluster_cells_ = 1;
    int obstacle_hold_frames_ = 20;
    cv::Mat esdf_obstacle_hold_counts_;
    bool bypass_dynamic_obstacle_;
    double hole_blocked_ratio_threshold_ = 0.5;
    double esdf_max_distance_ = 2.0;
    double esdf_marker_max_dist_ = 2.5;
    double esdf_marker_pub_freq_ = 2.0;
    ros::Time last_esdf_marker_time_;
    bool roi_marker_enable_ = false;
    bool timing_enable_ = false;
    std::string map_frame_ = "map";
    std::string gravity_frame_ = "camera_init";
    std::string lidar_frame_ = "livox_frame";
    std::string roi_reference_frame_ = "livox_frame";

    map_utils::MapInflationParams local_inflation_params_{}; // local_map.inflation.*，动态障碍物（局部代价地图/预测帧）
    PointCloud::Ptr global_point_cloud_;
    std::unique_ptr<pcl::KdTreeFLANN<PointT>> global_kdtree_;
    std::deque<PointCloud::Ptr> local_map_cloud_queue_;
    std::unique_ptr<patchwork::PatchWorkpp> patchworkpp_;

    ros::Subscriber local_cloud_sub_;
    ros::ServiceServer segment_crosses_obstacle_srv_;
    ros::ServiceServer set_virtual_wall_srv_;
    ros::ServiceServer check_hole_blocked_srv_;
    ros::Publisher local_cost_maps_pub_;
    ros::Publisher esdf_pub_;
    ros::Publisher esdf_marker_pub_;
    ros::Publisher roi_marker_pub_;
    ros::Publisher debug_dynamic_points_pub_;
    ros::Publisher debug_accumulated_cloud_pub_;
    ros::Publisher debug_global_cloud_pub_;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    ros::Timer timer_;

    // 目标跟踪预测
    ObjectTrackerParams tracker_params_;
    std::unique_ptr<ObjectTracker> object_tracker_;
    std::unique_ptr<PredictionCostMapRenderer> prediction_renderer_;
    ros::Time last_tracker_update_time_;

    /**@brief 参数加载模板
     * **/
    template <typename T>
    T load_param(const std::string& name, const T& default_value)
    {
      T value{};
      if (!pnh_.param(name, value, default_value))
      {
        std::ostringstream fallback;
        fallback << default_value;
        ROS_WARN(
          "map_server: parameter '%s' not set, using default %s",
          name.c_str(),
          fallback.str().c_str()
        );
      }
      return value;
    }

    void timer_callback();
    void local_cloud_callback(const sensor_msgs::PointCloud2::ConstPtr& msg);
    bool segmentCrossesObstacleCallback(
      dx_map_server::SegmentCrossesObstacle::Request& req,
      dx_map_server::SegmentCrossesObstacle::Response& res);
    bool setVirtualWallCallback(
      rm_msgs::SetVirtualWall::Request& req,
      rm_msgs::SetVirtualWall::Response& res);
    bool checkHoleBlockedCallback(
      dx_map_server::CheckHoleBlocked::Request& req,
      dx_map_server::CheckHoleBlocked::Response& res);
    bool forEachCellOnSegment(double x1, double y1, double x2, double y2,
                              const std::function<bool(int, int)>& fn) const;
    PointCloud::Ptr preprocess_cloud(const sensor_msgs::PointCloud2::ConstPtr& msg) const;
    PointCloud filter_points_with_roi(const PointCloud& cloud) const;
    PointCloud extract_dynamic_points_with_global_map(const PointCloud& cloud) const;
    PointCloud extract_dynamic_points_without_global_map(const PointCloud& cloud) const;
    PointCloud extract_dynamic_points_with_patchworkpp(const PointCloud& cloud);
    PointCloud remove_statistical_outliers(const PointCloud& cloud) const;
    void update_resolution_dependent_params();
    cv::Mat create_obstacle_mask(const PointCloud& dynamic_points) const;
    cv::Mat apply_obstacle_hold(const cv::Mat& mask);
    void apply_esdf_delta(const cv::Mat& merged_mask);
    void publish_esdf(const ros::Time& stamp);
    void publish_esdf_marker(const ros::Time& stamp);
    void publish_roi_marker(const Eigen::Vector3d& lidar_pos_camera_init, const ros::Time& stamp) const;
    void fill_occupancy_grid(const cv::Mat& cost_map, const ros::Time& stamp, nav_msgs::OccupancyGrid& grid) const;
    void pub_cloud(const PointCloud& cloud, const ros::Time& stamp, const ros::Publisher& publisher) const;
  };

  MapServerNode::MapServerNode(ros::NodeHandle nh, fiesta::ESDFMap& esdf_map,
                               const map_utils::GridTransform& grid,
                               const cv::Mat& esdf_static_mask)
    : nh_(std::move(nh)), pnh_("~"), esdf_map_(esdf_map), grid_(grid)
  {
    if (!(grid_.resolution > 0.0) || grid_.width <= 0 || grid_.height <= 0)
    {
      throw std::invalid_argument("map_server: grid transform must have positive resolution and extent");
    }
    map_resolution_ = grid_.resolution;
    map_size_x_ = grid_.width;
    map_size_y_ = grid_.height;

    if (esdf_static_mask.type() != CV_8UC1
      || esdf_static_mask.cols != map_size_x_
      || esdf_static_mask.rows != map_size_y_)
    {
      throw std::invalid_argument("map_server: esdf static mask does not match the grid transform");
    }
    esdf_static_mask_ = esdf_static_mask.clone();
    virtual_wall_mask_ = cv::Mat::zeros(map_size_y_, map_size_x_, CV_8UC1);
    current_observed_mask_ = cv::Mat::zeros(map_size_y_, map_size_x_, CV_8UC1);

    // 参数加载
    tf_buffer_ = std::make_shared<tf2_ros::Buffer>();
    tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);

    local_inflation_params_ = {
      .full_cost_radius_m = load_param<double>("local_map/inflation/full_cost_radius_m", 0.2),
      .cutoff_radius_m = load_param<double>("local_map/inflation/cutoff_radius_m", 0.4),
      .decay_rate_per_m = load_param<double>("local_map/inflation/decay_rate_per_m", 16.0),
    };

    local_map_params_.cloud_accumulate_frames =
      (size_t)load_param<int>("local_map/cloud_accumulate_frames", 6);
    local_map_params_.roi_xy_radius_min = load_param<double>("local_map/roi_xy_radius_min", 0.4);
    local_map_params_.roi_xy_radius_max = load_param<double>("local_map/roi_xy_radius_max", 8.0);
    local_map_params_.roi_z_max = load_param<double>("local_map/roi_z_max", 0.2);
    local_map_params_.roi_z_min = load_param<double>("local_map/roi_z_min", -0.55);
    local_map_params_.downsample_voxel_size = load_param<double>("local_map/downsample_voxel_size", 0.02);
    local_map_params_.with_global_cloud.distance_threshold =
      load_param<double>("local_map/with_global_cloud/distance_threshold", 0.2);
    local_map_params_.with_global_cloud.enable_prediction =
      load_param<bool>("local_map/with_global_cloud/enable_prediction", true);
    local_map_params_.without_global_cloud.normal_num_neighbors =
      load_param<int>("local_map/without_global_cloud/normal_num_neighbors", 12);
    local_map_params_.without_global_cloud.vertical_normal_abs_z_max =
      load_param<double>("local_map/without_global_cloud/vertical_normal_abs_z_max", 0.3);
    local_map_params_.without_global_cloud.enable_prediction =
      load_param<bool>("local_map/without_global_cloud/enable_prediction", false);
    local_map_params_.without_global_cloud.use_patchworkpp =
      load_param<bool>("local_map/without_global_cloud/use_patchworkpp", false);
    if (local_map_params_.without_global_cloud.use_patchworkpp)
    {
      patchwork::Params params;
      params.verbose = load_param<bool>("local_map/without_global_cloud/patchworkpp/verbose", false);
      params.sensor_height =
        load_param<double>("local_map/without_global_cloud/patchworkpp/sensor_height", 0.35);
      params.min_range = load_param<double>("local_map/without_global_cloud/patchworkpp/min_range", 0.01);
      params.max_range = load_param<double>("local_map/without_global_cloud/patchworkpp/max_range", 4.5);
      params.num_iter = load_param<int>("local_map/without_global_cloud/patchworkpp/num_iter", 5);
      params.num_lpr = load_param<int>("local_map/without_global_cloud/patchworkpp/num_lpr", 30);
      params.num_min_pts = load_param<int>("local_map/without_global_cloud/patchworkpp/num_min_pts", 3);
      params.th_seeds = load_param<double>("local_map/without_global_cloud/patchworkpp/th_seeds", 0.6);
      params.th_dist = load_param<double>("local_map/without_global_cloud/patchworkpp/th_dist", 0.2);
      params.th_seeds_v = load_param<double>("local_map/without_global_cloud/patchworkpp/th_seeds_v", 0.3);
      params.th_dist_v = load_param<double>("local_map/without_global_cloud/patchworkpp/th_dist_v", 0.125);
      params.uprightness_thr =
        load_param<double>("local_map/without_global_cloud/patchworkpp/uprightness_thr", 0.707);
      params.adaptive_seed_selection_margin =
        load_param<double>("local_map/without_global_cloud/patchworkpp/adaptive_seed_selection_margin", -0.2);
      params.enable_RNR = load_param<bool>("local_map/without_global_cloud/patchworkpp/enable_RNR", false);
      params.enable_RVPF = load_param<bool>("local_map/without_global_cloud/patchworkpp/enable_RVPF", false);
      params.enable_TGR = load_param<bool>("local_map/without_global_cloud/patchworkpp/enable_TGR", true);
      if (!pnh_.getParam("local_map/without_global_cloud/patchworkpp/elevation_thresholds",
                         params.elevation_thr))
      {
        ROS_WARN(
          "map_server: parameter 'local_map/without_global_cloud/patchworkpp/elevation_thresholds' "
          "not set, using default");
      }
      if (!pnh_.getParam("local_map/without_global_cloud/patchworkpp/flatness_thresholds",
                         params.flatness_thr))
      {
        ROS_WARN(
          "map_server: parameter 'local_map/without_global_cloud/patchworkpp/flatness_thresholds' "
          "not set, using default");
      }
      if (!(params.min_range < params.max_range)
        || params.min_range > local_map_params_.roi_xy_radius_min
        || params.max_range < local_map_params_.roi_xy_radius_max)
      {
        throw std::invalid_argument("map_server: invalid patchworkpp range parameters");
      }
      if (params.elevation_thr.size() < 4 || params.flatness_thr.size() < 4)
      {
        throw std::invalid_argument("map_server: patchworkpp thresholds must have at least 4 entries");
      }
      patchworkpp_ = std::make_unique<patchwork::PatchWorkpp>(params);
    }
    local_map_params_.sor_num_neighbors = load_param<int>("local_map/sor_num_neighbors", 12);
    local_map_params_.sor_std_mul = load_param<double>("local_map/sor_std_mul", 2.0);
    local_map_params_.min_projected_point_density_per_m2 =
      load_param<double>("local_map/min_projected_point_density_per_m2", 800.0);
    local_map_params_.min_obstacle_cluster_area_m2 =
      load_param<double>("local_map/min_obstacle_cluster_area_m2", 0.0075);
    local_map_params_.min_obstacle_column_thickness_m =
      load_param<double>("local_map/min_obstacle_column_thickness_m", 0.10);
    obstacle_hold_frames_ = load_param<int>("local_map/obstacle_hold_frames", 20);
    esdf_obstacle_hold_counts_ = cv::Mat::zeros(map_size_y_, map_size_x_, CV_32SC1);

    map_frame_ = load_param<std::string>("local_map/frames/map_frame", "map");
    gravity_frame_ = load_param<std::string>("local_map/frames/gravity_frame", "camera_init");
    lidar_frame_ = load_param<std::string>("local_map/frames/lidar_frame", "livox_frame");
    roi_reference_frame_ =
      load_param<std::string>("local_map/frames/roi_reference_frame", "livox_frame");

    enable_debug_ = load_param<bool>("debug/enable", true);
    timing_enable_ = load_param<bool>("debug/timing_enable", false);
    if (enable_debug_)
    {
      std::string dynamic_points_pub_topic = load_param<std::string>(
        "debug/dynamic_points_pub_topic", "/map_server/debug/dynamic_obstacle_points"
      );
      debug_dynamic_points_pub_ = nh_.advertise<sensor_msgs::PointCloud2>(dynamic_points_pub_topic, 1);
      std::string accumulated_cloud_pub_topic = load_param<std::string>(
        "debug/accumulated_cloud_pub_topic", "/map_server/debug/accumulated_local_cloud"
      );
      debug_accumulated_cloud_pub_ = nh_.advertise<sensor_msgs::PointCloud2>(accumulated_cloud_pub_topic, 1);
      std::string global_cloud_pub_topic = load_param<std::string>(
        "debug/global_cloud_pub_topic", "/map_server/debug/global_map_cloud"
      );
      debug_global_cloud_pub_ = nh_.advertise<sensor_msgs::PointCloud2>(global_cloud_pub_topic, 1);
      std::string esdf_marker_pub_topic = load_param<std::string>(
        "debug/esdf_marker_pub_topic", "/dx_map_server/debug/esdf_marker"
      );
      esdf_marker_pub_ = nh_.advertise<visualization_msgs::Marker>(esdf_marker_pub_topic, 1, /*latch=*/true);
      esdf_marker_pub_freq_ = load_param<double>("debug/esdf_marker_pub_freq", 2.0);
      roi_marker_enable_ = load_param<bool>("debug/roi_marker_enable", true);
      if (roi_marker_enable_)
      {
        std::string roi_marker_pub_topic = load_param<std::string>(
          "debug/roi_marker_pub_topic", "/dx_map_server/debug/roi"
        );
        roi_marker_pub_ = nh_.advertise<visualization_msgs::Marker>(roi_marker_pub_topic, 1, /*latch=*/true);
      }
      if (ros::console::set_logger_level(ROSCONSOLE_DEFAULT_NAME, ros::console::levels::Debug))
      {
        ros::console::notifyLoggerLevelsChanged();
      }
      ROS_DEBUG("Debug mode enabled");
    }

    // 目标跟踪预测参数
    tracker_params_ = {
      .morph_close_radius_m = load_param<double>("local_map/object_tracker/morph_close_radius_m", 0.10),
      .min_tracking_component_area_m2 = load_param<double>(
        "local_map/object_tracker/min_tracking_component_area_m2", 0.0075
      ),
      .local_grid_extent_m = load_param<double>("local_map/object_tracker/local_grid_extent_m", 2.0),
      .max_association_dist = load_param<double>("local_map/object_tracker/max_association_dist", 0.3),
      .process_noise_std = load_param<double>("local_map/object_tracker/process_noise_std", 3.0),
      .measurement_noise_std = load_param<double>("local_map/object_tracker/measurement_noise_std", 0.08),
      .max_lost_frames = load_param<int>("local_map/object_tracker/max_lost_frames", 3),
      .min_hits_to_confirm = load_param<int>("local_map/object_tracker/min_hits_to_confirm", 3),
      .local_grid_decay = load_param<double>("local_map/object_tracker/local_grid_decay", 0.8),
      .local_grid_render_threshold = load_param<double>(
        "local_map/object_tracker/local_grid_render_threshold", 0.3
      ),
      .prediction_steps = load_param<int>("local_map/object_tracker/prediction_steps", 20),
      .prediction_dt = load_param<double>("local_map/object_tracker/prediction_dt", 0.1),
      .prediction_velocity_decay_tau = load_param<double>(
        "local_map/object_tracker/prediction_velocity_decay_tau", 1.6
      ),
      .prediction_max_speed = load_param<double>("local_map/object_tracker/prediction_max_speed", 2.4),
    };
    bypass_dynamic_obstacle_ = load_param<bool>("local_map/bypass_dynamic_obstacle", false);
    std::string local_cost_maps_pub_topic = load_param<std::string>(
      "local_map/local_cost_maps_pub_topic", "/map_server/local_cost_maps"
    );
    local_cost_maps_pub_ = nh_.advertise<dx_map_server::CostMaps>(local_cost_maps_pub_topic, 1);

    // 加载全局点云
    std::string global_cloud_filename = load_param<std::string>("global_map/cloud_filename", "RMUC202608af.pcd");
    if (!global_cloud_filename.empty())
    {
      std::string global_cloud_path = ros::package::getPath("dx_map_server") + "/maps/" + global_cloud_filename;
      PointCloud::Ptr global_cloud(new PointCloud);
      if (pcl::io::loadPCDFile(global_cloud_path, *global_cloud) == -1)
      {
        ROS_FATAL("Failed to load global point cloud from %s", global_cloud_path.c_str());
        throw std::runtime_error("Failed to load global point cloud");
      }
      ROS_INFO("Loaded global point cloud with %zu points", global_cloud->size());
      double global_downsample_voxel_size = load_param<double>("global_map/downsample_voxel_size", 0.05);
      if (global_downsample_voxel_size > 0.0 && !global_cloud->empty())
      {
        PointCloud::Ptr downsampled(new PointCloud);
        pcl::VoxelGrid<PointT> voxel_grid;
        voxel_grid.setInputCloud(global_cloud);
        const float leaf_size = static_cast<float>(global_downsample_voxel_size);
        voxel_grid.setLeafSize(leaf_size, leaf_size, leaf_size);
        voxel_grid.filter(*downsampled);
        global_point_cloud_ = downsampled;
      }
      else
      {
        global_point_cloud_ = global_cloud;
      }
      if (!global_point_cloud_->empty())
      {
        global_kdtree_ = std::make_unique<pcl::KdTreeFLANN<PointT>>();
        global_kdtree_->setInputCloud(global_point_cloud_);
        ROS_INFO("Downsampled global point cloud to %zu points", global_point_cloud_->size());
      }
      else
      {
        global_point_cloud_.reset();
        ROS_WARN("Global point cloud is empty, disabling global map based detection");
      }
    }
    else
    {
      ROS_WARN("No global point cloud specified, enabling fallback dynamic obstacle detection from local cloud only");
    }

    // ROS相关
    double global_map_pub_freq = load_param<double>("global_map/pub_freq", 1.0);
    timer_ = nh_.createTimer(
      ros::Duration(1.0 / global_map_pub_freq),
      [this](const ros::TimerEvent&) { timer_callback(); }
    );
    std::string local_cloud_sub_topic = load_param<std::string>("local_map/cloud_sub_topic",
                                                                "/fastlio/registered_cloud");
    local_cloud_sub_ = nh_.subscribe<sensor_msgs::PointCloud2>(
      local_cloud_sub_topic, 1, &MapServerNode::local_cloud_callback, this
    );

    esdf_max_distance_ = load_param<double>("local_map/esdf/max_distance", 2.0);
    esdf_marker_max_dist_ = load_param<double>("local_map/esdf/marker_max_dist", 2.5);
    if (!(esdf_max_distance_ > 0.0))
    {
      throw std::invalid_argument("map_server: local_map/esdf/max_distance must be positive");
    }
    if (!(esdf_marker_max_dist_ > 0.0))
    {
      throw std::invalid_argument("map_server: local_map/esdf/marker_max_dist must be positive");
    }
    std::string esdf_pub_topic = load_param<std::string>("local_map/esdf/pub_topic",
                                                         "/dx_map_server/esdf");
    esdf_pub_ = nh_.advertise<dx_map_server::EsdfMap>(esdf_pub_topic, 1, /*latch=*/true);

    std::string segment_crosses_obstacle_service = load_param<std::string>(
      "services/segment_crosses_obstacle", "/dx_map_server/segment_crosses_obstacle");
    segment_crosses_obstacle_srv_ = nh_.advertiseService(
      segment_crosses_obstacle_service, &MapServerNode::segmentCrossesObstacleCallback, this);

    const std::string set_virtual_wall_service = load_param<std::string>(
      "services/set_virtual_wall", "/dx_map_server/set_virtual_wall");
    set_virtual_wall_srv_ = nh_.advertiseService(
      set_virtual_wall_service, &MapServerNode::setVirtualWallCallback, this);

    const std::string check_hole_blocked_service = load_param<std::string>(
      "services/check_hole_blocked", "/dx_map_server/check_hole_blocked");
    check_hole_blocked_srv_ = nh_.advertiseService(
      check_hole_blocked_service, &MapServerNode::checkHoleBlockedCallback, this);
    hole_blocked_ratio_threshold_ = load_param<double>(
      "services/hole_blocked_ratio_threshold", 0.5);
    if (!(hole_blocked_ratio_threshold_ > 0.0 && hole_blocked_ratio_threshold_ <= 1.0))
    {
      throw std::invalid_argument(
        "map_server: services/hole_blocked_ratio_threshold must be in (0, 1]");
    }

    update_resolution_dependent_params();

    // 静态 ESDF 在 main 里已经建好，这里发第一帧。
    publish_esdf(ros::Time::now());
    ROS_INFO("Published initial ESDF (max_distance=%.2f m)", esdf_max_distance_);
  }

  void MapServerNode::update_resolution_dependent_params()
  {
    local_inflation_params_.resolution = map_resolution_;
    min_points_per_cell_ = map_utils::minimum_density_count(
      local_map_params_.min_projected_point_density_per_m2,
      map_resolution_
    );
    min_obstacle_cluster_cells_ = map_utils::minimum_area_cells(
      local_map_params_.min_obstacle_cluster_area_m2,
      map_resolution_
    );
    const int morph_kernel_size = map_utils::morphology_kernel_size(
      tracker_params_.morph_close_radius_m,
      map_resolution_
    );
    const int morph_radius_cells = morph_kernel_size / 2;
    const int tracking_component_cells = map_utils::minimum_area_cells(
      tracker_params_.min_tracking_component_area_m2,
      map_resolution_
    );
    const int local_grid_size = map_utils::centered_extent_cells(
      tracker_params_.local_grid_extent_m,
      map_resolution_
    );
    ROS_INFO(
      "Resolution-dependent parameters: resolution=%.3f m/cell, min_points=%d/cell, "
      "obstacle_cluster=%d cells, min_thickness=%.3f m, morph_close=%d cells (%dx%d), "
      "tracking_component=%d cells, local_grid=%dx%d",
      map_resolution_,
      min_points_per_cell_,
      min_obstacle_cluster_cells_,
      local_map_params_.min_obstacle_column_thickness_m,
      morph_radius_cells,
      morph_kernel_size,
      morph_kernel_size,
      tracking_component_cells,
      local_grid_size,
      local_grid_size
    );
  }

  /**@brief 查询 map 系下两点连线是否穿过障碍物。
   *
   * 用 Amanatides-Woo 体素遍历枚举线段经过的所有格子，逐格查占据。
   * 地图范围外一律按障碍处理，与静态层「未知(-1)视为障碍」的约定保持一致。
   * **/
  bool MapServerNode::segmentCrossesObstacleCallback(
    dx_map_server::SegmentCrossesObstacle::Request& req,
    dx_map_server::SegmentCrossesObstacle::Response& res)
  {
    bool crosses = false;
    const bool completed = forEachCellOnSegment(
      req.x1, req.y1, req.x2, req.y2,
      [&](int x, int y) {
        if (!grid_.in_bounds(x, y)
          || esdf_map_.GetOccupancy(Eigen::Vector2i(x, y)) != 0)
        {
          crosses = true;
          return false;
        }
        return true;
      });
    res.crosses_obstacle = crosses || !completed;
    return true;
  }

  bool MapServerNode::checkHoleBlockedCallback(
    dx_map_server::CheckHoleBlocked::Request& req,
    dx_map_server::CheckHoleBlocked::Response& res)
  {
    res.valid = false;
    res.blocked = false;
    res.occupancy_ratio = 0.0;
    res.occupied_cells = 0;
    res.total_cells = 0;

    std::array<std::array<double, 2>, 4> vertices{};
    double centroid_x = 0.0;
    double centroid_y = 0.0;
    for (size_t i = 0; i < vertices.size(); ++i)
    {
      const double x = static_cast<double>(req.vertices[i].x);
      const double y = static_cast<double>(req.vertices[i].y);
      if (!std::isfinite(x) || !std::isfinite(y))
      {
        return true;
      }
      vertices[i] = {x, y};
      centroid_x += x;
      centroid_y += y;
    }
    centroid_x /= static_cast<double>(vertices.size());
    centroid_y /= static_cast<double>(vertices.size());

    std::sort(vertices.begin(), vertices.end(),
      [centroid_x, centroid_y](const auto& lhs, const auto& rhs) {
        const double lhs_angle = std::atan2(lhs[1] - centroid_y, lhs[0] - centroid_x);
        const double rhs_angle = std::atan2(rhs[1] - centroid_y, rhs[0] - centroid_x);
        return lhs_angle < rhs_angle;
      });

    double twice_area = 0.0;
    double min_x = vertices[0][0];
    double max_x = vertices[0][0];
    double min_y = vertices[0][1];
    double max_y = vertices[0][1];
    for (size_t i = 0; i < vertices.size(); ++i)
    {
      const size_t j = (i + 1) % vertices.size();
      twice_area += vertices[i][0] * vertices[j][1] - vertices[j][0] * vertices[i][1];
      min_x = std::min(min_x, vertices[i][0]);
      max_x = std::max(max_x, vertices[i][0]);
      min_y = std::min(min_y, vertices[i][1]);
      max_y = std::max(max_y, vertices[i][1]);
    }
    if (std::abs(twice_area) * 0.5 < 1e-9)
    {
      return true;
    }

    constexpr double max_abs_coordinate = 1e6;
    if (min_x < -max_abs_coordinate || max_x > max_abs_coordinate
      || min_y < -max_abs_coordinate || max_y > max_abs_coordinate)
    {
      return true;
    }

    const int min_cell_x = grid_.cell_x(min_x);
    const int max_cell_x = grid_.cell_x(max_x);
    const int min_cell_y = grid_.cell_y(min_y);
    const int max_cell_y = grid_.cell_y(max_y);
    const long long bbox_cells =
      static_cast<long long>(max_cell_x - min_cell_x + 1)
      * static_cast<long long>(max_cell_y - min_cell_y + 1);
    const long long map_cells = static_cast<long long>(map_size_x_) * map_size_y_;
    if (bbox_cells > 4 * map_cells)
    {
      return true;
    }

    int total_cells = 0;
    int occupied_cells = 0;
    for (int cell_y = min_cell_y; cell_y <= max_cell_y; ++cell_y)
    {
      for (int cell_x = min_cell_x; cell_x <= max_cell_x; ++cell_x)
      {
        const double center_x = grid_.world_x(cell_x);
        const double center_y = grid_.world_y(cell_y);
        bool inside = false;
        for (size_t i = 0, j = vertices.size() - 1; i < vertices.size(); j = i++)
        {
          const double xi = vertices[i][0];
          const double yi = vertices[i][1];
          const double xj = vertices[j][0];
          const double yj = vertices[j][1];
          if (((yi > center_y) != (yj > center_y))
            && (center_x < xj + (xi - xj) * (center_y - yj) / (yi - yj)))
          {
            inside = !inside;
          }
        }
        if (!inside)
        {
          continue;
        }
        ++total_cells;
        if (!grid_.in_bounds(cell_x, cell_y)
          || esdf_map_.GetOccupancy(Eigen::Vector2i(cell_x, cell_y)) != 0)
        {
          ++occupied_cells;
        }
      }
    }

    if (total_cells == 0)
    {
      return true;
    }

    res.valid = true;
    res.occupied_cells = occupied_cells;
    res.total_cells = total_cells;
    res.occupancy_ratio = static_cast<double>(occupied_cells) / static_cast<double>(total_cells);
    res.blocked = res.occupancy_ratio > hole_blocked_ratio_threshold_;
    return true;
  }

  bool MapServerNode::setVirtualWallCallback(
    rm_msgs::SetVirtualWall::Request& req,
    rm_msgs::SetVirtualWall::Response& res)
  {
    res.success = false;
    std::vector<std::pair<int, int>> cells;
    const bool completed = forEachCellOnSegment(
      req.start.x, req.start.y, req.end.x, req.end.y,
      [&](int x, int y) {
        if (grid_.in_bounds(x, y))
        {
          cells.emplace_back(x, y);
        }
        return true;
      });
    if (!completed || cells.empty())
    {
      return true;
    }

    const uint8_t value = static_cast<uint8_t>(req.enable ? 255 : 0);
    for (const auto& [x, y] : cells)
    {
      virtual_wall_mask_.ptr<uint8_t>(y)[x] = value;
    }

    cv::Mat wall_merged;
    cv::bitwise_or(current_observed_mask_, virtual_wall_mask_, wall_merged);
    apply_esdf_delta(wall_merged);
    publish_esdf(ros::Time::now());
    res.success = true;
    return true;
  }

  bool MapServerNode::forEachCellOnSegment(
    double x1, double y1, double x2, double y2,
    const std::function<bool(int, int)>& fn) const
  {
    const double gx1 = (x1 - grid_.origin_x) / grid_.resolution;
    const double gy1 = (y1 - grid_.origin_y) / grid_.resolution;
    const double gx2 = (x2 - grid_.origin_x) / grid_.resolution;
    const double gy2 = (y2 - grid_.origin_y) / grid_.resolution;

    constexpr double k_max_grid_coordinate = 1.0e9;
    if (!std::isfinite(gx1) || !std::isfinite(gy1)
      || !std::isfinite(gx2) || !std::isfinite(gy2)
      || std::abs(gx1) > k_max_grid_coordinate || std::abs(gy1) > k_max_grid_coordinate
      || std::abs(gx2) > k_max_grid_coordinate || std::abs(gy2) > k_max_grid_coordinate)
    {
      return false;
    }

    int cell_x = static_cast<int>(std::floor(gx1));
    int cell_y = static_cast<int>(std::floor(gy1));
    const int cell_x_end = static_cast<int>(std::floor(gx2));
    const int cell_y_end = static_cast<int>(std::floor(gy2));

    const double delta_x = gx2 - gx1;
    const double delta_y = gy2 - gy1;
    int step_x = 0;
    int step_y = 0;
    double t_max_x = INFINITY;
    double t_max_y = INFINITY;
    double t_delta_x = INFINITY;
    double t_delta_y = INFINITY;

    if (delta_x > 0.0)
    {
      step_x = 1;
      t_delta_x = 1.0 / delta_x;
      t_max_x = (std::floor(gx1) + 1.0 - gx1) / delta_x;
    }
    else if (delta_x < 0.0)
    {
      step_x = -1;
      t_delta_x = -1.0 / delta_x;
      t_max_x = (std::floor(gx1) - gx1) / delta_x;
    }
    if (delta_y > 0.0)
    {
      step_y = 1;
      t_delta_y = 1.0 / delta_y;
      t_max_y = (std::floor(gy1) + 1.0 - gy1) / delta_y;
    }
    else if (delta_y < 0.0)
    {
      step_y = -1;
      t_delta_y = -1.0 / delta_y;
      t_max_y = (std::floor(gy1) - gy1) / delta_y;
    }

    const int max_iterations = map_size_x_ + map_size_y_ + 2;
    for (int iteration = 0; iteration < max_iterations; ++iteration)
    {
      if (!fn(cell_x, cell_y))
      {
        return false;
      }
      if (cell_x == cell_x_end && cell_y == cell_y_end)
      {
        return true;
      }
      if (t_max_x < t_max_y)
      {
        cell_x += step_x;
        t_max_x += t_delta_x;
      }
      else
      {
        cell_y += step_y;
        t_max_y += t_delta_y;
      }
    }
    return false;
  }

  void MapServerNode::timer_callback()
  {
    if (enable_debug_)
    {
      if (global_point_cloud_)
      {
        pub_cloud(*global_point_cloud_, ros::Time::now(), debug_global_cloud_pub_);
      }
    }
  }

  void MapServerNode::local_cloud_callback(const sensor_msgs::PointCloud2::ConstPtr& msg)
  {
    if (bypass_dynamic_obstacle_)
    {
      current_observed_mask_.setTo(0);
      esdf_obstacle_hold_counts_.setTo(0);
      apply_esdf_delta(virtual_wall_mask_);
      publish_esdf(msg->header.stamp);
      dx_map_server::CostMaps cm;
      cm.prediction_dt = tracker_params_.prediction_dt;
      cm.maps.resize(1);
      fill_occupancy_grid(cv::Mat::zeros(map_size_y_, map_size_x_, CV_8UC1), msg->header.stamp, cm.maps[0]); //生成全0代价图
      local_cost_maps_pub_.publish(cm);
      return;
    }

    // 预处理点云，累积并下采样
    local_map_cloud_queue_.push_front(preprocess_cloud(msg)); //累积点云
    if (local_map_cloud_queue_.size() > local_map_params_.cloud_accumulate_frames) //超过设定的累积点云帧数就将最旧的弹出
    {
      local_map_cloud_queue_.pop_back();
    }
    PointCloud::Ptr accumulated(new PointCloud);
    for (const auto& cloud : local_map_cloud_queue_)
    {
      *accumulated += *cloud;
      if (accumulated->header.frame_id.empty())
      {
        accumulated->header.frame_id = cloud->header.frame_id;
      }
    }
    if (local_map_params_.downsample_voxel_size > 0.0 && !accumulated->empty()) //做降采样操作
    {
      PointCloud::Ptr downsampled(new PointCloud);
      pcl::VoxelGrid<PointT> voxel_grid;
      voxel_grid.setInputCloud(accumulated);
      const float leaf_size = static_cast<float>(local_map_params_.downsample_voxel_size);
      voxel_grid.setLeafSize(leaf_size, leaf_size, leaf_size);
      voxel_grid.filter(*downsampled);
      accumulated = downsampled;
    }

    // 先提取动态障碍物点，再进行离群点过滤
    PointCloud dynamic_points;
    if (global_kdtree_) //有全局点云的情况
    {
      dynamic_points = extract_dynamic_points_with_global_map(*accumulated);
    }
    else if (local_map_params_.without_global_cloud.use_patchworkpp && patchworkpp_)
    {
      dynamic_points = extract_dynamic_points_with_patchworkpp(*accumulated);
    }
    else
    {
      dynamic_points = extract_dynamic_points_without_global_map(*accumulated);
    }
    const PointCloud denoised_dynamic_points = remove_statistical_outliers(dynamic_points); //经过离群点去除之后的点云

    // 动态障碍物分析
    cv::Mat obstacle_mask = create_obstacle_mask(denoised_dynamic_points); //障碍物掩模
    cv::Mat local_cost_map = map_utils::inflate_cost_map_bounded(
      obstacle_mask, local_inflation_params_
    ); //按照代价膨胀，做成本地代价地图
    cv::Mat merged_mask = obstacle_mask.clone(); //ESDF 用：当前观测 + 预测可达区域

    // 根据当前模式（是否有全局点云）选择 prediction 开关
    const bool use_prediction = global_kdtree_
                                  ? local_map_params_.with_global_cloud.enable_prediction
                                  : local_map_params_.without_global_cloud.enable_prediction;

    if (use_prediction)
    {
      // 目标跟踪预测。跟踪器与渲染器共享地图几何与 prediction_steps，一并惰性构造。
      if (!object_tracker_)
      {
        object_tracker_ = std::make_unique<ObjectTracker>(map_size_x_, map_size_y_, map_resolution_, tracker_params_); //创建跟踪器
        prediction_renderer_ = std::make_unique<PredictionCostMapRenderer>(
          map_size_x_, map_size_y_, tracker_params_.prediction_steps, local_inflation_params_
        );
        last_tracker_update_time_ = ros::Time::now();
      }
      const ros::Time now_time = ros::Time::now();
      double dt = std::clamp((now_time - last_tracker_update_time_).toSec(), 0.01, 0.5);
      last_tracker_update_time_ = now_time;

      const auto tracker_update_begin = std::chrono::steady_clock::now();
      auto prediction_result = object_tracker_->update(obstacle_mask, dt); //障碍物掩模传入并执行预测
      const auto tracker_update_end = std::chrono::steady_clock::now();

      // 静态层只膨胀一次；每条运动航迹的局部形状只膨胀一次，再平移合成各预测帧。
      const auto tracker_render_begin = std::chrono::steady_clock::now();
      const std::vector<cv::Mat> future_cost_maps = prediction_renderer_->render( //创建未来几帧的代价地图
        prediction_result
      );
      const auto tracker_render_end = std::chrono::steady_clock::now();

      prediction_renderer_->merge_predictions_into(merged_mask, prediction_result);

      ROS_DEBUG(
        "ObjectTracker timing: update=%.3f ms, render=%.3f ms, tracks=%zu, motion_tracks=%zu, fallback_cells=%d, obstacle_cells=%d, dt=%.3f s",
        std::chrono::duration<double, std::milli>(tracker_update_end - tracker_update_begin).count(),
        std::chrono::duration<double, std::milli>(tracker_render_end - tracker_render_begin).count(),
        object_tracker_->track_count(),
        prediction_result.motion_predictions.size(),
        cv::countNonZero(prediction_result.static_fallback_mask),
        cv::countNonZero(obstacle_mask),
        dt
      );

      // 打包发布代价地图序列（含预测帧）
      dx_map_server::CostMaps cm;
      cm.prediction_dt = tracker_params_.prediction_dt;
      cm.maps.resize(future_cost_maps.size() + 1);
      fill_occupancy_grid(local_cost_map, msg->header.stamp, cm.maps[0]);
      for (size_t i = 0; i < future_cost_maps.size(); i++)
      {
        fill_occupancy_grid(future_cost_maps[i], msg->header.stamp, cm.maps[i + 1]);
      }
      local_cost_maps_pub_.publish(cm);
    }
    else
    {
      // 无预测：直接发布当前帧代价地图
      dx_map_server::CostMaps cm;
      cm.prediction_dt = tracker_params_.prediction_dt;
      cm.maps.resize(1);
      fill_occupancy_grid(local_cost_map, msg->header.stamp, cm.maps[0]);
      local_cost_maps_pub_.publish(cm);
      merged_mask = apply_obstacle_hold(obstacle_mask);
    }

    merged_mask.copyTo(current_observed_mask_);
    cv::bitwise_or(merged_mask, virtual_wall_mask_, merged_mask);
    apply_esdf_delta(merged_mask);
    publish_esdf(msg->header.stamp); //发布esdf地图

    // 调试信息发布
    if (enable_debug_)
    {
      pub_cloud(denoised_dynamic_points, msg->header.stamp, debug_dynamic_points_pub_);
      pub_cloud(*accumulated, msg->header.stamp, debug_accumulated_cloud_pub_);
    }
  }

  /**@brief 预处理点云，并返回符合要求的落入roi之内的点云
   *@return 落入roi之内的点云
   * **/
  PointCloud::Ptr MapServerNode::preprocess_cloud(const sensor_msgs::PointCloud2::ConstPtr& msg) const
  {
    PointCloud::Ptr preprocessed(new PointCloud);

    // 查找x, y, z字段的偏移量，确定data中xyz数据的位置索引
    size_t offset_x = static_cast<size_t>(-1), offset_y = static_cast<size_t>(-1), offset_z = static_cast<size_t>(-1);
    for (const auto& field : msg->fields)
    {
      if (field.name == "x") offset_x = field.offset;
      else if (field.name == "y") offset_y = field.offset;
      else if (field.name == "z") offset_z = field.offset;
    }
    if (offset_x == static_cast<size_t>(-1) || offset_y == static_cast<size_t>(-1) || offset_z == static_cast<size_t>(-
      1))
    {
      ROS_WARN("PointCloud2 missing x/y/z fields");
      return preprocessed;
    }

    // 获取点云到map的变换（用于后续与全局点云对齐/做代价图）
    Eigen::Isometry3d cloud_to_map;
    try
    {
      cloud_to_map = utils::convert_to<Eigen::Isometry3d>(
        tf_buffer_->lookupTransform(map_frame_, msg->header.frame_id, ros::Time(0)).transform
      );
    }
    catch (const std::exception& ex)
    {
      ROS_WARN("Failed to lookup %s to %s: %s",
               msg->header.frame_id.c_str(), map_frame_.c_str(), ex.what());
      return preprocessed;
    }

    // 使用重力对齐系 (z轴竖直) 来做ROI判定
    Eigen::Isometry3d cloud_to_imu_world;
    try
    {
      cloud_to_imu_world = utils::convert_to<Eigen::Isometry3d>(
        tf_buffer_->lookupTransform(gravity_frame_, msg->header.frame_id, ros::Time(0)).transform
      );
    }
    catch (const std::exception& ex)
    {
      ROS_WARN("Failed to lookup %s to %s: %s",
               msg->header.frame_id.c_str(), gravity_frame_.c_str(), ex.what());
      return preprocessed;
    }

    Eigen::Vector3d lidar_pos_imu_world;
    try
    {
      lidar_pos_imu_world = utils::convert_to<Eigen::Isometry3d>(
        tf_buffer_->lookupTransform(gravity_frame_, roi_reference_frame_, ros::Time(0)).transform
      ).translation().head<3>();
      // 原实现：ROI 圆心固定在雷达上
      // lidar_pos_imu_world = utils::convert_to<Eigen::Isometry3d>(
      //   tf_buffer_->lookupTransform(gravity_frame_, lidar_frame_, ros::Time(0)).transform
      // ).translation().head<3>();
    }
    catch (const std::exception& ex)
    {
      ROS_WARN("Failed to lookup %s to %s: %s",
               roi_reference_frame_.c_str(), gravity_frame_.c_str(), ex.what());
      // 原实现：
      // ROS_WARN("Failed to lookup %s to %s: %s",
      //          lidar_frame_.c_str(), gravity_frame_.c_str(), ex.what());
      return preprocessed;
    }

    preprocessed->header.frame_id = map_frame_;

    // 遍历点云，过滤并转换点
    const size_t point_step = msg->point_step; //每个点在data里面所占的字节数
    const size_t num_points = msg->width * msg->height;
    const uint8_t* data_ptr = msg->data.data();
    for (size_t i = 0; i < num_points; i++)
    {
      const Eigen::Vector3d pt_cloud(
        *reinterpret_cast<const float*>(data_ptr + offset_x),
        *reinterpret_cast<const float*>(data_ptr + offset_y),
        *reinterpret_cast<const float*>(data_ptr + offset_z)
      );

      const Eigen::Vector3d pt_map = cloud_to_map * pt_cloud;
      const Eigen::Vector3d pt_imu_world = cloud_to_imu_world * pt_cloud;
      const Eigen::Vector3d pt_rel = pt_imu_world - lidar_pos_imu_world;
      const double distance_xy = std::hypot(pt_rel.x(), pt_rel.y());
      if (local_map_params_.roi_xy_radius_min < distance_xy && distance_xy < local_map_params_.roi_xy_radius_max &&
        local_map_params_.roi_z_min < pt_rel.z() && pt_rel.z() < local_map_params_.roi_z_max)
      {
        preprocessed->emplace_back(
          static_cast<float>(pt_map.x()),
          static_cast<float>(pt_map.y()),
          static_cast<float>(pt_map.z())
        );
      } //将落入roi的点加入到preprocessed中
      data_ptr += point_step;
    }
    if (roi_marker_enable_)
    {
      publish_roi_marker(lidar_pos_imu_world, msg->header.stamp);
    }
    return preprocessed;
  }

  PointCloud MapServerNode::filter_points_with_roi(const PointCloud& cloud) const
  {
    PointCloud filtered;
    if (cloud.empty())
    {
      return filtered;
    }

    const std::string& cloud_frame = cloud.header.frame_id;
    if (cloud_frame.empty())
    {
      ROS_WARN("Failed to lookup ROI transform: input cloud has empty frame_id");
      return filtered;
    }

    Eigen::Isometry3d cloud_to_gravity;
    Eigen::Vector3d roi_origin_imu_world;
    try
    {
      cloud_to_gravity = utils::convert_to<Eigen::Isometry3d>(
        tf_buffer_->lookupTransform(gravity_frame_, cloud_frame, ros::Time(0)).transform
      );
      roi_origin_imu_world = utils::convert_to<Eigen::Isometry3d>(
        tf_buffer_->lookupTransform(gravity_frame_, roi_reference_frame_, ros::Time(0)).transform
      ).translation().head<3>();
    }
    catch (const std::exception& ex)
    {
      ROS_WARN("Failed to lookup ROI transform from '%s': %s", cloud_frame.c_str(), ex.what());
      return filtered;
    }

    filtered.header.frame_id = cloud_frame;
    filtered.points.reserve(cloud.points.size());
    for (const auto& point : cloud.points)
    {
      const Eigen::Vector3d point_vec(point.x, point.y, point.z);
      const Eigen::Vector3d rel = cloud_to_gravity * point_vec - roi_origin_imu_world;
      const double distance_xy = std::hypot(rel.x(), rel.y());
      if (local_map_params_.roi_xy_radius_min < distance_xy && distance_xy < local_map_params_.roi_xy_radius_max &&
        local_map_params_.roi_z_min < rel.z() && rel.z() < local_map_params_.roi_z_max)
      {
        filtered.push_back(point);
      }
    }
    return filtered;
  }

  /**@brief 将当前点云与全局点云做比较，获取离群点（动态点）
   *@param cloud 当前点云
   *@return 离群点（动态点）
   * **/
  PointCloud MapServerNode::extract_dynamic_points_with_global_map(const PointCloud& cloud) const
  {
    PointCloud dynamic_points;
    dynamic_points.header.frame_id = cloud.header.frame_id;
    const double distance_sq_threshold = local_map_params_.with_global_cloud.distance_threshold * local_map_params_.
      with_global_cloud.distance_threshold;
    std::vector<int> indices(1);
    std::vector<float> sq_dists(1);
    dynamic_points.points.reserve(cloud.size());
    for (const auto& point : cloud.points)
    {
      const int found = global_kdtree_->nearestKSearch(point, 1, indices, sq_dists);
      if (found > 0 && static_cast<double>(sq_dists[0]) > distance_sq_threshold)
      {
        dynamic_points.push_back(point);
      }
    }
    return dynamic_points;
  }

  /**@brief 统计离群点去除
   *@param cloud 点云
   *@return 去除离群点之后的点云
   * **/
  PointCloud MapServerNode::remove_statistical_outliers(const PointCloud& cloud) const
  {
    PointCloud filtered;
    if (cloud.empty())
    {
      return filtered;
    }

    const int knn = std::max(1, local_map_params_.sor_num_neighbors);
    if (cloud.size() < static_cast<size_t>(knn) + 1)
    {
      return cloud;
    }

    PointCloud::Ptr cloud_ptr(new PointCloud(cloud));
    pcl::StatisticalOutlierRemoval<PointT> sor;
    sor.setInputCloud(cloud_ptr);
    sor.setMeanK(knn);
    sor.setStddevMulThresh(local_map_params_.sor_std_mul);
    sor.filter(filtered);
    return filtered;
  }

  PointCloud MapServerNode::extract_dynamic_points_with_patchworkpp(
    const PointCloud& cloud)
  {
    PointCloud dynamic_points;
    dynamic_points.header.frame_id = cloud.header.frame_id;
    if (cloud.empty())
    {
      return dynamic_points;
    }
    if (!patchworkpp_)
    {
      return extract_dynamic_points_without_global_map(cloud);
    }

    const std::string& cloud_frame = cloud.header.frame_id;
    if (cloud_frame.empty())
    {
      ROS_WARN("Failed to lookup patchworkpp transform: input cloud has empty frame_id");
      return extract_dynamic_points_without_global_map(cloud);
    }

    Eigen::Isometry3d cloud_to_gravity;
    Eigen::Vector3d lidar_origin_gravity;
    try
    {
      cloud_to_gravity = utils::convert_to<Eigen::Isometry3d>(
        tf_buffer_->lookupTransform(gravity_frame_, cloud_frame, ros::Time(0)).transform
      );
      lidar_origin_gravity = utils::convert_to<Eigen::Isometry3d>(
        tf_buffer_->lookupTransform(gravity_frame_, lidar_frame_, ros::Time(0)).transform
      ).translation().head<3>();
    }
    catch (const std::exception& ex)
    {
      ROS_WARN("Failed to lookup patchworkpp transform from '%s': %s", cloud_frame.c_str(), ex.what());
      return extract_dynamic_points_without_global_map(cloud);
    }

    Eigen::MatrixXf input(static_cast<Eigen::Index>(cloud.size()), 3);
    for (size_t i = 0; i < cloud.size(); ++i)
    {
      const pcl::PointXYZ& point = cloud.points[i];
      const Eigen::Vector3d rel = cloud_to_gravity * Eigen::Vector3d(point.x, point.y, point.z) - lidar_origin_gravity;
      input.row(static_cast<Eigen::Index>(i)) << static_cast<float>(rel.x()),
                                                 static_cast<float>(rel.y()),
                                                 static_cast<float>(rel.z());
    }

    patchworkpp_->estimateGround(input);

    const Eigen::VectorXi nonground_indices = patchworkpp_->getNongroundIndices();
    dynamic_points.points.reserve(static_cast<size_t>(nonground_indices.size()));
    for (Eigen::Index i = 0; i < nonground_indices.size(); ++i)
    {
      const int idx = nonground_indices(i);
      if (idx < 0 || static_cast<size_t>(idx) >= cloud.size())
      {
        continue;
      }
      dynamic_points.push_back(cloud.points[static_cast<size_t>(idx)]);
    }

    return dynamic_points;
  }

  PointCloud MapServerNode::extract_dynamic_points_without_global_map(
    const PointCloud& cloud) const
  {
    PointCloud dynamic_points;
    dynamic_points.header.frame_id = cloud.header.frame_id;
    if (cloud.empty())
    {
      return dynamic_points;
    }

    const int normal_knn = std::max(5, local_map_params_.without_global_cloud.normal_num_neighbors);
    if (cloud.size() < static_cast<size_t>(normal_knn))
    {
      return dynamic_points;
    }

    PointCloud::Ptr cloud_ptr(new PointCloud(cloud));
    pcl::search::KdTree<PointT>::Ptr tree(new pcl::search::KdTree<PointT>);
    tree->setInputCloud(cloud_ptr);
    pcl::NormalEstimation<PointT, pcl::Normal> normal_estimator;
    normal_estimator.setInputCloud(cloud_ptr);
    normal_estimator.setSearchMethod(tree);
    normal_estimator.setKSearch(normal_knn);
    pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);
    normal_estimator.compute(*normals);
    if (normals->size() != cloud.size())
    {
      return dynamic_points;
    }

    const double max_abs_nz = std::clamp(local_map_params_.without_global_cloud.vertical_normal_abs_z_max, 0.0, 1.0);
    dynamic_points.points.reserve(cloud.size());
    for (size_t i = 0; i < cloud.size(); i++)
    {
      const pcl::Normal& normal = normals->points[i];
      const Eigen::Vector3d normal_vec(normal.normal_x, normal.normal_y, normal.normal_z);
      if (!normal_vec.allFinite() || normal_vec.norm() < 1e-6)
      {
        continue;
      }
      if (std::abs(normal_vec.z()) <= max_abs_nz)
      {
        dynamic_points.push_back(cloud.points[i]);
      }
    }

    return dynamic_points;
  }

  // 逐格点数阈值只做单元格内的时间/密度判定，无法区分“成片的障碍物”与“散落的噪声格”。
  // 后续的膨胀与目标跟踪都按连通域组织工作量，因此在这里把不具备空间连续性的格子剔除。
  /**@brief 创建障碍物掩模，并去除小区域
   *@param dynamic_points 输入的动态点
   *@return 障碍物掩模
   * **/
  cv::Mat MapServerNode::create_obstacle_mask(const PointCloud& dynamic_points) const
  {
    cv::Mat counts = cv::Mat::zeros(map_size_y_, map_size_x_, CV_32SC1);
    cv::Mat mask = cv::Mat::zeros(map_size_y_, map_size_x_, CV_8UC1);
    cv::Mat z_min(map_size_y_, map_size_x_, CV_64FC1, cv::Scalar(std::numeric_limits<double>::infinity()));
    cv::Mat z_max(map_size_y_, map_size_x_, CV_64FC1, cv::Scalar(-std::numeric_limits<double>::infinity()));
    for (const auto& pt : dynamic_points.points)
    {
      const double px = static_cast<double>(pt.x);
      const double py = static_cast<double>(pt.y);
      const double pz = static_cast<double>(pt.z);
      if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;
      const int map_x = grid_.cell_x(px);
      const int map_y = grid_.cell_y(py);
      if (!grid_.in_bounds(map_x, map_y)) continue;

      int& cell = counts.at<int>(map_y, map_x);
      if (cell < min_points_per_cell_) ++cell;

      double& cell_z_min = z_min.at<double>(map_y, map_x);
      double& cell_z_max = z_max.at<double>(map_y, map_x);
      cell_z_min = std::min(cell_z_min, pz);
      cell_z_max = std::max(cell_z_max, pz);

      if (cell >= min_points_per_cell_ &&
          cell_z_max - cell_z_min >= local_map_params_.min_obstacle_column_thickness_m)
      {
        mask.at<uint8_t>(map_y, map_x) = 255;
      }
    }
    if (min_obstacle_cluster_cells_ <= 1) return mask;

    cv::Mat labels; //每个像素的归属标签，与mask同尺寸
    cv::Mat stats; //每个连通域的状态，大小为label_count * 5,五列为不同的状态
    cv::Mat centroids; //每个连通域的质心，大小为label_count * 2
    const int label_count = cv::connectedComponentsWithStats(
      mask, labels, stats, centroids, 8, CV_32S
    );
    // 面积过滤而非形态学开运算：开运算会侵蚀细长的真实障碍物，而面积判定只针对
    // 孤立小斑块，语义上正好对应“不具备空间连续性”。
    std::vector<uint8_t> label_kept(static_cast<size_t>(std::max(1, label_count)), 0);
    bool dropped_any = false; //是否滤除了一些小斑块
    for (int label = 1; label < label_count; label++) //做面积过滤
    {
      const bool kept = stats.at<int>(label, cv::CC_STAT_AREA)
        >= min_obstacle_cluster_cells_;
      label_kept[static_cast<size_t>(label)] = kept ? 1 : 0;
      dropped_any = dropped_any || !kept;
    }
    if (!dropped_any) return mask;

    for (int y = 0; y < map_size_y_; y++) //执行删除操作
    {
      const int* label_row = labels.ptr<int>(y);
      uint8_t* mask_row = mask.ptr<uint8_t>(y);
      for (int x = 0; x < map_size_x_; x++)
      {
        if (!label_kept[static_cast<size_t>(label_row[x])]) mask_row[x] = 0;
      }
    }
    return mask;
  }

  cv::Mat MapServerNode::apply_obstacle_hold(const cv::Mat& mask)
  {
    if (obstacle_hold_frames_ <= 0)
    {
      return mask.clone();
    }
    if (esdf_obstacle_hold_counts_.size() != mask.size())
    {
      esdf_obstacle_hold_counts_ = cv::Mat::zeros(mask.size(), CV_32SC1);
    }

    cv::Mat held = cv::Mat::zeros(mask.size(), CV_8UC1);
    for (int y = 0; y < mask.rows; ++y)
    {
      const uint8_t* mask_row = mask.ptr<uint8_t>(y);
      int* count_row = esdf_obstacle_hold_counts_.ptr<int>(y);
      uint8_t* held_row = held.ptr<uint8_t>(y);
      for (int x = 0; x < mask.cols; ++x)
      {
        if (mask_row[x] != 0)
        {
          count_row[x] = obstacle_hold_frames_;
        }
        else if (count_row[x] > 0)
        {
          --count_row[x];
        }
        if (count_row[x] > 0) held_row[x] = 255;
      }
    }
    return held;
  }

  /**@brief 把本帧合并掩码与上一帧做差，只对变化格增量更新 ESDF。
   *
   * 静态障碍格只允许置占据、不允许释放，否则贴着墙走过的动态障碍会把墙擦掉。
   * **/
  void MapServerNode::apply_esdf_delta(const cv::Mat& merged_mask)
  {
    const auto time_begin = std::chrono::steady_clock::now();
    if (merged_mask.type() != CV_8UC1
      || merged_mask.cols != map_size_x_
      || merged_mask.rows != map_size_y_)
    {
      ROS_ERROR_THROTTLE(5.0, "ESDF delta: merged mask does not match the map, skipping");
      return;
    }
    if (esdf_last_merged_mask_.size() != merged_mask.size()
      || esdf_last_merged_mask_.type() != CV_8UC1)
    {
      esdf_last_merged_mask_ = cv::Mat::zeros(merged_mask.size(), CV_8UC1);
    }

    int added = 0;
    int released = 0;
    int guarded = 0;

    for (int y = 0; y < merged_mask.rows; ++y)
    {
      const uint8_t* merged_row = merged_mask.ptr<uint8_t>(y);
      const uint8_t* last_row = esdf_last_merged_mask_.ptr<uint8_t>(y);
      const uint8_t* static_row = esdf_static_mask_.ptr<uint8_t>(y);
      for (int x = 0; x < merged_mask.cols; ++x)
      {
        const bool now_occupied = merged_row[x] != 0;
        if (now_occupied == (last_row[x] != 0)) continue;

        if (!now_occupied && static_row[x] != 0)
        {
          ++guarded;
          continue;
        }

        esdf_map_.SetOccupancy(Eigen::Vector2i(x, y), now_occupied ? 1 : 0);
        if (now_occupied) ++added;
        else ++released;
      }
    }

    const auto time_diff_end = std::chrono::steady_clock::now();

    if (added > 0 || released > 0)
    {
      esdf_map_.UpdateOccupancy(true);
      esdf_map_.UpdateESDF();
    }

    const auto time_update_end = std::chrono::steady_clock::now();
    merged_mask.copyTo(esdf_last_merged_mask_);

    if (timing_enable_)
    {
      const auto to_ms = [](const auto& a, const auto& b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      ROS_INFO(
        "ESDF delta: added=%d released=%d guarded=%d observed=%d | diff=%.3f ms update=%.3f ms total=%.3f ms",
        added, released, guarded, cv::countNonZero(merged_mask),
        to_ms(time_begin, time_diff_end),
        to_ms(time_diff_end, time_update_end),
        to_ms(time_begin, time_update_end)
      );
    }
    else
    {
      ROS_DEBUG(
        "ESDF delta: added=%d released=%d guarded=%d observed=%d",
        added, released, guarded, cv::countNonZero(merged_mask)
      );
    }
  }

  void MapServerNode::publish_esdf(const ros::Time& stamp)
  {
    if (esdf_static_mask_.empty()) return;
    const auto time_begin = std::chrono::steady_clock::now();

    dx_map_server::EsdfMap msg;
    msg.header.stamp = stamp;
    msg.header.frame_id = map_frame_;
    msg.resolution = static_cast<float>(grid_.resolution);
    msg.origin_x = static_cast<float>(grid_.origin_x);
    msg.origin_y = static_cast<float>(grid_.origin_y);
    msg.width = static_cast<uint32_t>(grid_.width);
    msg.height = static_cast<uint32_t>(grid_.height);
    msg.max_distance = static_cast<float>(esdf_max_distance_);

    msg.distance.resize(static_cast<size_t>(grid_.width) * static_cast<size_t>(grid_.height));
    esdf_map_.CopyDistanceFieldRowMajor(msg.distance.data(), esdf_max_distance_);

    const auto time_export_end = std::chrono::steady_clock::now();
    esdf_pub_.publish(msg);
    const auto time_publish_end = std::chrono::steady_clock::now();

    if (timing_enable_)
    {
      const auto to_ms = [](const auto& a, const auto& b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      ROS_INFO(
        "ESDF publish: export=%.3f ms publish=%.3f ms total=%.3f ms (%zu floats, %.1f KB)",
        to_ms(time_begin, time_export_end),
        to_ms(time_export_end, time_publish_end),
        to_ms(time_begin, time_publish_end),
        msg.distance.size(),
        static_cast<double>(msg.distance.size()) * sizeof(float) / 1024.0
      );
    }

    if (enable_debug_) publish_esdf_marker(stamp);
  }

  void MapServerNode::publish_esdf_marker(const ros::Time& stamp)
  {
    if (esdf_marker_pub_freq_ > 0.0)
    {
      const ros::Time now = ros::Time::now();
      if (!last_esdf_marker_time_.isZero()
        && (now - last_esdf_marker_time_).toSec() < 1.0 / esdf_marker_pub_freq_)
      {
        return;
      }
      last_esdf_marker_time_ = now;
    }

    visualization_msgs::Marker marker;
    esdf_map_.GetSliceMarker(marker, 0, Eigen::Vector4d::Ones(), esdf_marker_max_dist_);
    // GetSliceMarker 把 frame 写死成 "world"，这里必须覆盖。
    marker.header.frame_id = map_frame_;
    marker.header.stamp = stamp;
    esdf_marker_pub_.publish(marker);
  }

  /**@brief 发布 ROI 的线框圆筒。
   *
   * 放在 gravity_frame 里、姿态留 identity —— 该系的 z 轴由 SLAM 对齐到重力方向，
   * 圆筒自动就是竖直的。位置随雷达移动。
   * **/
  void MapServerNode::publish_roi_marker(
    const Eigen::Vector3d& lidar_pos_camera_init, const ros::Time& stamp) const
  {
    visualization_msgs::Marker marker;
    marker.header.frame_id = gravity_frame_;
    marker.header.stamp = stamp;
    marker.ns = "roi";
    marker.id = 0;
    marker.type = visualization_msgs::Marker::LINE_LIST;
    marker.action = visualization_msgs::Marker::ADD;
    marker.pose.orientation.w = 1.0;
    marker.scale.x = 0.03; // 线宽
    marker.color.r = 0.1f;
    marker.color.g = 0.8f;
    marker.color.b = 1.0f;
    marker.color.a = 0.9f;

    const double radius_inner = local_map_params_.roi_xy_radius_min;
    const double radius_outer = local_map_params_.roi_xy_radius_max;
    const double z_bottom = lidar_pos_camera_init.z() + local_map_params_.roi_z_min;
    const double z_top = lidar_pos_camera_init.z() + local_map_params_.roi_z_max;
    constexpr int kSegments = 64;
    constexpr double kTwoPi = 6.283185307179586;

    marker.points.reserve(static_cast<size_t>(kSegments) * 12);
    for (int i = 0; i < kSegments; ++i)
    {
      const double angle_a = kTwoPi * i / kSegments;
      const double angle_b = kTwoPi * (i + 1) / kSegments;
      for (const double radius : {radius_inner, radius_outer})
      {
        const double ax = lidar_pos_camera_init.x() + radius * std::cos(angle_a);
        const double ay = lidar_pos_camera_init.y() + radius * std::sin(angle_a);
        const double bx = lidar_pos_camera_init.x() + radius * std::cos(angle_b);
        const double by = lidar_pos_camera_init.y() + radius * std::sin(angle_b);

        geometry_msgs::Point p;
        p.x = ax; p.y = ay; p.z = z_bottom; marker.points.push_back(p);
        p.x = bx; p.y = by; p.z = z_bottom; marker.points.push_back(p);
        p.x = ax; p.y = ay; p.z = z_top;    marker.points.push_back(p);
        p.x = bx; p.y = by; p.z = z_top;    marker.points.push_back(p);
        p.x = ax; p.y = ay; p.z = z_bottom; marker.points.push_back(p);
        p.x = ax; p.y = ay; p.z = z_top;    marker.points.push_back(p);
      }
    }
    roi_marker_pub_.publish(marker);
  }

  /**@brief 将opencv存储的cost_map转换为nav_msgs::OccupancyGrid形式的数据
   * **/
  void MapServerNode::fill_occupancy_grid(
    const cv::Mat& cost_map,
    const ros::Time& stamp,
    nav_msgs::OccupancyGrid& grid
  ) const
  {
    grid.header.frame_id = map_frame_;
    grid.header.stamp = stamp;
    grid.info.resolution = static_cast<float>(grid_.resolution);
    grid.info.height = static_cast<uint32_t>(grid_.height);
    grid.info.width = static_cast<uint32_t>(grid_.width);
    grid.info.origin.position.x = grid_.origin_x;
    grid.info.origin.position.y = grid_.origin_y;
    grid.info.origin.position.z = 0.0;
    grid.info.origin.orientation.x = 0.0;
    grid.info.origin.orientation.y = 0.0;
    grid.info.origin.orientation.z = 0.0;
    grid.info.origin.orientation.w = 1.0;
    grid.data.assign(cost_map.begin<uint8_t>(), cost_map.end<uint8_t>());
  }

  void MapServerNode::pub_cloud(
    const PointCloud& cloud,
    const ros::Time& stamp,
    const ros::Publisher& publisher
  ) const
  {
    const size_t num_points = cloud.size();
    const auto& points = cloud.points;
    sensor_msgs::PointCloud2 msg;
    msg.header.frame_id = map_frame_;
    msg.header.stamp = stamp;
    msg.height = 1;
    msg.width = static_cast<uint32_t>(num_points);
    msg.is_dense = true;
    msg.point_step = 12;
    msg.row_step = static_cast<uint32_t>(12 * num_points);
    sensor_msgs::PointField field_x;
    field_x.name = "x";
    field_x.offset = 0;
    field_x.datatype = sensor_msgs::PointField::FLOAT32;
    field_x.count = 1;
    sensor_msgs::PointField field_y;
    field_y.name = "y";
    field_y.offset = 4;
    field_y.datatype = sensor_msgs::PointField::FLOAT32;
    field_y.count = 1;
    sensor_msgs::PointField field_z;
    field_z.name = "z";
    field_z.offset = 8;
    field_z.datatype = sensor_msgs::PointField::FLOAT32;
    field_z.count = 1;
    msg.fields = {field_x, field_y, field_z};
    msg.data.resize(msg.row_step * msg.height);
    for (size_t i = 0; i < num_points; i++)
    {
      const float pt[3] = {points[i].x, points[i].y, points[i].z};
      std::memcpy(msg.data.data() + i * 12, pt, sizeof(pt));
    }
    publisher.publish(msg);
  }
}

nav_msgs::OccupancyGrid g_map;
std::atomic<bool> g_map_received{false};

void mapCallback(const nav_msgs::OccupancyGrid::ConstPtr& msg)
{
  g_map = *msg;
  g_map_received.store(true);
}

int main(int argc, char** argv)
{
  ros::init(argc, argv, "dx_map_server");
  ros::NodeHandle nh;

  ros::Subscriber map_sub = nh.subscribe("/map", 1, mapCallback);

  ros::WallTime deadline = ros::WallTime::now() + ros::WallDuration(10.0);
  while (ros::ok() && !g_map_received.load() && ros::WallTime::now() < deadline) //做保护，确保先读取到地图数据
  {
    ros::spinOnce();
    ros::Duration(0.05).sleep();
  }
  if (!g_map_received.load())
  {
    ROS_ERROR("Timed out waiting for /map from map_server");
    return -1;
  }
  nav_msgs::OccupancyGrid map = g_map;
  double res = map.info.resolution;

  Eigen::Vector2d origin(map.info.origin.position.x, map.info.origin.position.y);
  Eigen::Vector2d map_size(map.info.width * res, map.info.height * res); //米，修正单位

  map_server::map_utils::GridTransform grid;
  grid.resolution = res;
  grid.origin_x = origin.x();
  grid.origin_y = origin.y();
  grid.width = static_cast<int>(map.info.width);
  grid.height = static_cast<int>(map.info.height);

  fiesta::ESDFMap esdf_map(origin, res, map_size);

  cv::Mat esdf_static_mask = cv::Mat::zeros(
    static_cast<int>(map.info.height), static_cast<int>(map.info.width), CV_8UC1);

  //逐格填充
  for (size_t y = 0; y < map.info.height; ++y) {
    for (size_t x = 0; x < map.info.width; ++x) {
      int8_t occ = map.data[y * map.info.width + x];   //行主序
      Eigen::Vector2d pos(grid.world_x(static_cast<int>(x)),
                          grid.world_y(static_cast<int>(y)));
      const int occupied = (occ > 50 || occ < 0) ? 1 : 0;
      esdf_map.SetOccupancy(pos, occupied);
      esdf_static_mask.at<uint8_t>(static_cast<int>(y), static_cast<int>(x)) = occupied ? 255 : 0;
    }
  }
  esdf_map.UpdateOccupancy(true);
  esdf_map.UpdateESDF();
  ROS_INFO("ESDF built.");

  map_server::MapServerNode node(nh, esdf_map, grid, esdf_static_mask);
  ros::spin();
  return 0;
}
