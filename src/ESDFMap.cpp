//
// Created by tommy on 12/17/18.
//

#include "esdf/ESDFMap.h"
#include <math.h>
#include <time.h>

using std::cout;
using std::endl;

/**@brief logit变换，将概率值映射到实数域
 * **/
const double fiesta::ESDFMap::Logit(const double &x) const {
  return log(x / (1 - x));
}

/**@brief 根据occupancy_buffer_的下标判断这个体素是否被占据
 *@param idx 数组下标
 * **/
bool fiesta::ESDFMap::Exist(const int &idx) {
#ifdef PROBABILISTIC
  return occupancy_buffer_[idx] > min_occupancy_log_;
#else
  return occupancy_buffer_[idx] == 1;
#endif
}

/**@brief 从双向链表中删除一个节点
 *@param link 链表下标
 *@param idx 节点下标
 * **/
void fiesta::ESDFMap::DeleteFromList(int link, int idx) {
  if (prev_[idx] != undefined_)
    next_[prev_[idx]] = next_[idx];
  else
    head_[link] = next_[idx];
  if (next_[idx] != undefined_)
    prev_[next_[idx]] = prev_[idx];
  prev_[idx] = next_[idx] = undefined_;
}

/**@brief 向双向链表头部新增一个节点
 *@param link 链表下标
 *@param idx 要插入的体素索引
 * **/
void fiesta::ESDFMap::InsertIntoList(int link, int idx) {
  if (head_[link] == undefined_)
    head_[link] = idx;
  else {
    prev_[head_[link]] = idx;
    next_[idx] = head_[link];
    head_[link] = idx;
  }
}

// region CONVERSION
bool fiesta::ESDFMap::PosInMap(Eigen::Vector2d pos) {
  if (pos(0) < min_range_(0) || pos(1) < min_range_(1)) {
//    cout << "less than min range!\t" << pos(0) << ' ' << pos(1) << ' ' << pos(2) << endl;
    return false;
  }

  if (pos(0) > max_range_(0) || pos(1) > max_range_(1)) {
//    cout << "larger than min range!\t" << pos(0) << ' ' << pos(1) << ' ' << pos(2) << endl;
    return false;
  }
  return true;
}

/**@brief 检查体素坐标是否在指定的观察范围内
 *@param vox 体素坐标
 *@param current_vec true为观察当前帧，false为观察上一帧
 * **/
bool fiesta::ESDFMap::VoxInRange(Eigen::Vector2i vox, bool current_vec) {
  if (current_vec)
    return (vox(0) >= min_vec_(0) && vox(0) <= max_vec_(0)
        && vox(1) >= min_vec_(1) && vox(1) <= max_vec_(1));
  else
    return (vox(0) >= last_min_vec_(0) && vox(0) <= last_max_vec_(0)
        && vox(1) >= last_min_vec_(1) && vox(1) <= last_max_vec_(1));
}

void fiesta::ESDFMap::Pos2Vox(Eigen::Vector2d pos, Eigen::Vector2i &vox) {
  for (int i = 0; i < 2; ++i)
    vox(i) = floor((pos(i) - origin_(i)) / resolution_);
}

void fiesta::ESDFMap::Vox2Pos(Eigen::Vector2i vox, Eigen::Vector2d &pos) {
  for (int i = 0; i < 2; ++i)
    pos(i) = (vox(i) + 0.5) * resolution_ + origin_(i);
}

/**@brief 将体素坐标转换为数组下标
 *@param vox 体素坐标
 * **/
int fiesta::ESDFMap::Vox2Idx(Eigen::Vector2i vox) {
  if (vox(0) == undefined_)
    return reserved_idx_4_undefined_;
  return vox(0) * grid_size_(1) + vox(1);
}

int fiesta::ESDFMap::Vox2Idx(Eigen::Vector2i vox, int sub_sampling_factor) {
  if (vox(0) == undefined_) return reserved_idx_4_undefined_;
  return (vox(0) / sub_sampling_factor) * (grid_size_(1) / sub_sampling_factor)
         + vox(1) / sub_sampling_factor;
}

Eigen::Vector2i fiesta::ESDFMap::Idx2Vox(int idx) {
#ifdef HASH_TABLE
  return vox_buffer_[idx];
#else
  return Eigen::Vector2i(idx / grid_size_(1), idx % grid_size_(1));
#endif

}

// endregion

/**@brief 计算两个体素间的欧氏距离
 *@param a 体素a坐标
 *@param b 体素b坐标
 * **/
double fiesta::ESDFMap::Dist(Eigen::Vector2i a, Eigen::Vector2i b) {
  return (b - a).cast<double>().norm() * resolution_;
//        return (b - a).squaredNorm();
// TODO: may use square root & * resolution_ at last together to speed up
}

/**@brief 构建ESDF地图
 *@param origin 地图原点
 *@param resolution_ 体素边长大小
 *@param map_size 地图大小
 * **/
fiesta::ESDFMap::ESDFMap(Eigen::Vector2d origin, double resolution_, Eigen::Vector2d map_size)
    : origin_(origin), resolution_(resolution_), map_size_(map_size) {
  resolution_inv_ = 1 / resolution_;

  for (int i = 0; i < 2; ++i)
    grid_size_(i) = ceil(map_size(i) / resolution_);

  min_range_ = origin;
  max_range_ = origin + map_size;
  infinity_ = 10000;
  undefined_ = -10000;

  grid_total_size_ = grid_size_(0) * grid_size_(1);
  reserved_idx_4_undefined_ = grid_total_size_;
  SetOriginalRange();

  cout << grid_total_size_ << endl;
  occupancy_buffer_.resize(grid_total_size_);

  distance_buffer_.resize(grid_total_size_);
//    distanceBufferNegative.resize(grid_total_size_);

  closest_obstacle_.resize(grid_total_size_);
  num_hit_.resize(grid_total_size_);
  num_miss_.resize(grid_total_size_);

  std::fill(distance_buffer_.begin(), distance_buffer_.end(), (double) undefined_);
//    std::fill(distanceBufferNegative.begin(), distanceBufferNegative.end(), (double) undefined_);

  std::fill(occupancy_buffer_.begin(), occupancy_buffer_.end(), 0);
  std::fill(closest_obstacle_.begin(), closest_obstacle_.end(), Eigen::Vector2i(undefined_, undefined_));
  std::fill(num_hit_.begin(), num_hit_.end(), 0);
  std::fill(num_miss_.begin(), num_miss_.end(), 0);

  head_.resize(grid_total_size_ + 1);
  prev_.resize(grid_total_size_);
  next_.resize(grid_total_size_);
  std::fill(head_.begin(), head_.end(), undefined_);
  std::fill(prev_.begin(), prev_.end(), undefined_);
  std::fill(next_.begin(), next_.end(), undefined_);

}

#ifdef PROBABILISTIC
/**@brief 将概率值转换为 log-odds 形式，用于概率占据栅格地图的参数配置
  @param p_hit 传感器命中的概率
  @param p_miss 传感器未命中的概率
  @param p_min 最小概率阈值
  @param p_max 最大概率阈值
  @param p_occ 判定占据的阈值
 * **/
void fiesta::ESDFMap::SetParameters(double p_hit, double p_miss, double p_min, double p_max, double p_occ) {
  prob_hit_log_ = Logit(p_hit);
  prob_miss_log_ = Logit(p_miss);
  clamp_min_log_ = Logit(p_min);
  clamp_max_log_ = Logit(p_max);
  min_occupancy_log_ = Logit(p_occ);
}
#endif

/**@brief 检查是否有待处理的占据更新
 * **/
bool fiesta::ESDFMap::CheckUpdate() {
#ifdef PROBABILISTIC
  return !occupancy_queue_.empty();
#else
  return true;
#endif
}

/**@brief 更新体素占据情况，将体素加入到insert_queue_和delete_queue_中
 *@param global_map true为更新全局地图，false为更新局部地图
 * **/
bool fiesta::ESDFMap::UpdateOccupancy(bool global_map) {
  (void) global_map;
#ifdef PROBABILISTIC
  cout << "Occupancy Update" << ' ' << occupancy_queue_.size() << '\t';
  while (!occupancy_queue_.empty()) {
    QueueElement xx = occupancy_queue_.front();
    occupancy_queue_.pop(); //出栈
    int idx = Vox2Idx(xx.point_);
    int occupy = Exist(idx); //判定是否被占据
    double log_odds_update = (num_hit_[idx] >= num_miss_[idx] - num_hit_[idx] ? prob_hit_log_ : prob_miss_log_); //判断传感器观测结果，决定使用哪种概率更新

    num_hit_[idx] = num_miss_[idx] = 0;
    if (distance_buffer_[idx] < 0) { //将为初始化的体素加入到待处理队列
      distance_buffer_[idx] = infinity_;
      InsertIntoList(reserved_idx_4_undefined_, idx);
    }
    if ((log_odds_update >= 0 && //概率值钳制，超出上下限后不再进行更新
        occupancy_buffer_[idx] >= clamp_max_log_) ||
        (log_odds_update <= 0 &&
            occupancy_buffer_[idx] <= clamp_min_log_)) {
      continue;
    }
    if (!global_map && !VoxInRange(xx.point_, false)) {
      occupancy_buffer_[idx] = 0;
      distance_buffer_[idx] = infinity_;
    }
    occupancy_buffer_[idx] = std::min(
        std::max(occupancy_buffer_[idx] + log_odds_update, clamp_min_log_),
        clamp_max_log_); //正式进行更新
    if (Exist(idx) && !occupy) { //本次被占据而上次未被占据
      insert_queue_.push(QueueElement{xx.point_, 0.0});
    } else if (!Exist(idx) && occupy) { //本次被占据而上次未被占据
      delete_queue_.push(QueueElement{xx.point_, (double) infinity_});
    }
  }
#endif
  return !insert_queue_.empty() || !delete_queue_.empty();
}

/**@brief 更新ESDF地图
 * **/
void fiesta::ESDFMap::UpdateESDF() {
//    clock_t startTime,endTime;
//    startTime = clock();
//    UpdateOccupancy();
  cout << "Insert " << insert_queue_.size() << "\tDelete " << delete_queue_.size() << endl;
  while (!insert_queue_.empty()) {
    QueueElement xx = insert_queue_.front();
    insert_queue_.pop();
    int idx = Vox2Idx(xx.point_);
    if (Exist(idx)) {
      // Exist after a whole brunch of updates
      // delete previous link & create a new linked-list
      DeleteFromList(Vox2Idx(closest_obstacle_[idx]), idx); //删除旧障碍物关联
      closest_obstacle_[idx] = xx.point_;
      distance_buffer_[idx] = 0.0; //将自身与障碍物之间的距离设为0
      InsertIntoList(idx, idx); //将自身加入障碍物链表
      update_queue_.push(xx); //标记自身需要传播
    }
  }
  while (!delete_queue_.empty()) {
    QueueElement xx = delete_queue_.front();

    delete_queue_.pop();
    int idx = Vox2Idx(xx.point_);
    if (!Exist(idx)) {
      // doesn't Exist after a whole brunch of updates

      int next_obs_idx;
      for (int obs_idx = head_[idx]; obs_idx != undefined_; obs_idx = next_obs_idx) { //遍历"以 idx 为最近障碍物的所有体素"的链表

        closest_obstacle_[obs_idx] = Eigen::Vector2i(undefined_, undefined_);
        Eigen::Vector2i obs_vox = Idx2Vox(obs_idx); //重置最近障碍物信息

        double distance = infinity_;
        // find neighborhood whose closest obstacles Exist
        for (const auto &dir : dirs_) { //搜索新的最近障碍物
          Eigen::Vector2i new_pos = obs_vox + dir; //待搜索坐标
          int new_pos_idx = Vox2Idx(new_pos);
          if (VoxInRange(new_pos) && closest_obstacle_[new_pos_idx](0) != undefined_
              && Exist(Vox2Idx(closest_obstacle_[new_pos_idx]))) {
            // if in range and closest obstacles Exist
            double tmp = Dist(obs_vox, closest_obstacle_[new_pos_idx]);
            if (tmp < distance) {
              distance = tmp;
              closest_obstacle_[obs_idx] = closest_obstacle_[new_pos_idx];
            }
            break; //TODO : 需要评估这么做是否合适
          } // if
        } // for neighborhood

        // destroy the linked-list
        prev_[obs_idx] = undefined_; //将obs_idx从双向链表中断开
        next_obs_idx = next_[obs_idx];
        next_[obs_idx] = undefined_;

        distance_buffer_[obs_idx] = distance;
        if (distance < infinity_) {
          update_queue_.push(QueueElement{obs_vox, distance});
        }
        int new_obs_idx = Vox2Idx(closest_obstacle_[obs_idx]);
        InsertIntoList(new_obs_idx, obs_idx); //加入新链表
      } // for obs_idx
      head_[idx] = undefined_;
    } // if
  } // delete_queue_
  int times = 0, change_num = 0;
  while (!update_queue_.empty()) {
    QueueElement xx = update_queue_.front();
//            QueueElement xx = update_queue_.top();

    update_queue_.pop();
    int idx = Vox2Idx(xx.point_);
    if (xx.distance_ != distance_buffer_[idx])
      continue;
    times++;
    bool change = false;
    for (int i = 0; i < num_dirs_; i++) {
      Eigen::Vector2i new_pos = xx.point_ + dirs_[i];
      if (VoxInRange(new_pos)) {
        int new_pos_idx = Vox2Idx(new_pos);
        if (closest_obstacle_[new_pos_idx](0) == undefined_) //该邻居没有最近障碍物信息
          continue;
        double tmp = Dist(xx.point_, closest_obstacle_[new_pos_idx]); //与最近障碍物的距离

        if (distance_buffer_[idx] > tmp) {
          distance_buffer_[idx] = tmp; //赋值为距离障碍物更近的距离
          change = true;
          DeleteFromList(Vox2Idx(closest_obstacle_[idx]), idx);

          int new_obs_idx = Vox2Idx(closest_obstacle_[new_pos_idx]);
          InsertIntoList(new_obs_idx, idx);
          closest_obstacle_[idx] = closest_obstacle_[new_pos_idx];
        }
      }
    }

    if (change) { //更新后重新入队，进行二次检查距离是否还能被修正
      change_num++;
      update_queue_.push(QueueElement{xx.point_, distance_buffer_[idx]});
      continue;
    }

    int new_obs_idx = Vox2Idx(closest_obstacle_[idx]);
    for (const auto &dir : dirs_) { //使用BFS向外传播
      Eigen::Vector2i new_pos = xx.point_ + dir;
      if (VoxInRange(new_pos)) {
        int new_pos_id = Vox2Idx(new_pos);

        double tmp = Dist(new_pos, closest_obstacle_[idx]); //距离信息传播给邻居
        if (distance_buffer_[new_pos_id] > tmp) {
          distance_buffer_[new_pos_id] = tmp;
          DeleteFromList(Vox2Idx(closest_obstacle_[new_pos_id]), new_pos_id);

          InsertIntoList(new_obs_idx, new_pos_id);
          closest_obstacle_[new_pos_id] = closest_obstacle_[idx];
          update_queue_.push(QueueElement{new_pos, tmp});
        }
      }
    }
  }
  total_time_ += times;
  cout << "Expanding " << times << " nodes, with change_num = " << change_num << ", accumulator = " << total_time_
       << endl;
//    endTime = clock();
//    cout << "Totle Time : " <<(double)(endTime - startTime) / CLOCKS_PER_SEC << "s" << endl;
}


/**@brief 从地图坐标设置体素占据情况
 *@param pos 地图坐标
 *@param occ 占据情况，0为未占据，1为已占据
 * **/
int fiesta::ESDFMap::SetOccupancy(Eigen::Vector2d pos, int occ) {
  if (occ != 1 && occ != 0) {
    cout << "occ value error!" << endl;
    return undefined_;
  }

  if (!PosInMap(pos)) {
//        cout << "Not in map" << endl;
    return undefined_;
  }

  Eigen::Vector2i vox;
  Pos2Vox(pos, vox);
  return SetOccupancy(vox, occ);
}

/**@brief 从体素坐标设置体素占据情况
 *@param vox 体素坐标
 *@param occ 占据情况，0为未占据，1为已占据
 * **/
int fiesta::ESDFMap::SetOccupancy(Eigen::Vector2i vox, int occ) {
  int idx = Vox2Idx(vox);//, idx2 = Vox2Idx(vox, 2);

  if (!VoxInRange(vox))
    return idx;

#ifdef PROBABILISTIC
  num_miss_[idx]++;
  num_hit_[idx] += occ;
  if (num_miss_[idx] == 1) {
#ifdef HASH_TABLE
    occupancy_queue_.push(QueueElement{vox, 0.0});
#else
    // multi-thread
    // mtx.lock();
    occupancy_queue_.push(QueueElement{vox, 0.0});
    // mtx.unlock();
#endif
  }

  return idx;
#else
  if (occupancy_buffer_[idx] != occ && occupancy_buffer_[idx] != (occ | 2)) {
//        cout << occupancy_buffer_[idx] << "\t" << occ << endl;
      if (occ == 1) insert_queue_.push(QueueElement{vox, 0.0});
      else delete_queue_.push(QueueElement{vox, (double)infinity_});
  }
  occupancy_buffer_[idx] = occ;
  if (distance_buffer_[idx] < 0) {
      distance_buffer_[idx] = infinity_;
      InsertIntoList(reserved_idx_4_undefined_, idx);
  }
  return idx;
#endif
}

/**@brief 从地图坐标获取占据情况
 *@param pos 地图坐标
 ***/
int fiesta::ESDFMap::GetOccupancy(Eigen::Vector2d pos) {
  if (!PosInMap(pos))
    return undefined_;

  Eigen::Vector2i vox;
  Pos2Vox(pos, vox);

  return Exist(Vox2Idx(vox));
}

/**@brief 从体素坐标获取占据情况
 *@param pos_id 体素坐标
 * **/
int fiesta::ESDFMap::GetOccupancy(Eigen::Vector2i pos_id) {
  // TODO: no boundary check
  return Exist(Vox2Idx(std::move(pos_id)));
}

double fiesta::ESDFMap::GetDistance(Eigen::Vector2d pos) {
  if (!PosInMap(pos))
    return undefined_;

  Eigen::Vector2i vox;
  Pos2Vox(pos, vox);

  return GetDistance(vox);
}

double fiesta::ESDFMap::GetDistance(Eigen::Vector2i vox) {
  return distance_buffer_[Vox2Idx(vox)] < 0 ? infinity_ : distance_buffer_[Vox2Idx(vox)];
}

double fiesta::ESDFMap::GetDistWithGradTrilinear(Eigen::Vector2d pos,
                                                 Eigen::Vector2d &grad) {
  if (!PosInMap(pos))
    return -1;

  /* use bilinear interpolation */
  Eigen::Vector2d pos_m = pos - 0.5 * resolution_ * Eigen::Vector2d::Ones();

  Eigen::Vector2i idx;
  Pos2Vox(pos_m, idx);

  Eigen::Vector2d idx_pos, diff;
  Vox2Pos(idx, idx_pos);

  diff = (pos - idx_pos) * resolution_inv_;

  double values[2][2];
  for (int x = 0; x < 2; x++) {
    for (int y = 0; y < 2; y++) {
      Eigen::Vector2i current_idx = idx + Eigen::Vector2i(x, y);
      values[x][y] = GetDistance(current_idx);
    }
  }

  double v0 = (1 - diff[0]) * values[0][0] + diff[0] * values[1][0];
  double v1 = (1 - diff[0]) * values[0][1] + diff[0] * values[1][1];

  double dist = (1 - diff[1]) * v0 + diff[1] * v1;

  grad[1] = (v1 - v0) * resolution_inv_;
  grad[0] =
      ((1 - diff[1]) * (values[1][0] - values[0][0])
       + diff[1] * (values[1][1] - values[0][1])) * resolution_inv_;

  return dist;
}

void fiesta::ESDFMap::CopyDistanceFieldRowMajor(float* dst, double max_distance) const {
#ifdef HASH_TABLE
  (void) dst;
  (void) max_distance;
#else
  if (dst == nullptr || !(max_distance > 0.0)) return;

  const int width = grid_size_(0);
  const int height = grid_size_(1);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const double d = distance_buffer_[static_cast<size_t>(x) * height + y];
      const double clamped = (d < 0.0 || d > max_distance) ? max_distance : d;
      dst[static_cast<size_t>(y) * width + x] = static_cast<float>(clamped);
    }
  }
#endif
}

// region VISUALIZATION


inline std_msgs::ColorRGBA RainbowColorMap(double h) {
  std_msgs::ColorRGBA color;
  color.a = 1;
  // blend over HSV-values (more colors)

  double s = 1.0;
  double v = 1.0;

  h -= floor(h);
  h *= 6;
  int i;
  double m, n, f;

  i = floor(h);
  f = h - i;
  if (!(i & 1))
    f = 1 - f;  // if i is even
  m = v * (1 - s);
  n = v * (1 - s * f);

  switch (i) {
    case 6:
    case 0:color.r = v;
      color.g = n;
      color.b = m;
      break;
    case 1:color.r = n;
      color.g = v;
      color.b = m;
      break;
    case 2:color.r = m;
      color.g = v;
      color.b = n;
      break;
    case 3:color.r = m;
      color.g = n;
      color.b = v;
      break;
    case 4:color.r = n;
      color.g = m;
      color.b = v;
      break;
    case 5:color.r = v;
      color.g = m;
      color.b = n;
      break;
    default:color.r = 1;
      color.g = 0.5;
      color.b = 0.5;
      break;
  }

  return color;
}

void fiesta::ESDFMap::GetSliceMarker(visualization_msgs::Marker &m, int id,
                                     Eigen::Vector4d color, double max_dist) {
  m.header.frame_id = "world";
  m.id = id;
  m.type = visualization_msgs::Marker::POINTS;
  m.action = visualization_msgs::Marker::MODIFY;
  m.scale.x = resolution_;
  m.scale.y = resolution_;
  m.scale.z = resolution_;
  m.pose.orientation.w = 1;
  m.pose.orientation.x = 0;
  m.pose.orientation.y = 0;
  m.pose.orientation.z = 0;

  m.points.clear();
  m.colors.clear();
  // iterate the whole 2D map
  std_msgs::ColorRGBA c;
  for (int x = min_vec_(0); x <= max_vec_(0); ++x)
    for (int y = min_vec_(1); y <= max_vec_(1); ++y) {
      Eigen::Vector2i vox(x, y);
      if (distance_buffer_[Vox2Idx(vox)] < 0 || distance_buffer_[Vox2Idx(vox)] >= infinity_)
        continue;

      Eigen::Vector2d pos;
      Vox2Pos(vox, pos);

      geometry_msgs::Point p;
      p.x = pos(0);
      p.y = pos(1);
      p.z = 0;

      c = RainbowColorMap(
          distance_buffer_[Vox2Idx(vox)] <= max_dist ? distance_buffer_[Vox2Idx(vox)] / max_dist : 1);
      m.points.push_back(p);
      m.colors.push_back(c);
    }
}

// endregion

// region HASH_TABLE
#ifdef HASH_TABLE
void fiesta::ESDFMap::IncreaseCapacity(int &old_size, int new_size) {
  occupancy_buffer_.resize(new_size);
  distance_buffer_.resize(new_size);
  closest_obstacle_.resize(new_size);
  vox_buffer_.resize(new_size);
  num_hit_.resize(new_size);
  num_miss_.resize(new_size);

  std::fill(distance_buffer_.begin() + old_size, distance_buffer_.end(), (double) undefined_);
  std::fill(occupancy_buffer_.begin() + old_size, occupancy_buffer_.end(), 0);
  std::fill(closest_obstacle_.begin() + old_size, closest_obstacle_.end(),
            Eigen::Vector3i(undefined_, undefined_, undefined_));
  std::fill(vox_buffer_.begin() + old_size, vox_buffer_.end(), Eigen::Vector3i(undefined_, undefined_, undefined_));
  std::fill(num_hit_.begin() + old_size, num_hit_.end(), 0);
  std::fill(num_miss_.begin() + old_size, num_miss_.end(), 0);

  head_.resize(new_size);
  prev_.resize(new_size);
  next_.resize(new_size);
  std::fill(head_.begin() + old_size, head_.end(), undefined_);
  std::fill(prev_.begin() + old_size, prev_.end(), undefined_);
  std::fill(next_.begin() + old_size, next_.end(), undefined_);

  printf("\tnew_size:\t%d\n", new_size);
  old_size = new_size;
}

int fiesta::ESDFMap::FindAndInsert(Eigen::Vector3i hash_key) {
#ifdef BLOCK
  if (count + block_size_ > reserve_size_)
    IncreaseCapacity(reserve_size_, reserve_size_ * 2);
#ifdef BITWISE
  int idx_in_block = ((hash_key.x() & (block_ - 1)) << block_bit_ << block_bit_)
      + ((hash_key.y() & (block_ - 1)) << block_bit_)
      + (hash_key.z() & (block_ - 1));
  Eigen::Vector3i block_id = hash_key.unaryExpr([&](const int x) { return x >> block_bit_; });
#else
  int idx_in_block = (hash_key.x() % block_ + block_) % block_ * block_ * block_
                     + (hash_key.y() % block_ + block_) % block_ * block_
                     + (hash_key.z() % block_ + block_) % block_;
    Eigen::Vector3i block_id = hash_key.unaryExpr([&](const int x) { return x / block_ - (x % block_ < 0); });
#endif
  auto tmp = hash_table_.find(block_id);

  if (tmp == hash_table_.end()) {
    hash_table_.insert(std::make_pair(block_id, count));
#ifdef BITWISE
    block_id = block_id.unaryExpr([&](const int x) { return x << block_bit_; });
#else
    block_id = block_id * block_;
#endif
    for (int i = 0; i < block_; i++)
      for (int j = 0; j < block_; j++)
        for (int k = 0; k < block_; k++) {
          vox_buffer_[count++] = block_id + Eigen::Vector3i(i, j, k);
        }
    return count - block_size_ + idx_in_block;
  } else {
    return tmp->second + idx_in_block;
  }

#else

  if (count >= reserve_size_)
      IncreaseCapacity(reserve_size_, reserve_size_ * 2);
  auto tmp = hash_table_.find(hashKey);

  if (tmp == hash_table_.end()) {
      hash_table_.insert(std::make_pair(hashKey, count));
      vox_buffer_[count] = hashKey;
      return count++;
  } else {
      return tmp->second;
  }


  }
#endif
}

#endif

// endregion


//region LOCAL vs GLOBAL

void fiesta::ESDFMap::SetUpdateRange(Eigen::Vector2d min_pos, Eigen::Vector2d max_pos, bool new_vec) {
#ifndef HASH_TABLE
  min_pos(0) = std::max(min_pos(0), min_range_(0));
  min_pos(1) = std::max(min_pos(1), min_range_(1));

  max_pos(0) = std::min(max_pos(0), max_range_(0));
  max_pos(1) = std::min(max_pos(1), max_range_(1));
#endif
  if (new_vec) {
    last_min_vec_ = min_vec_;
    last_max_vec_ = max_vec_;
  }
  Pos2Vox(min_pos, min_vec_);
  Pos2Vox(max_pos - Eigen::Vector2d(resolution_ / 2, resolution_ / 2), max_vec_);
}

void fiesta::ESDFMap::SetOriginalRange()
{
  min_vec_ << 0, 0;
  max_vec_ << grid_size_(0) - 1, grid_size_(1) - 1;
  last_min_vec_ = min_vec_;
  last_max_vec_ = max_vec_;
}

#ifndef PROBABILISTIC
void fiesta::ESDFMap::SetAway(){
    SetAway(min_vec_, max_vec_);
  }

  void fiesta::ESDFMap::SetAway(Eigen::Vector2i left, Eigen::Vector2i right) {
      for (int i = left(0); i <= right(0); i++)
          for (int j = left(1); j <= right(1); j++)
                  occupancy_buffer_[Vox2Idx(Eigen::Vector2i(i, j))] |= 2;
  }
  void fiesta::ESDFMap::SetBack(){
    SetBack(min_vec_, max_vec_);
  }
  void fiesta::ESDFMap::SetBack(Eigen::Vector2i left, Eigen::Vector2i right) {
      for (int i = left(0); i <= right(0); i++)
          for (int j = left(1); j <= right(1); j++)
                  if (occupancy_buffer_[Vox2Idx(Eigen::Vector2i(i, j))] >= 2)
                      SetOccupancy(Eigen::Vector2i(i, j), 0);
  }
#endif

//endregion

#ifdef DEBUG

// region DEBUG

// only for test, check whether consistent
bool fiesta::ESDFMap::CheckConsistency() {
#ifdef HASH_TABLE
  for (int ii = 1; ii < count; ii++) {
    int vox = Vox2Idx(vox_buffer_[ii]);
    if (prev_[vox] != undefined_ && next_[prev_[vox]] != vox
        || next_[vox] != undefined_ && prev_[next_[vox]] != vox) {
      std::cout << vox_buffer_[ii](0) << ' ' << vox_buffer_[ii](1) << ' ' << vox_buffer_[ii](2) << ' ' << vox
                << std::endl;
      std::cout << prev_[vox] << ' ' << next_[prev_[vox]] << ' ' << next_[vox] << ' ' << prev_[next_[vox]]
                << std::endl;
      std::cout << Vox2Idx(closest_obstacle_[next_[prev_[vox]]]) << ' ' << Vox2Idx(closest_obstacle_[vox])
                << std::endl;
      std::cout << Vox2Idx(closest_obstacle_[prev_[vox]]) << ' ' << Vox2Idx(closest_obstacle_[next_[vox]])
                << std::endl;

      return false;
    }
    if (prev_[vox] == undefined_ && distance_buffer_[vox] >= 0
        && head_[Vox2Idx(closest_obstacle_[vox])] != vox)
      return false;
  }

#else

  for (int x = 0; x < grid_size_(0); ++x)
      for (int y = 0; y < grid_size_(1); ++y) {
          int vox = Vox2Idx(Eigen::Vector2i(x, y));
          if (prev_[vox] != undefined_ && next_[prev_[vox]] != vox ||
              next_[vox] != undefined_ && prev_[next_[vox]] != vox) {
            std::cout << x << ' ' << y << ' ' << vox << std::endl;
            std::cout << prev_[vox] << ' ' << next_[prev_[vox]] << ' ' << next_[vox] << ' ' << prev_[next_[vox]]
                      << std::endl;
            std::cout << Vox2Idx(closest_obstacle_[next_[prev_[vox]]]) << ' ' << Vox2Idx(closest_obstacle_[vox])
                      << std::endl;
            std::cout << Vox2Idx(closest_obstacle_[prev_[vox]]) << ' ' << Vox2Idx(closest_obstacle_[next_[vox]])
                      << std::endl;

            return false;
          }
          if (prev_[vox] == undefined_ && distance_buffer_[vox] >= 0
              && head_[Vox2Idx(closest_obstacle_[vox])] != vox)
            return false;
        }
#endif
  return true;
}

// only for test, check between Ground Truth calculated by k-d tree
bool fiesta::ESDFMap::CheckWithGroundTruth() {
#ifdef HASH_TABLE
  Eigen::Vector3i ma = Eigen::Vector3i(0, 0, 0), mi = Eigen::Vector3i(0, 0, 0);
  //        ESDFMap *esdf_map_ = new ESDFMap(Eigen::Vector3d(0, 0, 0), resolution, 10000000);
  pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_(new pcl::PointCloud<pcl::PointXYZ>);
  cloud_->width = 0;
  cloud_->height = 1;
  for (int ii = 1; ii < count; ii++)
    if (Exist(ii))
      cloud_->width++;
  cloud_->points.resize(cloud_->width * cloud_->height);
  int tot_ = 0;
  for (int ii = 1; ii < count; ii++)
    if (Exist(ii)) {
      cloud_->points[tot_].x = vox_buffer_[ii](0);
      cloud_->points[tot_].y = vox_buffer_[ii](1);
      cloud_->points[tot_].z = vox_buffer_[ii](2);
      tot_++;
      if (vox_buffer_[ii](0) > ma(0)) ma(0) = vox_buffer_[ii](0);
      if (vox_buffer_[ii](1) > ma(1)) ma(1) = vox_buffer_[ii](1);
      if (vox_buffer_[ii](2) > ma(2)) ma(2) = vox_buffer_[ii](2);
      if (vox_buffer_[ii](0) < mi(0)) mi(0) = vox_buffer_[ii](0);
      if (vox_buffer_[ii](1) < mi(1)) mi(1) = vox_buffer_[ii](1);
      if (vox_buffer_[ii](2) < mi(2)) mi(2) = vox_buffer_[ii](2);

    }
  std::cout << ma(0) << ' ' << ma(1) << ' ' << ma(2) << ' ' << mi(0) << ' ' << mi(1) << ' ' << mi(2) << std::endl;
  pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
  kdtree.setInputCloud(cloud_);
  std::vector<int> pointIdxNKNSearch(1);
  std::vector<float> pointNKNSquaredDistance(1);
  int cnt1 = 0, cnt2 = 0, cnt3 = 0;
  double ems1 = 0, ems2 = 0, max1 = 0, max2 = 0;
  int a[32];
  std::fill(a, a + 32, 0);
  for (int ii = 1; ii < count; ii++) {
    if (distance_buffer_[ii] >= 0 && distance_buffer_[ii] < infinity_) {
      kdtree.nearestKSearch(pcl::PointXYZ(vox_buffer_[ii](0), vox_buffer_[ii](1), vox_buffer_[ii](2)), 1,
                            pointIdxNKNSearch, pointNKNSquaredDistance);
      double tmp = sqrt(pointNKNSquaredDistance[0]) * resolution_;
      //                if (fabs(distance_buffer_[ii] - tmp) > 1e-3) {
      //                    std::cout << vox_buffer_[ii](0) << '\t' << vox_buffer_[ii](1) << '\t' << vox_buffer_[ii](2) << '\n';
      //                    std::cout << cloud_->points[pointIdxNKNSearch[0]].x << '\t'
      //                              << cloud_->points[pointIdxNKNSearch[0]].y << '\t'
      //                              << cloud_->points[pointIdxNKNSearch[0]].z << '\n';
      //
      //                    std::cout << distance_buffer_[ii] << '\t' << tmp << '\n';
      //
      //                    return false;
      double error = distance_buffer_[ii] - tmp;
      if (error > 1e-3) {
        cnt1++;
        a[(int) (error / 0.1)]++;
      }
      if (error < -1e-3) {
        cnt3++;
      }
      ems1 += distance_buffer_[ii] - tmp;
      ems2 += (distance_buffer_[ii] - tmp) * (distance_buffer_[ii] - tmp);
      cnt2++;
      max1 = std::max(distance_buffer_[ii] - tmp, max1);
      //                }
    }
  }

  std::cout << count << std::endl;
  std::cout << ems1 << " / " << cnt1 << " = " << ems1 / cnt1 << std::endl;
  std::cout << ems1 << " / " << cnt2 << " = " << ems1 / cnt2 << std::endl;
  std::cout << ems2 << " / " << cnt1 << " = " << ems2 / cnt1 << std::endl;
  std::cout << ems2 << " / " << cnt2 << " = " << ems2 / cnt2 << std::endl;
  std::cout << "max = " << max1 << "\tcnt3 = " << cnt3 << std::endl;
  for (int i = 0; i < 32; i++) {
    std::cout << " [ " << i * 0.1 << ", " << i * 0.1 + 0.1 << " ]\t" << a[i] << std::endl;
  }

#else
  //        ESDFMap *esdf_map_ = new ESDFMap(Eigen::Vector2d(0, 0), resolution, 10000000);
    pcl::PointCloud<pcl::PointXY>::Ptr cloud(new pcl::PointCloud<pcl::PointXY>);
    cloud->width = 0;
    cloud->height = 1;
    for (int x = 0; x < grid_size_(0); ++x)
      for (int y = 0; y < grid_size_(1); ++y)
          if (Exist(Vox2Idx(Eigen::Vector2i(x, y))))
            cloud->width++;
    cloud->points.resize(cloud->width * cloud->height);
    int tot = 0;
    for (int x = 0; x < grid_size_(0); ++x)
      for (int y = 0; y < grid_size_(1); ++y)
          if (Exist(Vox2Idx(Eigen::Vector2i(x, y)))) {
            cloud->points[tot].x = x;
            cloud->points[tot].y = y;
            tot++;
          }
    pcl::KdTreeFLANN<pcl::PointXY> kdtree;
    kdtree.setInputCloud(cloud);
    std::vector<int> pointIdxNKNSearch(1);
    std::vector<float> pointNKNSquaredDistance(1);
    int cnt1 = 0, cnt2 = 0, cnt3 = 0;
    double ems1 = 0, ems2 = 0, max1 = 0, max2 = 0;
    int a[32];
    std::fill(a, a + 32, 0);
    for (int x = 0; x < grid_size_(0); ++x)
      for (int y = 0; y < grid_size_(1); ++y) {
          int ii = Vox2Idx(Eigen::Vector2i(x, y));
          if (distance_buffer_[ii] >= 0 && distance_buffer_[ii] < infinity_) {
            pcl::PointXY temp;
            temp.x = x;
            temp.y = y;
            kdtree.nearestKSearch(pcl::PointXY(temp), 1,
                                  pointIdxNKNSearch, pointNKNSquaredDistance);
            double tmp = sqrt(pointNKNSquaredDistance[0]) * resolution_;
//                if (fabs(distance_buffer_[ii] - tmp) > 1e-3) {
//                    std::cout << vox_buffer_[ii](0) << '\t' << vox_buffer_[ii](1) << '\t' << vox_buffer_[ii](2) << '\n';
//                    std::cout << cloud_->points[pointIdxNKNSearch[0]].x << '\t'
//                              << cloud_->points[pointIdxNKNSearch[0]].y << '\t'
//                              << cloud_->points[pointIdxNKNSearch[0]].z << '\n';
//
//                    std::cout << distance_buffer_[ii] << '\t' << tmp << '\n';
//
//                    return false;
            double error = distance_buffer_[ii] - tmp;
            if (error > 1e-3) {
              cnt1++;
              a[(int) (error / 0.1)]++;
            }
            if (error < -1e-3) {
              cnt3++;
            }
            ems1 += distance_buffer_[ii] - tmp;
            ems2 += (distance_buffer_[ii] - tmp) * (distance_buffer_[ii] - tmp);
            cnt2++;
            max1 = std::max(distance_buffer_[ii] - tmp, max1);
//                }
          }
        }

    std::cout << grid_total_size_ << std::endl;
    std::cout << ems1 << " / " << cnt1 << " = " << ems1 / cnt1 << std::endl;
    std::cout << ems1 << " / " << cnt2 << " = " << ems1 / cnt2 << std::endl;
    std::cout << ems2 << " / " << cnt1 << " = " << ems2 / cnt1 << std::endl;
    std::cout << ems2 << " / " << cnt2 << " = " << ems2 / cnt2 << std::endl;
    std::cout << "max = " << max1 << "\tcnt3 = " << cnt3 << std::endl;
    for (int i = 0; i < 32; i++) {
      std::cout << " [ " << i * 0.1 << ", " << i * 0.1 + 0.1 << " ]\t" << a[i] << std::endl;
    }

#endif
  return true;
}

// endregion

#endif