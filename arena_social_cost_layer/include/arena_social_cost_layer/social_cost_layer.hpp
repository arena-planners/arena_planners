// Copyright 2026 ductainguyen
#pragma once

#include <algorithm>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include "arena_people_msgs/msg/pedestrian.hpp"
#include "arena_people_msgs/msg/pedestrian_frame.hpp"
#include "arena_social_cost_layer/agent_class.hpp"
#include "arena_social_cost_layer/cost_math.hpp"
#include "nav2_costmap_2d/layer.hpp"
#include "nav2_costmap_2d/layered_costmap.hpp"
#include "rclcpp/rclcpp.hpp"

namespace arena_social_cost_layer
{

/// A wheelchair, or a wheelchair and its pusher, painted with the anisotropic cost instead of
/// personal-space disks: the body spans `length` m behind its front point (fx, fy) along heading
/// yaw.
struct AnisotropicBody
{
  double fx;
  double fy;
  double yaw;
  double length;
  double speed;
};

/// Nav2 costmap layer painting personal-space and interaction-group cost from arena_peds.
class SocialCostLayer : public nav2_costmap_2d::Layer
{
public:
  SocialCostLayer() = default;

  void onInitialize() override;
  void updateBounds(
    double robot_x, double robot_y, double robot_yaw,
    double * min_x, double * min_y, double * max_x, double * max_y) override;
  void updateCosts(
    nav2_costmap_2d::Costmap2D & master_grid, int min_i, int min_j, int max_i, int max_j) override;
  void reset() override;
  void onFootprintChanged() override {}
  bool isClearable() override {return false;}

private:
  void pedestriansCallback(const arena_people_msgs::msg::PedestrianFrame::SharedPtr msg);

  /// Latest roster, nullptr when none was received or it is older than stale_timeout.
  arena_people_msgs::msg::PedestrianFrame::SharedPtr currentPedestrians();

  /// Wheelchairs and pushed pairs of a roster, the pedestrians they cover marked in `covered`, the
  /// interaction ids they paint instead of a capsule in `pushes`.
  std::vector<AnisotropicBody> anisotropicBodies(
    const arena_people_msgs::msg::PedestrianFrame & peds, std::vector<bool> & covered,
    std::vector<int32_t> & pushes);

  /// Whether a pedestrian's ground-truth class (its agent type's interaction_class) takes the
  /// anisotropic cost.
  bool isAnisotropic(const std::string & agent_type);

  /// Maps a normalized cost through cost_scale_ and cost_bias_ onto [0, max_cost_value_].
  unsigned char toCellCost(double normalized_cost) const;

  rclcpp::Subscription<arena_people_msgs::msg::PedestrianFrame>::SharedPtr peds_sub_;
  arena_people_msgs::msg::PedestrianFrame::SharedPtr latest_peds_;
  std::mutex peds_mutex_;

  std::string peds_topic_{"arena_peds"};
  double personal_space_radius_{1.0};
  double personal_space_sigma_{0.35};
  double group_extra_radius_{1.0};
  double group_sigma_{0.4};
  double falloff_shape_{2.0};
  unsigned char max_cost_value_{200};
  double stale_timeout_s_{1.0};
  double cost_scale_{1.0};
  double cost_bias_{0.0};
  bool logged_first_message_{false};
  rclcpp::Time last_peds_arrival_{0, 0, RCL_ROS_TIME};

  PersonalSpaceParams personal_space_params_{};
  AnisotropicParams anisotropic_params_{};
  std::vector<std::string> anisotropic_classes_{"wheelchair"};
  int push_interaction_type_{13};  // humansim InteractionType.PUSH_WHEELCHAIR
  AgentClassResolver classes_{};
  std::unordered_set<std::string> warned_types_{};
  std::vector<double> interaction_weights_{};

  double interactionWeight(uint8_t interaction_type) const;
  double personalSpaceSigma(uint8_t animation_state) const;
  double personalSpaceAmplitude(uint8_t animation_state) const;
  double reach_{std::max(personal_space_radius_, group_extra_radius_)};
  Box last_box_{};
};

}  // namespace arena_social_cost_layer
