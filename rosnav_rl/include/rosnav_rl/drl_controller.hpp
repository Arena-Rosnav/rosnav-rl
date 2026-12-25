#pragma once

#include <nav2_core/controller.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2_ros/buffer.hpp>
#include <nav2_costmap_2d/costmap_2d_ros.hpp>
#include <rosnav_rl_msgs/srv/get_command.hpp>

namespace rosnav_rl_planner
{
class DRLController : public nav2_core::Controller
{
public:
  void configure(
    const nav2::LifecycleNode::WeakPtr & parent,
    std::string name, nav2::TransformBuffer::SharedPtr tf,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) override;
  void cleanup() override;
  void activate() override;
  void deactivate() override;
  geometry_msgs::msg::TwistStamped computeVelocityCommands(
    const geometry_msgs::msg::PoseStamped & pose,
    const geometry_msgs::msg::Twist & velocity,
    nav2_core::GoalChecker * goal_checker,
    const nav_msgs::msg::Path & transformed_global_plan,
    const geometry_msgs::msg::PoseStamped & global_goal) override;
  void newPathReceived(const nav_msgs::msg::Path & raw_global_path) override;
  void setSpeedLimit(const double & speed_limit, const bool & percentage) override;

protected:
  void publishSubgoal();

  rclcpp_lifecycle::LifecycleNode::WeakPtr node_;
  std::string plugin_name_;
  nav2::TransformBuffer::SharedPtr tf_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros_;
  rclcpp::Clock::SharedPtr clock_;
  rclcpp::Logger logger_ {rclcpp::get_logger("Rosnav_DRL_Controller")};
  
  rclcpp::CallbackGroup::SharedPtr callback_group_;
  rclcpp::Client<rosnav_rl_msgs::srv::GetCommand>::SharedPtr client_;

  std::shared_ptr<rclcpp_lifecycle::LifecyclePublisher<nav_msgs::msg::Path>> global_pub_;
  std::shared_ptr<rclcpp_lifecycle::LifecyclePublisher<geometry_msgs::msg::PoseStamped>> subgoal_pub_;
  rclcpp::TimerBase::SharedPtr subgoal_timer_;
  nav_msgs::msg::Path global_plan_;
  geometry_msgs::msg::Twist current_velocity_;

  // Adaptive lookahead parameters
  double min_lookahead_dist_;
  double max_lookahead_dist_;
  double lookahead_time_;
};
} // namespace rosnav_rl_planner
