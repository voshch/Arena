#include <deque>

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <tf2_msgs/msg/tf_message.hpp>
#include <tf2_ros/qos.hpp>
#include <tf2_ros/transform_broadcaster.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Vector3.hpp>

class PoseToTF : public rclcpp::Node
{
public:
  PoseToTF()
  : Node("pose_to_tf")
  {
    this->declare_parameter<std::string>("parent_frame", "odom");
    this->declare_parameter<std::string>("child_frame", "base_link");
    // empty takes the poses from TF, where the simulator already publishes them
    this->declare_parameter<std::string>("pose_topic", "pose");
    // empty publishes the pose itself as odometry
    this->declare_parameter<std::string>("odom_in_topic", "");
    this->declare_parameter<std::string>("odom_topic", "odom");

    parent_frame_ = this->get_parameter("parent_frame").as_string();
    child_frame_ = this->get_parameter("child_frame").as_string();
    std::string pose_topic = this->get_parameter("pose_topic").as_string();
    std::string odom_in_topic = this->get_parameter("odom_in_topic").as_string();

    if (pose_topic.empty()) {
      tf_subscription_ = this->create_subscription<tf2_msgs::msg::TFMessage>(
        "/tf", tf2_ros::DynamicListenerQoS(), std::bind(&PoseToTF::tf_callback, this, std::placeholders::_1));
    } else {
      subscription_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
        pose_topic, 10, std::bind(&PoseToTF::topic_callback, this, std::placeholders::_1));
      tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(this);
    }

    odom_publisher_ = this->create_publisher<nav_msgs::msg::Odometry>(
      this->get_parameter("odom_topic").as_string(), 10);
    if (!odom_in_topic.empty()) {
      odom_subscription_ = this->create_subscription<nav_msgs::msg::Odometry>(
        odom_in_topic, 10, std::bind(&PoseToTF::odom_callback, this, std::placeholders::_1));
    }
  }

private:
  void topic_callback(const geometry_msgs::msg::PoseStamped::SharedPtr msg)
  {
    geometry_msgs::msg::TransformStamped transform_stamped;

    transform_stamped.header.stamp = msg->header.stamp;
    transform_stamped.header.frame_id = parent_frame_;
    transform_stamped.child_frame_id = child_frame_;

    transform_stamped.transform.translation.x = msg->pose.position.x;
    transform_stamped.transform.translation.y = msg->pose.position.y;
    transform_stamped.transform.translation.z = msg->pose.position.z;
    transform_stamped.transform.rotation = msg->pose.orientation;

    tf_broadcaster_->sendTransform(transform_stamped);
    take_pose(msg);
  }

  void tf_callback(const tf2_msgs::msg::TFMessage::SharedPtr msg)
  {
    for (const auto & transform : msg->transforms) {
      if (transform.header.frame_id != parent_frame_ || transform.child_frame_id != child_frame_) {
        continue;
      }
      auto pose = std::make_shared<geometry_msgs::msg::PoseStamped>();
      pose->header = transform.header;
      pose->pose.position.x = transform.transform.translation.x;
      pose->pose.position.y = transform.transform.translation.y;
      pose->pose.position.z = transform.transform.translation.z;
      pose->pose.orientation = transform.transform.rotation;
      take_pose(pose);
    }
  }

  void take_pose(const geometry_msgs::msg::PoseStamped::SharedPtr & msg)
  {
    if (!odom_subscription_) {
      publish_pose_odom(*msg);
    }
    pose_ = msg;
    if (odom_subscription_) {
      poses_.push_back(msg);
      if (poses_.size() > kHistory) {
        poses_.pop_front();
      }
      publish_controller_odom();
    }
  }

  void publish_pose_odom(const geometry_msgs::msg::PoseStamped & msg)
  {
    nav_msgs::msg::Odometry odom;
    odom.header.stamp = msg.header.stamp;
    odom.header.frame_id = parent_frame_;
    odom.child_frame_id = child_frame_;
    odom.pose.pose = msg.pose;
    if (pose_) {
      const double dt = (rclcpp::Time(msg.header.stamp) - rclcpp::Time(pose_->header.stamp)).seconds();
      if (dt <= 0.0) {
        return;
      }
      const auto & a = pose_->pose;
      const auto & b = msg.pose;
      tf2::Quaternion qa(a.orientation.x, a.orientation.y, a.orientation.z, a.orientation.w);
      tf2::Quaternion qb(b.orientation.x, b.orientation.y, b.orientation.z, b.orientation.w);
      tf2::Vector3 velocity = tf2::quatRotate(qb.inverse(), tf2::Vector3(
        b.position.x - a.position.x, b.position.y - a.position.y, b.position.z - a.position.z) / dt);
      tf2::Quaternion delta = qa.inverse() * qb;
      if (delta.getW() < 0.0) {
        delta = tf2::Quaternion(-delta.getX(), -delta.getY(), -delta.getZ(), -delta.getW());
      }
      tf2::Vector3 angular = delta.getAxis() * (delta.getAngle() / dt);
      if (velocity.length() > kTeleportSpeed || angular.length() > kTeleportSpeed) {
        velocity.setZero();
        angular.setZero();
      }
      odom.twist.twist.linear.x = velocity.x();
      odom.twist.twist.linear.y = velocity.y();
      odom.twist.twist.linear.z = velocity.z();
      odom.twist.twist.angular.x = angular.x();
      odom.twist.twist.angular.y = angular.y();
      odom.twist.twist.angular.z = angular.z();
    }
    odom_publisher_->publish(odom);
  }

  void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    odoms_.push_back(msg);
    if (odoms_.size() > kHistory) {
      odoms_.pop_front();
    }
    publish_controller_odom();
  }

  // Publishes each odometry message once the pose of its own stamp is known
  void publish_controller_odom()
  {
    while (!odoms_.empty() && !poses_.empty()) {
      const rclcpp::Time stamp(odoms_.front()->header.stamp);
      if (rclcpp::Time(poses_.back()->header.stamp) < stamp) {
        return;
      }
      auto pose = poses_.front();
      for (const auto & candidate : poses_) {
        if (rclcpp::Time(candidate->header.stamp) <= stamp) {
          pose = candidate;
        }
      }
      auto odom = odoms_.front();
      odoms_.pop_front();
      odom->header.frame_id = parent_frame_;
      odom->child_frame_id = child_frame_;
      odom->pose.pose = pose->pose;
      odom_publisher_->publish(*odom);
    }
  }

  static constexpr std::size_t kHistory = 50;
  static constexpr double kTeleportSpeed = 20.0;

  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr subscription_;
  rclcpp::Subscription<tf2_msgs::msg::TFMessage>::SharedPtr tf_subscription_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_subscription_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_publisher_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  geometry_msgs::msg::PoseStamped::SharedPtr pose_;
  std::deque<geometry_msgs::msg::PoseStamped::SharedPtr> poses_;
  std::deque<nav_msgs::msg::Odometry::SharedPtr> odoms_;
  std::string parent_frame_;
  std::string child_frame_;
};

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PoseToTF>());
  rclcpp::shutdown();
  return 0;
}
