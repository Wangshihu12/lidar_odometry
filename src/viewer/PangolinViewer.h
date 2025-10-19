/**
 * @file      PangolinViewer.h
 * @brief     Pangolin-based 3D viewer for LiDAR odometry visualization.
 * @author    Seungwon Choi
 * @date      2025-09-24
 * @copyright Copyright (c) 2025 Seungwon Choi. All rights reserved.
 *
 * @par License
 * This project is released under the MIT License.
 */

#pragma once

#include <pangolin/display/display.h>
#include <pangolin/display/view.h>
#include <pangolin/handler/handler.h>
#include <pangolin/gl/glinclude.h>
#include <pangolin/gl/gldraw.h>
#include <pangolin/var/var.h>
#include <pangolin/var/varextra.h>
#include <pangolin/display/widgets.h>
#include <Eigen/Dense>
#include <vector>
#include <memory>
#include <mutex>
#include <thread>
#include <atomic>
#include "../util/Types.h"

// Forward declarations
namespace lidar_odometry {
namespace database {
class LidarFrame;
}
}

namespace lidar_odometry {
namespace viewer {

using PointType = util::Point3D;  // Use our point type
using PointCloud = util::PointCloud;
using PointCloudPtr = PointCloud::Ptr;
using PointCloudConstPtr = PointCloud::ConstPtr;
using Vector3f = Eigen::Vector3f;
using Matrix4f = Eigen::Matrix4f;

/**
 * [功能描述]：基于 Pangolin 的 LiDAR 里程计 3D 可视化器
 * 
 * 该可视化器可以显示：
 * - 当前 LiDAR 帧点云（灰色）
 * - 提取的平面特征（红色，较大点）
 * - 相机轨迹
 * - 坐标系和坐标轴
 */
class PangolinViewer {
public:
    /**
     * [功能描述]：构造函数，创建 PangolinViewer 对象
     */
    PangolinViewer();
    
    /**
     * [功能描述]：析构函数，销毁 PangolinViewer 对象并释放资源
     */
    ~PangolinViewer();

    // ===== 初始化和控制 =====
    
    /**
     * [功能描述]：初始化可视化窗口并启动渲染线程
     * @param width：窗口宽度（像素），默认为 1280
     * @param height：窗口高度（像素），默认为 960
     * @return 如果初始化成功返回 true，否则返回 false
     */
    bool initialize(int width = 1280, int height = 960);
    
    /**
     * [功能描述]：关闭可视化器并停止渲染线程
     */
    void shutdown();
    
    /**
     * [功能描述]：检查可视化器是否应该关闭
     * @return 如果请求关闭返回 true，否则返回 false
     */
    bool should_close() const;
    
    /**
     * [功能描述]：检查可视化器是否已准备就绪
     * @return 如果已初始化并准备就绪返回 true，否则返回 false
     */
    bool is_ready() const;
    
    /**
     * [功能描述]：主渲染循环（已从公共接口移除，现在在线程中运行）
     */
    
    /**
     * [功能描述]：将相机重置为默认视角
     */
    void reset_camera();

    // ===== 数据更新 =====
    
    /**
     * [功能描述]：更新当前 LiDAR 帧数据
     * @param lidar_frame：当前 LiDAR 帧的共享指针
     */
    void update_current_frame(std::shared_ptr<database::LidarFrame> lidar_frame);
    
    /**
     * [功能描述]：更新地图点用于可视化
     * @param map_cloud：世界坐标系下的地图点云
     */
    void update_map_points(PointCloudConstPtr map_cloud);
    
    /**
     * [功能描述]：更新 ICP 调试点云用于可视化
     * @param pre_icp_cloud：ICP 前的 LiDAR 特征点（世界坐标系）
     * @param post_icp_cloud：ICP 后的 LiDAR 特征点（世界坐标系）
     */
    void update_icp_debug_clouds(PointCloudConstPtr pre_icp_cloud, 
                                PointCloudConstPtr post_icp_cloud);
    
    /**
     * [功能描述]：添加关键帧用于可视化（使用 get_pose() 进行动态更新）
     * @param keyframe：要添加为关键帧的帧对象
     */
    void add_keyframe(std::shared_ptr<database::LidarFrame> keyframe);
    
    /**
     * [功能描述]：清除所有关键帧
     */
    void clear_keyframes();
    
    /**
     * [功能描述]：更新最后一个关键帧用于局部地图可视化
     * @param last_keyframe：最后一个关键帧的指针（将使用 get_local_map()）
     */
    void update_last_keyframe(std::shared_ptr<database::LidarFrame> last_keyframe);
    
    /**
     * [功能描述]：将帧添加到轨迹中（将使用 get_pose() 进行动态更新）
     * @param frame：要添加到轨迹的帧
     */
    void add_trajectory_frame(std::shared_ptr<database::LidarFrame> frame);
    
    /**
     * [功能描述]：从位姿图优化更新优化后的轨迹
     * @param optimized_poses：关键帧 ID 到优化后位姿的映射
     */
    void update_optimized_trajectory(const std::map<int, Matrix4f>& optimized_poses);
    
    // ===== UI 控制 =====
    
    /**
     * [功能描述]：检查是否启用了自动模式
     * @return 如果启用了自动模式返回 true，否则返回 false
     */
    bool is_auto_mode_enabled() const;
    
    /**
     * [功能描述]：检查是否请求了完成操作
     * @return 如果按下了完成按钮返回 true，否则返回 false
     */
    bool is_finish_requested() const;
    
    /**
     * [功能描述]：检查是否请求了前进一步
     * @return 如果按下了前进按钮返回 true，否则返回 false
     */
    bool is_step_forward_requested();
    
    /**
     * [功能描述]：处理键盘输入
     * @param auto_play：自动播放模式标志的引用
     * @param step_mode：步进模式标志的引用
     * @param advance_frame：前进帧标志的引用
     */
    void process_keyboard_input(bool& auto_play, bool& step_mode, bool& advance_frame);

private:
    // ===== Pangolin 组件 =====
    pangolin::OpenGlRenderState m_cam_state;  // OpenGL 相机渲染状态
    pangolin::View m_display_3d;              // 3D 显示视图
    pangolin::View m_display_panel;           // UI 面板视图
    
    // ===== 数据存储 =====
    std::shared_ptr<database::LidarFrame> m_current_frame;  ///< 当前 LiDAR 帧
    std::vector<std::shared_ptr<database::LidarFrame>> m_trajectory_frames; ///< 轨迹的所有帧（使用 get_pose() 进行动态更新）
    std::vector<Matrix4f> m_optimized_trajectory;           ///< PGO 优化后的轨迹（用于调试）
    
    // ===== 关键帧数据 =====
    std::vector<std::shared_ptr<database::LidarFrame>> m_keyframes; ///< 关键帧对象（使用 get_pose() 进行动态更新）
    
    // ===== 新的可视化数据 =====
    PointCloudConstPtr m_map_cloud;                        ///< 地图点（世界坐标系）- 灰色
    PointCloudConstPtr m_pre_icp_cloud;                    ///< ICP 前的 LiDAR 特征（世界坐标系）- 蓝色
    PointCloudConstPtr m_post_icp_cloud;                   ///< ICP 后的 LiDAR 特征（世界坐标系）- 红色
    std::shared_ptr<database::LidarFrame> m_last_keyframe; ///< 最后一个关键帧，用于局部地图可视化
    
    // ===== 线程安全 =====
    mutable std::mutex m_data_mutex;  // 数据互斥锁，保护共享数据访问
    
    // ===== 线程管理 =====
    std::thread m_render_thread;                       ///< 渲染线程
    std::atomic<bool> m_should_stop;                   ///< 线程停止标志，原子类型
    std::atomic<bool> m_thread_ready;                  ///< 线程就绪标志，原子类型
    
    // ===== UI 变量 =====
    pangolin::Var<bool> m_auto_mode;                   ///< 自动模式复选框
    pangolin::Var<bool> m_show_point_cloud;            ///< 显示 LiDAR 点云复选框（红-蓝色）
    pangolin::Var<bool> m_show_features;               ///< 显示 LiDAR 特征复选框（薄荷色）
    pangolin::Var<bool> m_show_trajectory;             ///< 显示估计轨迹复选框
    pangolin::Var<bool> m_show_keyframes;              ///< 显示关键帧复选框
    pangolin::Var<bool> m_show_keyframe_map;           ///< 显示最后一个关键帧地图复选框
    pangolin::Var<bool> m_show_coordinate_frame;       ///< 显示坐标系复选框
    pangolin::Var<bool> m_top_view_follow;             ///< 俯视跟随模式复选框
    pangolin::Var<bool> m_step_forward_button;         ///< 前进按钮
    pangolin::Var<bool> m_finish_button;               ///< 完成按钮
    pangolin::Var<int> m_frame_id;                     ///< 当前帧 ID
    pangolin::Var<int> m_total_points;                 ///< 帧中的总点数
    pangolin::Var<int> m_feature_count;                ///< 特征点数量
    
    // ===== 显示设置 =====
    float m_point_size;                                 ///< 点云点大小
    float m_feature_point_size;                        ///< 特征点大小
    float m_trajectory_width;                          ///< 轨迹线宽度
    float m_coordinate_frame_size;                     ///< 坐标系轴长度
    float m_coordinate_frame_width;                    ///< 坐标系线宽度
    
    // ===== 状态 =====
    bool m_initialized;                                 ///< 初始化状态
    bool m_finish_pressed;                             ///< 完成按钮状态
    bool m_step_forward_pressed;                       ///< 前进按钮状态
    
    // ===== 内部方法 =====
    
    /**
     * [功能描述]：设置 UI 面板
     */
    void setup_panels();
    
    /**
     * [功能描述]：主渲染循环，在独立线程中运行
     */
    void render_loop();
    
    /**
     * [功能描述]：绘制 3D 网格
     */
    void draw_grid();
    
    /**
     * [功能描述]：绘制坐标轴
     */
    void draw_coordinate_axes();
    
    /**
     * [功能描述]：绘制地图点（世界坐标系），使用灰色
     */
    void draw_map_points();
    
    /**
     * [功能描述]：绘制 ICP 前的 LiDAR 特征点（世界坐标系），使用蓝色
     */
    void draw_pre_icp_features();
    
    /**
     * [功能描述]：绘制 ICP 后的 LiDAR 特征点（世界坐标系），使用红色
     */
    void draw_post_icp_features();
    
    /**
     * [功能描述]：绘制点云
     */
    void draw_point_cloud();
    
    /**
     * [功能描述]：使用指定帧数据绘制点云
     * @param frame：包含点云数据的 LiDAR 帧
     */
    void draw_point_cloud_with_frame(std::shared_ptr<database::LidarFrame> frame);
    
    /**
     * [功能描述]：绘制平面特征
     */
    void draw_plane_features();
    
    /**
     * [功能描述]：绘制轨迹
     */
    void draw_trajectory();
    
    /**
     * [功能描述]：使用指定的轨迹数据绘制轨迹
     * @param trajectory：组成轨迹的位姿向量
     */
    void draw_trajectory_with_data(const std::vector<Matrix4f>& trajectory);
    
    /**
     * [功能描述]：使用帧对象绘制轨迹（使用 get_pose() 进行动态更新）
     * @param frames：组成轨迹的帧向量
     */
    void draw_trajectory_with_frames(const std::vector<std::shared_ptr<database::LidarFrame>>& frames);
    
    /**
     * [功能描述]：将关键帧绘制为坐标轴
     */
    void draw_keyframes();
    
    /**
     * [功能描述]：将最后一个关键帧的地图点绘制为较大的点
     */
    void draw_last_keyframe_map();
    
    /**
     * [功能描述]：绘制当前位姿
     */
    void draw_current_pose();
    
    /**
     * [功能描述]：使用指定帧数据绘制当前位姿
     * @param frame：包含位姿数据的 LiDAR 帧
     */
    void draw_current_pose_with_frame(std::shared_ptr<database::LidarFrame> frame);
    
    /**
     * [功能描述]：将 Point3D 点转换为 Eigen 向量
     * @param point：Point3D 类型的点
     * @return 转换后的 Eigen 向量
     */
    Vector3f pcl_to_eigen(const PointType& point) const;
};

} // namespace viewer
} // namespace lidar_odometry
