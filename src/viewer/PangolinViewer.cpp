/**
 * @file      PangolinViewer.cpp
 * @brief     Implementation of Pangolin-based 3D viewer for LiDAR odometry.
 * @author    Seungwon Choi
 * @date      2025-09-24
 * @copyright Copyright (c) 2025 Seungwon Choi. All rights reserved.
 *
 * @par License
 * This project is released under the MIT License.
 */

#include "PangolinViewer.h"
#include "../database/LidarFrame.h"
#include "../processing/FeatureExtractor.h"
#include "../util/Config.h"
#include <spdlog/spdlog.h>
#include <iostream>
#include <cmath>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace lidar_odometry {
namespace viewer {

/**
 * [功能描述]：PangolinViewer 构造函数，初始化所有成员变量和 UI 控件
 */
PangolinViewer::PangolinViewer()
    : m_should_stop(false)                // 线程停止标志，初始化为 false
    , m_thread_ready(false)               // 线程就绪标志，初始化为 false
    , m_auto_mode("ui.1. Auto Mode", true, true)  // 自动模式开关，默认开启
    , m_show_point_cloud("ui.3. Show Point Cloud (Red-Blue)", true, true)  // 显示点云开关（红-蓝色），默认开启
    , m_show_features("ui.4. Show Features (Mint)", true, true)            // 显示特征点开关（薄荷色），默认开启
    , m_show_trajectory("ui.5. Show Trajectory", true, true)               // 显示轨迹开关，默认开启
    , m_show_keyframes("ui.6. Show Keyframes", true, true)                 // 显示关键帧开关，默认开启
    , m_show_keyframe_map("ui.7. Show Keyframe Map (Gray)", true, true)   // 显示关键帧地图开关（灰色），默认开启
    , m_show_coordinate_frame("ui.8. Show Coordinate Frame", true, true)  // 显示坐标系开关，默认开启
    , m_top_view_follow("ui.9. Top View Follow", false, true)              // 俯视跟随模式，默认关闭
    , m_step_forward_button("ui.10. Step Forward", false, false)           // 前进按钮，初始未按下
    , m_finish_button("ui.11. Finish & Exit", false, false)                // 完成并退出按钮，初始未按下
    , m_frame_id("info.Frame ID", 0)          // 当前帧 ID 显示，初始值为 0
    , m_total_points("info.Total Points", 0)  // 总点数显示，初始值为 0
    , m_feature_count("info.Feature Count", 0)  // 特征点数量显示，初始值为 0
    , m_point_size(1.0f)                      // 点云点大小，默认 1.0 像素
    , m_feature_point_size(5.0f)              // 特征点大小，默认 5.0 像素（较大以便区分）
    , m_trajectory_width(2.0f)                // 轨迹线宽度，默认 2.0 像素
    , m_coordinate_frame_size(3.0f)           // 坐标系轴长度，默认 3.0 米
    , m_coordinate_frame_width(4.0f)          // 坐标系轴线宽度，默认 4.0 像素
    , m_initialized(false)                    // 初始化状态标志，初始为 false
    , m_finish_pressed(false)                 // 完成按钮按下状态，初始为 false
    , m_step_forward_pressed(false)           // 前进按钮按下状态，初始为 false
{
    // 应用配置文件中的初始设置
    try {
        // 获取配置管理器实例的配置
        const auto& config = util::ConfigManager::instance().get_config();
        
        // 应用俯视跟随模式设置
        m_top_view_follow = config.top_view_follow;
        
        // 应用坐标系设置（从配置文件读取）
        m_coordinate_frame_size = static_cast<float>(config.coordinate_frame_size);    // 坐标轴长度
        m_coordinate_frame_width = static_cast<float>(config.coordinate_frame_width);  // 坐标轴线宽
        
        // 记录配置应用成功的日志信息
        spdlog::info("[PangolinViewer] Config applied - top_view_follow: {}, coord_size: {}, coord_width: {}", 
                    config.top_view_follow, m_coordinate_frame_size, m_coordinate_frame_width);
        
        // 调试：检查 UI 设置是否正确应用
        spdlog::info("[PangolinViewer] UI state - top_view_follow: {}", 
                    m_top_view_follow.Get());
    } catch (const std::exception& e) {
        // 如果配置加载失败，记录警告信息并使用默认值
        spdlog::warn("[PangolinViewer] Could not load config settings: {}", e.what());
    }
}

PangolinViewer::~PangolinViewer() {
    shutdown();
}

/**
 * [功能描述]：初始化可视化窗口并启动渲染线程
 * @param width：窗口宽度（像素）
 * @param height：窗口高度（像素）
 * @return 如果初始化成功返回 true，否则返回 false
 */
bool PangolinViewer::initialize(int width, int height) {
    spdlog::info("[PangolinViewer] Starting initialization with window size {}x{}", width, height);
    
    // 启动渲染线程前的准备工作
    m_should_stop = false;   // 重置停止标志
    m_thread_ready = false;  // 重置就绪标志
    
    // 创建独立的渲染线程（OpenGL 上下文必须在渲染线程中创建）
    m_render_thread = std::thread([this, width, height]() {
        try {
            // 在渲染线程中创建 OpenGL 窗口和 Pangolin 绑定
            pangolin::CreateWindowAndBind("LiDAR Odometry with Probabilistic Kernel Optimization (PKO)", width, height);
            
            // 启用深度测试，确保 3D 物体的前后关系正确
            glEnable(GL_DEPTH_TEST);
            
            // 启用混合模式，支持透明度效果
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);  // 设置标准的 alpha 混合函数

            // 设置 3D 相机用于导航
            float fx = width * 0.7f;   // 焦距 x，设为窗口宽度的 0.7 倍
            float fy = height * 0.7f;  // 焦距 y，设为窗口高度的 0.7 倍
            m_cam_state = pangolin::OpenGlRenderState(
                // 投影矩阵：定义相机的内参和视锥体
                pangolin::ProjectionMatrix(width, height, fx, fy, width/2, height/2, 0.1, 1000),
                // 模型视图矩阵：相机位置在 (-5, -5, 5)，看向原点 (0, 0, 0)，Z 轴向上
                pangolin::ModelViewLookAt(-5, -5, 5, 0, 0, 0, pangolin::AxisZ)
            );

            // 设置显示面板（3D 视图和 UI 控制面板）
            setup_panels();

            // 设置背景清除颜色为深色（深蓝灰色）
            glClearColor(0.1f, 0.1f, 0.15f, 1.0f);

            // 标记初始化完成
            m_initialized = true;
            m_thread_ready = true;  // 通知主线程渲染线程已就绪
            spdlog::info("[PangolinViewer] Render thread initialized successfully");

            // 运行主渲染循环（该函数会一直运行直到窗口关闭）
            render_loop();
            
        } catch (const std::exception& e) {
            // 捕获初始化或渲染过程中的异常
            spdlog::error("[PangolinViewer] Exception in render thread: {}", e.what());
            m_initialized = false;
            m_thread_ready = false;
            return;
        }
        
        // 清理资源
        try {
            // 销毁 Pangolin 窗口
            pangolin::DestroyWindow("LiDAR Odometry with Probabilistic Kernel Optimization (PKO)");
        } catch (const std::exception& e) {
            // 清理过程中的异常不应导致程序崩溃，只记录警告
            spdlog::warn("[PangolinViewer] Exception during window cleanup: {}", e.what());
        }
        m_initialized = false;  // 重置初始化标志
        spdlog::info("[PangolinViewer] Render thread finished");
    });
    
    // 等待渲染线程就绪，设置 10 秒超时
    auto timeout = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!m_thread_ready && !m_should_stop && std::chrono::steady_clock::now() < timeout) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));  // 每 50 毫秒检查一次
    }
    
    // 检查线程是否在超时前成功初始化
    if (!m_thread_ready) {
        spdlog::error("[PangolinViewer] Failed to initialize render thread within timeout");
        m_should_stop = true;  // 设置停止标志
        // 等待线程结束
        if (m_render_thread.joinable()) {
            m_render_thread.join();
        }
        return false;
    }
    
    spdlog::info("[PangolinViewer] Initialized successfully with window size {}x{}", width, height);
    return m_thread_ready;  // 返回初始化结果
}

/**
 * [功能描述]：设置 UI 面板和 3D 显示区域的布局
 */
void PangolinViewer::setup_panels() {
    // UI 面板宽度比例（0.2 表示占屏幕宽度的 20%）
    float ui_panel_ratio = 0.2f;
    
    // 创建主 3D 视图（占据右侧剩余空间，即屏幕的 80%）
    m_display_3d = pangolin::CreateDisplay()
        // 设置边界：底部 0.0，顶部 1.0（全高），左边界为 ui_panel_ratio，右边界 1.0
        .SetBounds(0.0, 1.0, pangolin::Attach::Frac(ui_panel_ratio), 1.0)
        // 设置 3D 交互处理器，允许用户通过鼠标操作相机
        .SetHandler(new pangolin::Handler3D(m_cam_state));
    
    // 创建 UI 控制面板区域（占据左侧 20% 的屏幕空间）
    pangolin::View& d_panel = pangolin::CreatePanel("ui")
        // 设置边界：底部 0.0，顶部 1.0（全高），左边界 0.0，右边界为 ui_panel_ratio
        .SetBounds(0.0, 1.0, 0.0, pangolin::Attach::Frac(ui_panel_ratio));
    
    spdlog::info("[PangolinViewer] UI panel and 3D display created successfully");
}

void PangolinViewer::shutdown() {
    if (m_initialized || m_thread_ready) {
        spdlog::info("[PangolinViewer] Shutting down viewer...");
        m_should_stop = true;
        
        if (m_render_thread.joinable()) {
            m_render_thread.join();
        }
        
        m_initialized = false;
        m_thread_ready = false;
        spdlog::info("[PangolinViewer] Viewer shutdown completed");
    }
}

bool PangolinViewer::should_close() const {
    return m_should_stop || m_finish_pressed;
}

bool PangolinViewer::is_ready() const {
    return m_thread_ready;
}

/**
 * [功能描述]：主渲染循环，在独立线程中运行，持续绘制 3D 场景和处理用户交互
 */
void PangolinViewer::render_loop() {
    spdlog::info("[PangolinViewer] Starting render loop");
    
    // 主渲染循环，持续运行直到收到停止信号
    while (!m_should_stop) {
        // 检查 Pangolin 窗口是否应该退出（用户点击关闭按钮等）
        if (pangolin::ShouldQuit()) {
            spdlog::info("[PangolinViewer] Pangolin quit requested");
            m_should_stop = true;
            break;
        }

        // 清除屏幕的颜色缓冲和深度缓冲
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        // 激活 3D 显示视图并应用相机状态
        m_display_3d.Activate(m_cam_state);

        // 一次性复制所有需要的数据（使用单次锁），避免在渲染过程中多次加锁
        std::shared_ptr<database::LidarFrame> current_frame;
        std::vector<std::shared_ptr<database::LidarFrame>> trajectory_frames_copy;
        std::vector<Matrix4f> optimized_trajectory_copy;
        PointCloudConstPtr map_cloud_copy;
        PointCloudConstPtr pre_icp_cloud_copy;
        PointCloudConstPtr post_icp_cloud_copy;

        // spdlog::info("[PangolinViewer] Acquiring data lock for rendering");
        
        {
            // 使用互斥锁保护共享数据的访问
            std::lock_guard<std::mutex> lock(m_data_mutex);
            current_frame = m_current_frame;
            trajectory_frames_copy = m_trajectory_frames;
            optimized_trajectory_copy = m_optimized_trajectory;
            map_cloud_copy = m_map_cloud;
            pre_icp_cloud_copy = m_pre_icp_cloud;
            post_icp_cloud_copy = m_post_icp_cloud;
        }  // 锁在此处自动释放


        // spdlog::info("[PangolinViewer] After acquiring data lock for rendering");

        // 绘制 3D 内容 - 不再需要锁，使用本地副本
        // 网格绘制已禁用
        // if (m_show_grid.Get()) {
        //     draw_grid();
        // }

        // 如果启用，绘制世界坐标系轴
        if (m_show_coordinate_frame.Get()) {
            draw_coordinate_axes();
        }

        // // 绘制地图点（灰色）- 使用本地副本 - 已禁用
        // if (m_show_map_points.Get() && map_cloud_copy) {
        //     glPointSize(m_point_size);
        //     glColor3f(0.5f, 0.5f, 0.5f); // Gray
        //     glBegin(GL_POINTS);
        //     for (const auto& point : *map_cloud_copy) {
        //         glVertex3f(point.x, point.y, point.z);
        //     }
        //     glEnd();
        // }

        // 绘制当前帧的点云 - 使用本地副本
        if (m_show_point_cloud.Get() && current_frame) {
            draw_point_cloud_with_frame(current_frame);
        }

        // 绘制特征点（薄荷色）- 使用本地副本
        if (m_show_features.Get() && current_frame) {
            auto feature_cloud = current_frame->get_feature_cloud();
            if (feature_cloud && !feature_cloud->empty()) {
                // 将特征点从局部坐标系转换到世界坐标系
                Eigen::Matrix4f transform_matrix = current_frame->get_pose().matrix().cast<float>();
                
                glPointSize(7.0f);  // 设置较大的点尺寸以便于识别
                glColor3f(0.4f, 0.9f, 0.8f);  // 薄荷色
                glBegin(GL_POINTS);
                for (const auto& point : *feature_cloud) {
                    // 将点转换到世界坐标系
                    Eigen::Vector4f local_point(point.x, point.y, point.z, 1.0f);
                    Eigen::Vector4f world_point = transform_matrix * local_point;
                    glVertex3f(world_point.x(), world_point.y(), world_point.z());
                }
                glEnd();
                glPointSize(1.0f);  // 恢复默认点大小
            }
        }

        // 蓝色和红色 ICP 调试点云已禁用
        // if (m_show_pre_icp_features.Get() && pre_icp_cloud_copy) { ... }
        // if (m_show_post_icp_features.Get() && post_icp_cloud_copy) { ... }

        // 绘制轨迹 - 使用本地副本
        if (m_show_trajectory.Get() && trajectory_frames_copy.size() > 1) {
            draw_trajectory_with_frames(trajectory_frames_copy);
        }
        
        // // 绘制优化后的轨迹（PGO 调试）- 绿色加粗 - 已禁用
        // if (optimized_trajectory_copy.size() > 1) {
        //     glLineWidth(m_trajectory_width * 2.0f);  // Thicker line
        //     glColor3f(0.0f, 1.0f, 0.0f);  // Bright green
        //     
        //     glBegin(GL_LINE_STRIP);
        //     for (const auto& pose : optimized_trajectory_copy) {
        //         Vector3f position = pose.block<3, 1>(0, 3);
        //         glVertex3f(position.x(), position.y(), position.z());
        //     }
        //     glEnd();
        //     
        //     glLineWidth(1.0f);
        // }

        // 绘制关键帧（以坐标轴形式显示）
        if (m_show_keyframes.Get()) {
            draw_keyframes();
        }

        // 绘制最后一个关键帧的地图点
        if (m_show_keyframe_map.Get()) {
            draw_last_keyframe_map();
        }

        // 绘制当前位姿（坐标轴）- 使用本地副本
        if (current_frame) {
            draw_current_pose_with_frame(current_frame);
        }

        // 处理相机跟随模式 - 使用本地副本
        if (current_frame) {
            // 获取当前帧的位置
            Vector3f pos = current_frame->get_pose().translation();
            
            // 如果启用了俯视跟随模式
            if (m_top_view_follow.Get()) {
                // 俯视跟随模式，支持用户缩放
                static float base_height = 50.0f;  // 基础高度（相机距离地面的高度）
                static Eigen::Vector3f last_pos = pos;
                
                // 平滑位置跟随（避免相机抖动）
                float follow_speed = 0.1f;  // 跟随速度（0~1）
                Eigen::Vector3f smooth_pos = last_pos + follow_speed * (pos - last_pos);
                last_pos = smooth_pos;
                
                // 使用 Follow 方法，允许用户在跟随时进行缩放和平移
                pangolin::OpenGlMatrix follow_matrix = pangolin::OpenGlMatrix::Translate(
                    smooth_pos.x(), smooth_pos.y(), smooth_pos.z()
                );
                
                // 设置相机跟随位置（true 表示也跟随旋转）
                m_cam_state.Follow(follow_matrix, true);
                
                // 在首次激活时设置一个良好的默认俯视视角
                static bool first_activation = true;
                if (first_activation) {
                    pangolin::OpenGlMatrix initial_view = pangolin::ModelViewLookAt(
                        smooth_pos.x(), smooth_pos.y(), smooth_pos.z() + base_height,  // 相机位置（在目标上方）
                        smooth_pos.x(), smooth_pos.y(), smooth_pos.z(),                // 目标位置
                        0, 1, 0  // 上方向为 Y 轴
                    );
                    m_cam_state.SetModelViewMatrix(initial_view);
                    first_activation = false;
                }
            }
        }

        // 检查 UI 按钮状态和变化
        // 检查完成按钮是否被按下
        if (m_finish_button.Get()) {
            spdlog::info("[PangolinViewer] Finish button pressed");
            m_finish_pressed = true;
            m_should_stop = true;
        }
        
        // 检查前进按钮是否被按下
        if (Pushed(m_step_forward_button)) {
            spdlog::info("[PangolinViewer] Step Forward button pressed");
            m_step_forward_pressed = true;
        }

        // 处理 UI 变量变化和模式切换
        static int ui_update_counter = 0;
        if (++ui_update_counter % 10 == 1) {  // 每 10 帧检查一次（更频繁地检查）
            // 访问所有 UI 变量以确保它们在面板中正确渲染
            bool auto_mode = m_auto_mode.Get();
            bool show_point_cloud = m_show_point_cloud.Get();
            bool show_features = m_show_features.Get();
            bool show_trajectory = m_show_trajectory.Get();
            bool show_coord = m_show_coordinate_frame.Get();
            
            // 处理自动模式变化（已移除跟随相机处理）
            static bool prev_auto = auto_mode;
            
            if (auto_mode != prev_auto) {
                prev_auto = auto_mode;
            }
        }

        // 交换前后缓冲区并处理窗口事件
        pangolin::FinishFrame();
        
        // 维持较高的帧率以实现更流畅的相机移动（60 FPS，即每帧 16 毫秒）
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }
    
    spdlog::info("[PangolinViewer] Render loop finished");
}

void PangolinViewer::reset_camera() {
    m_cam_state.SetModelViewMatrix(
        pangolin::ModelViewLookAt(-5, -5, 5, 0, 0, 0, pangolin::AxisZ)
    );
}

// ===== Data Update Methods =====

/**
 * [功能描述]：更新当前 LiDAR 帧数据并同步 UI 显示信息
 * @param lidar_frame：当前 LiDAR 帧的共享指针
 */
void PangolinViewer::update_current_frame(std::shared_ptr<database::LidarFrame> lidar_frame) {

    // 使用互斥锁保护共享数据的线程安全访问
    std::lock_guard<std::mutex> lock(m_data_mutex);
    m_current_frame = lidar_frame;

    
    if (lidar_frame) {
        // 更新帧信息显示到 UI 面板
        m_frame_id = static_cast<int>(lidar_frame->get_frame_id());  // 更新当前帧 ID
        
        // 获取处理后的点云并更新总点数
        auto point_cloud = lidar_frame->get_processed_cloud();
        m_total_points = point_cloud ? static_cast<int>(point_cloud->size()) : 0;
        
        // 获取特征点云并更新特征点数量
        auto feature_cloud = lidar_frame->get_feature_cloud();
        m_feature_count = feature_cloud ? static_cast<int>(feature_cloud->size()) : 0;
        
        
        // 将当前位姿添加到轨迹（已禁用，改用 add_trajectory_frame）
        // add_trajectory_pose(lidar_frame->get_pose().matrix());
    }

}

/**
 * [功能描述]：更新地图点云用于可视化
 * @param map_cloud：世界坐标系下的地图点云
 */
void PangolinViewer::update_map_points(PointCloudConstPtr map_cloud) {
    // 使用互斥锁保护共享数据的线程安全访问
    std::lock_guard<std::mutex> lock(m_data_mutex);
    m_map_cloud = map_cloud;
}

/**
 * [功能描述]：更新 ICP 调试点云用于可视化对比
 * @param pre_icp_cloud：ICP 前的 LiDAR 特征点（世界坐标系）
 * @param post_icp_cloud：ICP 后的 LiDAR 特征点（世界坐标系）
 */
void PangolinViewer::update_icp_debug_clouds(PointCloudConstPtr pre_icp_cloud, 
                                            PointCloudConstPtr post_icp_cloud) {
    // 使用互斥锁保护共享数据的线程安全访问
    std::lock_guard<std::mutex> lock(m_data_mutex);
    m_pre_icp_cloud = pre_icp_cloud;    // 更新 ICP 前的点云（用于调试对比）
    m_post_icp_cloud = post_icp_cloud;  // 更新 ICP 后的点云（用于调试对比）
}

/**
 * [功能描述]：将帧添加到轨迹中（使用 get_pose() 动态获取最新位姿）
 * @param frame：要添加到轨迹的帧对象
 */
void PangolinViewer::add_trajectory_frame(std::shared_ptr<database::LidarFrame> frame) {
    // 使用互斥锁保护共享数据的线程安全访问
    std::lock_guard<std::mutex> lock(m_data_mutex);
    m_trajectory_frames.push_back(frame);  // 添加帧到轨迹列表
}

/**
 * [功能描述]：从位姿图优化结果更新优化后的轨迹
 * @param optimized_poses：关键帧 ID 到优化后位姿的映射表
 */
void PangolinViewer::update_optimized_trajectory(const std::map<int, Matrix4f>& optimized_poses) {
    // 使用互斥锁保护共享数据的线程安全访问
    std::lock_guard<std::mutex> lock(m_data_mutex);
    m_optimized_trajectory.clear();  // 清空旧的优化轨迹
    
    // 按关键帧 ID 排序并提取位姿（map 默认按 key 排序）
    for (const auto& [id, pose] : optimized_poses) {
        m_optimized_trajectory.push_back(pose);  // 添加优化后的位姿到轨迹
    }
}

// ===== UI Control Methods =====

/**
 * [功能描述]：检查是否启用了自动模式
 * @return 如果启用了自动模式返回 true，否则返回 false
 */
bool PangolinViewer::is_auto_mode_enabled() const {
    return m_auto_mode.Get();  // 直接从 Pangolin UI 变量获取当前自动模式状态
}

/**
 * [功能描述]：检查是否请求了完成操作
 * @return 如果按下了完成按钮返回 true，否则返回 false
 */
bool PangolinViewer::is_finish_requested() const {
    return m_finish_pressed;  // 返回完成按钮的按下状态
}

/**
 * [功能描述]：检查是否请求了前进一步操作（读取后会重置标志）
 * @return 如果按下了前进按钮返回 true，否则返回 false
 */
bool PangolinViewer::is_step_forward_requested() {
    // 检查前进按钮是否被按下，并重置标志
    if (m_step_forward_pressed) {
        m_step_forward_pressed = false;  // 读取后重置标志，避免重复触发
        return true;
    }
    return false;
}

/**
 * [功能描述]：处理键盘输入和 UI 交互，同步自动/步进模式状态
 * @param auto_play：自动播放模式标志的引用，会被更新
 * @param step_mode：步进模式标志的引用，会被更新
 * @param advance_frame：前进帧标志的引用，会被更新
 */
void PangolinViewer::process_keyboard_input(bool& auto_play, bool& step_mode, bool& advance_frame) {
    // 从 UI 获取当前自动模式的状态
    bool ui_auto_mode = m_auto_mode.Get();
    
    // 如果 UI 复选框状态改变，相应地更新模式
    if (ui_auto_mode && !auto_play) {
        // UI 启用了自动模式 - 从步进模式切换到自动模式
        auto_play = true;
        step_mode = false;
    } else if (!ui_auto_mode && auto_play) {
        // UI 禁用了自动模式 - 从自动模式切换到步进模式
        auto_play = false;
        step_mode = true;
    }
    
    // 在步进模式下，检查是否请求前进
    if (step_mode) {
        // 检查前进按钮是否被按下
        advance_frame = is_step_forward_requested();
    }
}

// ===== Drawing Methods =====

/**
 * [功能描述]：绘制3D参考网格
 * 
 * 在XY平面（Z=0）上绘制正方形网格，用于提供空间参考和尺度感。
 * 网格由浅灰色格线和彩色坐标轴组成，适配LiDAR数据的大尺度场景。
 * 
 * 网格参数：
 * - 大小：40m x 40m（-20m到+20m）
 * - 间隔：1m
 * - 颜色：浅灰色格线，红色X轴，绿色Y轴
 */
void PangolinViewer::draw_grid() {
    const float grid_size = 20.0f;  // 网格半径20米，适配LiDAR场景尺度
    const float step = 1.0f;        // 网格线间隔1米
    
    glLineWidth(1.0f);  // 设置线宽为1像素
    glBegin(GL_LINES);  // 开始绘制线段
    
    // -----------------------------------------------------------
    // 绘制浅灰色网格线
    // -----------------------------------------------------------
    glColor3f(0.6f, 0.6f, 0.6f);  // 设置为浅灰色
    for (float i = -grid_size; i <= grid_size; i += step) {
        // 沿X方向的网格线（平行于Y轴）
        glVertex3f(i, -grid_size, 0.0f);  // 线段起点
        glVertex3f(i, grid_size, 0.0f);   // 线段终点
        
        // 沿Y方向的网格线（平行于X轴）
        glVertex3f(-grid_size, i, 0.0f);  // 线段起点
        glVertex3f(grid_size, i, 0.0f);   // 线段终点
    }
    
    // -----------------------------------------------------------
    // 绘制彩色坐标轴线（覆盖在网格上）
    // -----------------------------------------------------------
    glColor3f(1.0f, 0.0f, 0.0f);  // 设置为红色
    glVertex3f(-grid_size, 0.0f, 0.0f);  // X轴起点
    glVertex3f(grid_size, 0.0f, 0.0f);   // X轴终点
    
    glColor3f(0.0f, 1.0f, 0.0f);  // 设置为绿色
    glVertex3f(0.0f, -grid_size, 0.0f);  // Y轴起点
    glVertex3f(0.0f, grid_size, 0.0f);   // Y轴终点
    
    glEnd();  // 结束线段绘制
    glLineWidth(1.0f);  // 恢复默认线宽
}

/**
 * [功能描述]：绘制世界坐标系的坐标轴
 * 
 * 在原点(0,0,0)处绘制三维坐标轴，用于标识世界坐标系的方向和尺度。
 * 遵循右手坐标系规则：X轴向右（红色），Y轴向前（绿色），Z轴向上（蓝色）
 * 
 * 坐标轴参数：
 * - 长度：由m_coordinate_frame_size控制（通常为1-2米）
 * - 线宽：由m_coordinate_frame_width控制
 * - 颜色：RGB标准色（红X、绿Y、蓝Z）
 */
void PangolinViewer::draw_coordinate_axes() {
    glLineWidth(m_coordinate_frame_width);  // 设置坐标轴线宽（使其更醒目）
    glBegin(GL_LINES);  // 开始绘制线段
    
    // -----------------------------------------------------------
    // X轴 - 红色（向右）
    // -----------------------------------------------------------
    glColor3f(1.0f, 0.0f, 0.0f);  // 纯红色
    glVertex3f(0.0f, 0.0f, 0.0f);  // 原点
    glVertex3f(m_coordinate_frame_size, 0.0f, 0.0f);  // X轴正方向
    
    // -----------------------------------------------------------
    // Y轴 - 绿色（向前）
    // -----------------------------------------------------------
    glColor3f(0.0f, 1.0f, 0.0f);  // 纯绿色
    glVertex3f(0.0f, 0.0f, 0.0f);  // 原点
    glVertex3f(0.0f, m_coordinate_frame_size, 0.0f);  // Y轴正方向
    
    // -----------------------------------------------------------
    // Z轴 - 蓝色（向上）
    // -----------------------------------------------------------
    glColor3f(0.0f, 0.0f, 1.0f);  // 纯蓝色
    glVertex3f(0.0f, 0.0f, 0.0f);  // 原点
    glVertex3f(0.0f, 0.0f, m_coordinate_frame_size);  // Z轴正方向
    
    glEnd();  // 结束线段绘制
    glLineWidth(1.0f);  // 恢复默认线宽
}

/**
 * [功能描述]：绘制当前帧的点云
 * 
 * 渲染当前LiDAR帧的点云数据，使用基于角度的彩色编码便于识别旋转式LiDAR的扫描方向。
 * 点云从局部坐标系变换到世界坐标系后进行绘制。
 * 
 * 可视化特性：
 * - 颜色编码：根据点在XY平面的角度着色（蓝色→紫色→红色）
 * - 坐标变换：局部坐标→世界坐标（使用当前帧的位姿）
 * - 点大小：由m_point_size控制
 * 
 * 颜色方案：
 * - 0° (后方)：蓝色
 * - 90° (右侧)：紫色
 * - 180° (前方)：红色
 * - 270° (左侧)：紫色
 */
void PangolinViewer::draw_point_cloud() {
    // 检查当前帧是否存在
    if (!m_current_frame) {
        return;  // 无当前帧，跳过绘制
    }
    
    // 获取已处理的点云数据（滤波和特征提取后）
    auto point_cloud = m_current_frame->get_processed_cloud();
    if (!point_cloud || point_cloud->empty()) {
        return;  // 点云为空，跳过绘制
    }
    
    // ===================================================================
    // 获取位姿变换矩阵：局部坐标系 → 世界坐标系
    // ===================================================================
    // 从Sophus::SE3转换为Eigen 4x4矩阵
    Eigen::Matrix4f transform_matrix = m_current_frame->get_pose().matrix().cast<float>();
    
    // ===================================================================
    // 绘制点云（带角度颜色编码）
    // ===================================================================
    glPointSize(m_point_size);  // 设置点的渲染大小
    
    glBegin(GL_POINTS);  // 开始绘制点
    for (const auto& point : *point_cloud) {
        // -----------------------------------------------------------
        // 计算点在XY平面的角度（用于颜色编码）
        // -----------------------------------------------------------
        // 使用atan2计算角度，返回范围[-π, π]
        float angle = atan2(point.y, point.x);
        // 转换到[0, 2π]范围
        angle = angle < 0 ? angle + 2.0f * M_PI : angle;
        // 添加180度偏移（调整颜色映射的起始方向）
        angle += M_PI;
        // 确保角度保持在[0, 2π]范围内
        if (angle > 2.0f * M_PI) angle -= 2.0f * M_PI;
        // 归一化到[0, 1]用于颜色插值
        float angle_normalized = angle / (2.0f * M_PI);
        
        // -----------------------------------------------------------
        // 设置基于角度的颜色（蓝→紫→红渐变）
        // -----------------------------------------------------------
        // R通道：随角度从0增加到1（蓝→红）
        // G通道：固定为0.2（暗绿色分量，产生紫色过渡）
        // B通道：随角度从1减少到0（蓝→红）
        glColor3f(angle_normalized, 0.2f, 1.0f - angle_normalized);
        
        // -----------------------------------------------------------
        // 变换点到世界坐标系并绘制
        // -----------------------------------------------------------
        // 构造齐次坐标（添加w=1用于平移变换）
        Eigen::Vector4f local_point(point.x, point.y, point.z, 1.0f);
        // 应用4x4变换矩阵（旋转+平移）
        Eigen::Vector4f world_point = transform_matrix * local_point;
        // 在世界坐标系位置绘制点
        glVertex3f(world_point.x(), world_point.y(), world_point.z());
    }
    glEnd();  // 结束点绘制
    
    glPointSize(1.0f);  // 恢复默认点大小
}

/**
 * [功能描述]：绘制指定帧的点云（带透明度效果）
 * 
 * 渲染指定LiDAR帧的点云数据，与draw_point_cloud()函数相比，本函数具有以下特点：
 * 1. 可以绘制任意指定的帧，而不仅是当前帧
 * 2. 使用更大的点尺寸（5像素），便于区分不同点云层级
 * 3. 启用透明度（alpha=0.7），用于叠加显示多个点云而不完全遮挡
 * 4. 适用于绘制关键帧点云、局部地图点云等辅助可视化
 * 
 * 应用场景：
 * - 显示参考关键帧的点云
 * - 可视化ICP配准中的目标点云
 * - 叠加显示多个历史帧进行对比
 * 
 * @param frame：要绘制的LiDAR帧，包含点云数据和位姿信息
 */
void PangolinViewer::draw_point_cloud_with_frame(std::shared_ptr<database::LidarFrame> frame) {
    // 检查帧指针是否有效
    if (!frame) {
        return;  // 空指针，跳过绘制
    }
    
    // 获取已处理的点云数据（滤波和特征提取后）
    auto point_cloud = frame->get_processed_cloud();
    if (!point_cloud || point_cloud->empty()) {
        return;  // 点云为空，跳过绘制
    }
    
    // ===================================================================
    // 获取位姿变换矩阵：局部坐标系 → 世界坐标系
    // ===================================================================
    // 从Sophus::SE3转换为Eigen 4x4矩阵
    Eigen::Matrix4f transform_matrix = frame->get_pose().matrix().cast<float>();
    
    // ===================================================================
    // 设置绘制参数
    // ===================================================================
    glPointSize(5.0f);  // 设置较大的点尺寸，比地图点云更显眼
    
    // -----------------------------------------------------------
    // 启用OpenGL透明度混合
    // -----------------------------------------------------------
    // 开启混合模式，允许透明度效果
    glEnable(GL_BLEND);
    // 设置混合函数：源颜色按alpha混合，目标颜色按(1-alpha)混合
    // 最终颜色 = src_color * alpha + dst_color * (1 - alpha)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    
    // ===================================================================
    // 绘制点云（带角度颜色编码和透明度）
    // ===================================================================
    glBegin(GL_POINTS);  // 开始绘制点
    for (const auto& point : *point_cloud) {
        // -----------------------------------------------------------
        // 计算点在XY平面的角度（用于颜色编码）
        // -----------------------------------------------------------
        // 使用atan2计算角度，返回范围[-π, π]
        float angle = atan2(point.y, point.x);
        // 转换到[0, 2π]范围
        angle = angle < 0 ? angle + 2.0f * M_PI : angle;
        // 添加180度偏移（调整颜色映射的起始方向）
        angle += M_PI;
        // 确保角度保持在[0, 2π]范围内
        if (angle > 2.0f * M_PI) angle -= 2.0f * M_PI;
        // 归一化到[0, 1]用于颜色插值
        float angle_normalized = angle / (2.0f * M_PI);
        
        // -----------------------------------------------------------
        // 设置基于角度的半透明颜色（蓝→紫→红渐变）
        // -----------------------------------------------------------
        // 使用glColor4f而不是glColor3f，第4个参数是alpha通道
        // R通道：随角度从0增加到1（蓝→红）
        // G通道：固定为0.2（暗绿色分量，产生紫色过渡）
        // B通道：随角度从1减少到0（蓝→红）
        // Alpha：0.7表示70%不透明度，允许看到后面的点云
        glColor4f(angle_normalized, 0.2f, 1.0f - angle_normalized, 0.7f);
        
        // -----------------------------------------------------------
        // 变换点到世界坐标系并绘制
        // -----------------------------------------------------------
        // 构造齐次坐标（添加w=1用于平移变换）
        Eigen::Vector4f local_point(point.x, point.y, point.z, 1.0f);
        // 应用4x4变换矩阵（旋转+平移）
        Eigen::Vector4f world_point = transform_matrix * local_point;
        // 在世界坐标系位置绘制点
        glVertex3f(world_point.x(), world_point.y(), world_point.z());
    }
    glEnd();  // 结束点绘制
    
    glPointSize(1.0f);  // 恢复默认点大小
}

void PangolinViewer::draw_plane_features() {
    if (!m_current_frame) {
        return;
    }
    
    auto feature_cloud = m_current_frame->get_feature_cloud();
    if (!feature_cloud || feature_cloud->empty()) {
        return;
    }
    
    glPointSize(m_feature_point_size);
    glColor3f(1.0f, 0.5f, 0.0f); // Orange for plane features
    
    glBegin(GL_POINTS);
    for (const auto& point : *feature_cloud) {
        glVertex3f(point.x, point.y, point.z);
    }
    glEnd();
    
    glPointSize(1.0f);
}

void PangolinViewer::draw_trajectory() {
    if (m_trajectory_frames.size() < 2) {
        return;
    }
    
    glLineWidth(m_trajectory_width);
    glColor3f(1.0f, 1.0f, 0.0f); // Yellow trajectory
    
    glBegin(GL_LINE_STRIP);
    for (const auto& frame : m_trajectory_frames) {
        if (frame) {
            Vector3f position = frame->get_pose().translation();
            glVertex3f(position.x(), position.y(), position.z());
        }
    }
    glEnd();
    
    glLineWidth(1.0f);
}

void PangolinViewer::draw_trajectory_with_data(const std::vector<Matrix4f>& trajectory) {
    if (trajectory.size() < 2) {
        return;
    }
    
    glLineWidth(m_trajectory_width);
    glColor3f(1.0f, 1.0f, 0.0f); // Yellow trajectory
    
    glBegin(GL_LINE_STRIP);
    for (const auto& pose : trajectory) {
        Vector3f position = pose.block<3, 1>(0, 3);
        glVertex3f(position.x(), position.y(), position.z());
    }
    glEnd();
    
    glLineWidth(1.0f);
}

void PangolinViewer::draw_trajectory_with_frames(const std::vector<std::shared_ptr<database::LidarFrame>>& frames) {
    if (frames.size() < 2) {
        return;
    }
    
    glLineWidth(m_trajectory_width);
    glColor3f(1.0f, 1.0f, 0.0f); // Yellow trajectory
    
    glBegin(GL_LINE_STRIP);
    for (const auto& frame : frames) {
        if (frame) {
            Vector3f position = frame->get_pose().translation();
            glVertex3f(position.x(), position.y(), position.z());
        }
    }
    glEnd();
    
    glLineWidth(1.0f);
}

void PangolinViewer::draw_current_pose() {
    Vector3f position = m_current_frame->get_pose().translation();
    Eigen::Matrix3f rotation = m_current_frame->get_pose().rotationMatrix();
    
    // Draw current position as large red point
    glPointSize(10.0f);
    glColor3f(1.0f, 0.0f, 0.0f);
    glBegin(GL_POINTS);
    glVertex3f(position.x(), position.y(), position.z());
    glEnd();
    glPointSize(1.0f);
    
    // Draw coordinate frame at current pose
    const float axis_length = 3.0;
    glLineWidth(10.0f);
    glBegin(GL_LINES);
    
    // X-axis (Red)
    glColor3f(1.0f, 0.0f, 0.0f);
    Vector3f x_axis = position + rotation.col(0) * axis_length;
    glVertex3f(position.x(), position.y(), position.z());
    glVertex3f(x_axis.x(), x_axis.y(), x_axis.z());
    
    // Y-axis (Green)
    glColor3f(0.0f, 1.0f, 0.0f);
    Vector3f y_axis = position + rotation.col(1) * axis_length;
    glVertex3f(position.x(), position.y(), position.z());
    glVertex3f(y_axis.x(), y_axis.y(), y_axis.z());
    
    // Z-axis (Blue)
    glColor3f(0.0f, 0.0f, 1.0f);
    Vector3f z_axis = position + rotation.col(2) * axis_length;
    glVertex3f(position.x(), position.y(), position.z());
    glVertex3f(z_axis.x(), z_axis.y(), z_axis.z());
    
    glEnd();
    glLineWidth(10.0f);
}

void PangolinViewer::draw_current_pose_with_frame(std::shared_ptr<database::LidarFrame> frame) {
    if (!frame) {
        return;
    }
    
    Vector3f position = frame->get_pose().translation();
    Eigen::Matrix3f rotation = frame->get_pose().rotationMatrix();
    
    // Draw current position as large red point
    glPointSize(10.0f);
    glColor3f(1.0f, 0.0f, 0.0f);
    glBegin(GL_POINTS);
    glVertex3f(position.x(), position.y(), position.z());
    glEnd();
    glPointSize(1.0f);
    
    // Draw coordinate frame at current pose
    const float axis_length = 3.0f;
    glLineWidth(6.0f);
    glBegin(GL_LINES);
    
    // X-axis (Red)
    glColor3f(1.0f, 0.0f, 0.0f);
    Vector3f x_axis = position + rotation.col(0) * axis_length;
    glVertex3f(position.x(), position.y(), position.z());
    glVertex3f(x_axis.x(), x_axis.y(), x_axis.z());
    
    // Y-axis (Green)
    glColor3f(0.0f, 1.0f, 0.0f);
    Vector3f y_axis = position + rotation.col(1) * axis_length;
    glVertex3f(position.x(), position.y(), position.z());
    glVertex3f(y_axis.x(), y_axis.y(), y_axis.z());
    
    // Z-axis (Blue)
    glColor3f(0.0f, 0.0f, 1.0f);
    Vector3f z_axis = position + rotation.col(2) * axis_length;
    glVertex3f(position.x(), position.y(), position.z());
    glVertex3f(z_axis.x(), z_axis.y(), z_axis.z());
    
    glEnd();
    glLineWidth(1.0f);
}

// ===== Utility Methods =====

Vector3f PangolinViewer::pcl_to_eigen(const PointType& point) const {
    return Vector3f(point.x, point.y, point.z);
}

// ===== New Drawing Functions =====

void PangolinViewer::draw_map_points() {
    std::lock_guard<std::mutex> lock(m_data_mutex);
    if (!m_map_cloud) return;
    
    glPointSize(m_point_size);
    glColor3f(0.5f, 0.5f, 0.5f); // Gray
    glBegin(GL_POINTS);
    for (const auto& point : *m_map_cloud) {
        glVertex3f(point.x, point.y, point.z);
    }
    glEnd();
}

void PangolinViewer::draw_pre_icp_features() {
    std::lock_guard<std::mutex> lock(m_data_mutex);
    if (!m_pre_icp_cloud) return;
    
    glPointSize(m_feature_point_size);
    glColor3f(0.0f, 0.5f, 1.0f); // Blue
    glBegin(GL_POINTS);
    for (const auto& point : *m_pre_icp_cloud) {
        glVertex3f(point.x, point.y, point.z);
    }
    glEnd();
}

void PangolinViewer::draw_post_icp_features() {
    std::lock_guard<std::mutex> lock(m_data_mutex);
    if (!m_post_icp_cloud) return;
    
    glPointSize(m_feature_point_size);
    glColor3f(1.0f, 0.2f, 0.2f); // Red
    glBegin(GL_POINTS);
    for (const auto& point : *m_post_icp_cloud) {
        glVertex3f(point.x, point.y, point.z);
    }
    glEnd();
}

void PangolinViewer::add_keyframe(std::shared_ptr<database::LidarFrame> keyframe) {
    std::lock_guard<std::mutex> lock(m_data_mutex);
    
    m_keyframes.push_back(keyframe);
    
    if (keyframe) {
        Vector3f position = keyframe->get_pose().translation();
        spdlog::debug("[PangolinViewer] Added keyframe {} at position ({:.2f}, {:.2f}, {:.2f})",
                      keyframe->get_keyframe_id(), position.x(), position.y(), position.z());
    }
}

void PangolinViewer::clear_keyframes() {
    std::lock_guard<std::mutex> lock(m_data_mutex);
    m_keyframes.clear();
    spdlog::debug("[PangolinViewer] Cleared all keyframes");
}

void PangolinViewer::draw_keyframes() {
    std::lock_guard<std::mutex> lock(m_data_mutex);
    
    if (m_keyframes.empty()) return;
    
    glLineWidth(m_coordinate_frame_width);
    
    for (const auto& keyframe : m_keyframes) {
        if (!keyframe) continue;
        
        // Get pose dynamically (updates after PGO)
        Matrix4f pose = keyframe->get_pose().matrix();
        
        // Extract position and rotation from pose matrix
        Vector3f position = pose.block<3,1>(0,3);
        Matrix3f rotation = pose.block<3,3>(0,0);
        
        // Scale for keyframe coordinate axes (smaller than current pose)
        float axis_length = m_coordinate_frame_size * 0.4f;
        
        // X-axis (Red)
        Vector3f x_axis = rotation.col(0) * axis_length;
        glColor3f(1.0f, 0.0f, 0.0f);
        glBegin(GL_LINES);
        glVertex3f(position.x(), position.y(), position.z());
        glVertex3f(position.x() + x_axis.x(), position.y() + x_axis.y(), position.z() + x_axis.z());
        glEnd();
        
        // Y-axis (Green)
        Vector3f y_axis = rotation.col(1) * axis_length;
        glColor3f(0.0f, 1.0f, 0.0f);
        glBegin(GL_LINES);
        glVertex3f(position.x(), position.y(), position.z());
        glVertex3f(position.x() + y_axis.x(), position.y() + y_axis.y(), position.z() + y_axis.z());
        glEnd();
        
        // Z-axis (Blue)
        Vector3f z_axis = rotation.col(2) * axis_length;
        glColor3f(0.0f, 0.0f, 1.0f);
        glBegin(GL_LINES);
        glVertex3f(position.x(), position.y(), position.z());
        glVertex3f(position.x() + z_axis.x(), position.y() + z_axis.y(), position.z() + z_axis.z());
        glEnd();
        
        // Draw keyframe ID as a small sphere/point
        glPointSize(8.0f);
        glColor3f(1.0f, 1.0f, 0.0f); // Yellow
        glBegin(GL_POINTS);
        glVertex3f(position.x(), position.y(), position.z());
        glEnd();
    }
}

void PangolinViewer::update_last_keyframe(std::shared_ptr<database::LidarFrame> last_keyframe) {
    std::lock_guard<std::mutex> lock(m_data_mutex);
    m_last_keyframe = last_keyframe;
    
    if (last_keyframe) {
        spdlog::debug("[PangolinViewer] Updated last keyframe (ID: {})", last_keyframe->get_keyframe_id());
    } else {
        spdlog::debug("[PangolinViewer] Cleared last keyframe");
    }
}

void PangolinViewer::draw_last_keyframe_map() {
    std::lock_guard<std::mutex> lock(m_data_mutex);

    if (!m_last_keyframe) return;
    
    auto local_map = m_last_keyframe->get_local_map();
    if (!local_map || local_map->empty()) return;
    
    glPointSize(m_feature_point_size/3.0f);
    glColor3f(0.5f, 0.5f, 0.5f); // Gray
    
    
    glBegin(GL_POINTS);
    for (const auto& point : *local_map) {
        // Transform point to world coordinates
        Eigen::Vector4f world_point(point.x, point.y, point.z, 1.0f);
        glVertex3f(world_point.x(), world_point.y(), world_point.z());
    }
    glEnd();
}

} // namespace viewer
} // namespace lidar_odometry
