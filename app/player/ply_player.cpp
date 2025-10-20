/**
 * @file      ply_player.cpp
 * @brief     PLY dataset player implementation (based on KITTI player)
 * @author    Seungwon Choi
 * @date      2025-10-07
 * @copyright Copyright (c) 2025 Seungwon Choi. All rights reserved.
 *
 * @par License
 * This project is released under the MIT License.
 */

#include "ply_player.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <thread>
#include <numeric>
#include <filesystem>
#include <set>
#include <map>
#include <sys/resource.h>

#include <spdlog/spdlog.h>

#include <util/Config.h>
#include <util/PointCloudUtils.h>
#include <util/Types.h>
#include <processing/Estimator.h>
#include <database/LidarFrame.h>
#include <viewer/PangolinViewer.h>

namespace lidar_odometry {
namespace app {

/**
 * [功能描述]：使用给定配置运行PLY播放器
 * 
 * 这是PLYPlayer的主要执行函数，完成LiDAR里程计处理的完整流程：
 * 1. 加载YAML配置文件（特征提取、ICP优化、回环检测等参数）
 * 2. 加载PLY点云文件列表
 * 3. 初始化可视化器和估计器
 * 4. 逐帧处理点云数据（特征提取、位姿估计、回环检测）
 * 5. 保存轨迹结果（KITTI或TUM格式）
 * 6. 等待用户关闭可视化窗口
 * 
 * @param config：播放器配置结构体，包含数据集路径、帧范围、可视化选项等
 * @return PLYPlayerResult 处理结果，包含成功标志、处理帧数、平均处理时间、错误信息等
 */
PLYPlayerResult PLYPlayer::run(const PLYPlayerConfig& config) {
    PLYPlayerResult result;  // 初始化结果结构体
    
    try {
        // ===================================================================
        // 步骤1：加载配置文件
        // ===================================================================
        // 从YAML文件加载系统配置（特征提取器、ICP优化器、回环检测器等参数）
        util::ConfigManager::instance().load_from_file(config.config_path);
        const auto& system_config = util::ConfigManager::instance().get_config();
        spdlog::info("[PLYPlayer] Successfully loaded configuration from: {}", config.config_path);


        spdlog::info("[PLYPlayer] Dataset path: {}", config.dataset_path);
        
        // ===================================================================
        // 步骤2：加载数据集
        // ===================================================================
        // 根据起始帧、结束帧和跳帧间隔加载PLY点云文件列表
        auto point_cloud_data = load_ply_point_cloud_list(config.dataset_path, 
                                                         config.start_frame, 
                                                         config.end_frame, 
                                                         config.frame_skip);
        // 检查是否成功加载点云文件
        if (point_cloud_data.empty()) {
            result.error_message = "No PLY files found in dataset";
            return result;
        }
        
        spdlog::info("[PLYPlayer] Loaded {} PLY files", point_cloud_data.size());
        
        // ===================================================================
        // 步骤3：初始化系统组件
        // ===================================================================
        // 初始化Pangolin可视化器（如果启用）
        auto viewer = initialize_viewer(config);
        // 初始化LiDAR里程计估计器（特征提取、ICP优化、回环检测）
        initialize_estimator(system_config);
        
        // ===================================================================
        // 步骤4：处理所有帧
        // ===================================================================
        // 初始化帧处理上下文，用于维护处理状态
        PLYFrameContext context;
        context.step_mode = config.step_mode;      // 单步模式：手动控制帧的处理
        context.auto_play = !config.step_mode;     // 自动播放模式：连续处理帧
        
        // spdlog::info("[PLYPlayer] Processing frames {} to {} (step mode: {})", 
        //             0, point_cloud_data.size(), config.step_mode ? "enabled" : "disabled");
        
        // 从第一帧开始处理
        context.current_idx = 0;
        while (context.current_idx < point_cloud_data.size()) {
            // -----------------------------------------------------------
            // 4.1 处理可视化器控制（暂停、继续、单步、退出等）
            // -----------------------------------------------------------
            if (viewer && !handle_viewer_controls(*viewer, context)) {
                break;  // 用户请求退出
            }
            
            bool should_process_frame = false;  // 标志：是否应该处理当前帧
            
            // -----------------------------------------------------------
            // 4.2 根据播放模式决定是否处理当前帧
            // -----------------------------------------------------------
            if (context.auto_play) {
                // 自动播放模式：连续处理每一帧
                should_process_frame = true;
            } else {
                // 单步模式：等待用户触发下一帧
                if (context.advance_frame) {
                    should_process_frame = true;
                    context.advance_frame = false;  // 重置单步标志
                } else {
                    if (viewer) {
                        // 渲染在单独的线程中运行，这里只需简短休眠
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(30));
                    continue;  // 跳过本次循环，等待用户输入
                }
            }
            
            // -----------------------------------------------------------
            // 4.3 处理当前帧（如果条件满足）
            // -----------------------------------------------------------
            if (should_process_frame) {
                // 获取当前帧的数据信息
                const auto& current_data = point_cloud_data[context.current_idx];
                
                // spdlog::info("[PLYPlayer] Processing frame {}/{}: {}", 
                //            context.current_idx + 1, point_cloud_data.size(), current_data.filename);
                
                // 从文件加载点云数据
                auto point_cloud = load_ply_point_cloud(current_data.full_path);
                if (!point_cloud || point_cloud->empty()) {
                    spdlog::error("[PLYPlayer] Failed to load or empty point cloud: {}", current_data.full_path);
                    context.current_idx++;
                    continue;  // 跳过损坏或空的点云文件
                }
                
                // 通过LiDAR里程计管道处理点云（特征提取、位姿估计、回环检测）
                auto processing_time = process_single_frame(point_cloud, context);
                result.frame_processing_times.push_back(processing_time);  // 记录处理时间
                
                // 更新可视化器显示（点云、轨迹、关键帧等）
                if (viewer) {
                    update_viewer(*viewer, context, point_cloud);
                }
                
                // 更新处理上下文状态
                context.current_idx++;                      // 移动到下一帧
                context.processed_frames++;                 // 增加已处理帧计数
                context.frame_index = current_data.frame_id;  // 更新当前帧ID
                context.timestamp = current_data.timestamp;   // 更新时间戳
                
            }
        }
        
        // ===================================================================
        // 步骤5：计算统计结果
        // ===================================================================
        result.processed_frames = context.processed_frames;  // 记录总处理帧数
        result.success = true;  // 标记处理成功
        
        // 计算平均处理时间（毫秒）
        if (!result.frame_processing_times.empty()) {
            result.average_processing_time_ms = 
                std::accumulate(result.frame_processing_times.begin(), 
                               result.frame_processing_times.end(), 0.0) / 
                result.frame_processing_times.size();
        }
        
        // ===================================================================
        // 步骤6：保存轨迹结果
        // ===================================================================
        if (config.save_trajectory && !context.estimated_poses.empty()) {
            // 创建输出目录（如果不存在）
            std::filesystem::create_directories(config.output_directory);
            
            // 根据格式生成输出文件名
            std::string trajectory_file = config.output_directory + "/trajectory." + config.trajectory_format;
            
            // 根据指定格式保存轨迹
            if (config.trajectory_format == "tum") {
                // TUM格式：timestamp tx ty tz qx qy qz qw
                save_trajectory_tum_format(context, trajectory_file);
            } else {
                // KITTI格式：r11 r12 r13 tx r21 r22 r23 ty r31 r32 r33 tz
                save_trajectory_kitti_format(context, trajectory_file);
            }
            
            spdlog::info("[PLYPlayer] Saved trajectory to: {}", trajectory_file);
        }
        
        // 输出处理完成信息
        spdlog::info("[PLYPlayer] Processing completed successfully!");
        spdlog::info("[PLYPlayer] Processed {} frames in {:.2f}s", 
                    result.processed_frames, 
                    result.average_processing_time_ms * result.processed_frames / 1000.0);
        
        // ===================================================================
        // 步骤7：等待用户关闭可视化窗口
        // ===================================================================
        if (viewer) {
            spdlog::info("[PLYPlayer] Processing completed! Close viewer to exit.");
            while (!viewer->should_close()) {
                // 渲染在单独的线程中运行，无需显式调用渲染函数
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
        }
        
    } catch (const std::exception& e) {
        // 捕获并记录所有异常
        result.error_message = e.what();
        spdlog::error("[PLYPlayer] Exception: {}", e.what());
    }
    
    return result;  // 返回处理结果
}

PLYPlayerResult PLYPlayer::run_from_yaml(const std::string& config_path) {
    PLYPlayerConfig config;
    config.config_path = config_path;
    
    try {
        // Load YAML configuration
        util::ConfigManager::instance().load_from_file(config_path);
        const auto& system_config = util::ConfigManager::instance().get_config();
        
        // Auto-construct dataset path based on sequence
        config.dataset_path = system_config.data_directory + "/" + system_config.kitti_sequence;
        config.output_directory = system_config.output_directory;
        
        // Set other configuration from YAML
        config.enable_viewer = system_config.player_enable_viewer;
        config.enable_statistics = system_config.player_enable_statistics;
        config.enable_console_statistics = system_config.player_enable_console_statistics;
        config.step_mode = system_config.player_step_mode;
        config.viewer_width = system_config.viewer_width;
        config.viewer_height = system_config.viewer_height;
        
        // Use default values for player settings
        config.save_trajectory = true;
        config.trajectory_format = "tum";
        
        spdlog::info("[PLYPlayer] Configuration from YAML:");
        spdlog::info("  Dataset path: {}", config.dataset_path);
        spdlog::info("  Sequence: {}", system_config.kitti_sequence);
        spdlog::info("  Viewer enabled: {}", config.enable_viewer);
        spdlog::info("  Step mode: {}", config.step_mode);
        
    } catch (const std::exception& e) {
        PLYPlayerResult result;
        result.error_message = "Failed to load YAML configuration: " + std::string(e.what());
        return result;
    }
    
    return run(config);
}

std::vector<PLYPointCloudData> PLYPlayer::load_ply_point_cloud_list(const std::string& dataset_path,
                                                                    int start_frame,
                                                                    int end_frame,
                                                                    int frame_skip) {
    std::vector<PLYPointCloudData> ply_data;
    
    auto ply_files = get_ply_files(dataset_path);
    if (ply_files.empty()) {
        spdlog::error("[PLYPlayer] No PLY files found in: {}", dataset_path);
        return ply_data;
    }
    
    spdlog::info("[PLYPlayer] Found {} PLY files in dataset", ply_files.size());
    
    // Apply frame filtering
    for (size_t i = 0; i < ply_files.size(); ++i) {
        int frame_id = extract_frame_number(ply_files[i]);
        
        // Apply start/end frame filtering
        if (start_frame >= 0 && frame_id < start_frame) continue;
        if (end_frame >= 0 && frame_id > end_frame) break;
        
        // Apply frame skip
        if ((frame_id - start_frame) % frame_skip != 0) continue;
        
        PLYPointCloudData data;
        data.frame_id = frame_id;
        data.filename = ply_files[i];
        data.full_path = dataset_path;
        if (data.full_path.back() != '/') {
            data.full_path += "/";
        }
        data.full_path += ply_files[i];
        
        // Generate synthetic timestamp based on frame ID (10Hz)
        data.timestamp = static_cast<long long>(frame_id * 100000000LL); // 100ms intervals
        
        ply_data.push_back(data);
    }
    
    spdlog::info("[PLYPlayer] Selected {} frames for processing", ply_data.size());
    return ply_data;
}

std::shared_ptr<lidar_odometry::util::PointCloud> PLYPlayer::load_ply_point_cloud(const std::string& ply_file_path) {
    auto cloud = std::make_shared<util::PointCloud>();
    
    // Check if file exists
    if (!std::filesystem::exists(ply_file_path)) {
        spdlog::error("[PLYPlayer] PLY file does not exist: {}", ply_file_path);
        return cloud;
    }
    
    // Parse PLY header
    size_t vertex_count;
    bool has_intensity;
    bool is_binary;
    
    if (!parse_ply_header(ply_file_path, vertex_count, has_intensity, is_binary)) {
        spdlog::error("[PLYPlayer] Failed to parse PLY header: {}", ply_file_path);
        return cloud;
    }
    
    std::ifstream file(ply_file_path, is_binary ? std::ios::binary : std::ios::in);
    if (!file.is_open()) {
        spdlog::error("[PLYPlayer] Failed to open PLY file: {}", ply_file_path);
        return cloud;
    }
    
    // Skip header
    std::string line;
    while (std::getline(file, line)) {
        if (line == "end_header") break;
    }
    
    cloud->reserve(vertex_count);
    
    if (is_binary) {
        // Read binary data
        for (size_t i = 0; i < vertex_count; ++i) {
            float x, y, z;
            file.read(reinterpret_cast<char*>(&x), sizeof(float));
            file.read(reinterpret_cast<char*>(&y), sizeof(float));
            file.read(reinterpret_cast<char*>(&z), sizeof(float));
            
            if (has_intensity) {
                float intensity;
                file.read(reinterpret_cast<char*>(&intensity), sizeof(float));
                // Ignore intensity for now
            }
            
            if (file.good()) {
                cloud->push_back(x, y, z);
            }
        }
    } else {
        // Read ASCII data
        for (size_t i = 0; i < vertex_count; ++i) {
            if (!std::getline(file, line)) break;
            
            std::istringstream iss(line);
            float x, y, z;
            
            if (iss >> x >> y >> z) {
                cloud->push_back(x, y, z);
                
                // Skip intensity if present
                if (has_intensity) {
                    float intensity;
                    iss >> intensity;
                }
            }
        }
    }
    
    file.close();
    
    spdlog::debug("[PLYPlayer] Loaded {} points from {}", cloud->size(), ply_file_path);
    return cloud;
}

bool PLYPlayer::parse_ply_header(const std::string& file_path, 
                                size_t& vertex_count, 
                                bool& has_intensity, 
                                bool& is_binary) {
    std::ifstream file(file_path);
    if (!file.is_open()) {
        return false;
    }
    
    vertex_count = 0;
    has_intensity = false;
    is_binary = false;
    
    std::string line;
    bool in_header = false;
    
    while (std::getline(file, line)) {
        if (line == "ply") {
            in_header = true;
            continue;
        }
        
        if (!in_header) continue;
        
        if (line == "end_header") {
            break;
        }
        
        std::istringstream iss(line);
        std::string token;
        iss >> token;
        
        if (token == "format") {
            std::string format;
            iss >> format;
            is_binary = (format == "binary_little_endian");
        } else if (token == "element") {
            std::string element_type;
            iss >> element_type;
            if (element_type == "vertex") {
                iss >> vertex_count;
            }
        } else if (token == "property") {
            std::string type, name;
            iss >> type >> name;
            if (name == "intensity" || name == "Intensity" || name == "INTENSITY") {
                has_intensity = true;
            }
        }
    }
    
    file.close();
    return vertex_count > 0;
}

/**
 * [功能描述]：初始化Pangolin可视化器
 * 
 * 根据配置创建和初始化3D可视化窗口，用于实时显示点云、轨迹和关键帧等信息。
 * 可视化器在独立线程中运行渲染循环，本函数会等待渲染线程就绪后返回。
 * 
 * 主要步骤：
 * 1. 检查是否启用可视化
 * 2. 创建PangolinViewer实例
 * 3. 初始化OpenGL窗口和渲染上下文
 * 4. 等待渲染线程启动完成
 * 
 * @param config：播放器配置，包含enable_viewer标志、窗口宽度和高度等参数
 * @return 成功返回可视化器的智能指针，失败或禁用时返回nullptr
 */
std::shared_ptr<viewer::PangolinViewer> PLYPlayer::initialize_viewer(const PLYPlayerConfig& config) {
    // 检查配置中是否启用了可视化功能
    if (!config.enable_viewer) {
        return nullptr;  // 禁用可视化，直接返回空指针
    }
    
    // 创建PangolinViewer实例（使用智能指针自动管理内存）
    auto viewer = std::make_shared<viewer::PangolinViewer>();
    
    // 初始化可视化器，设置窗口大小并启动渲染线程
    if (viewer->initialize(config.viewer_width, config.viewer_height)) {
        spdlog::info("[PLYPlayer] Viewer initialized successfully");
        
        // 等待可视化器就绪（渲染线程启动、OpenGL上下文创建完成）
        while (!viewer->is_ready()) {
            // 渲染在独立线程中运行，无需在此显式调用渲染函数
            // 短暂休眠以避免CPU空转（约60fps的间隔）
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
        }
        spdlog::info("[PLYPlayer] Viewer is ready!");
        return viewer;  // 返回已初始化的可视化器
    } else {
        // 初始化失败（可能是OpenGL环境问题或窗口创建失败）
        spdlog::warn("[PLYPlayer] Failed to initialize viewer");
        return nullptr;
    }
}

void PLYPlayer::initialize_estimator(const util::SystemConfig& config) {
    m_estimator = std::make_shared<processing::Estimator>(config);
    spdlog::info("[PLYPlayer] Initialized LiDAR odometry estimator");
}

double PLYPlayer::process_single_frame(std::shared_ptr<lidar_odometry::util::PointCloud> point_cloud,
                                      PLYFrameContext& context) {
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // Create LiDAR frame
        auto lidar_frame = std::make_shared<database::LidarFrame>(
            context.frame_index, 
            context.timestamp, 
            point_cloud
        );
        
        // Process through estimator
        if (m_estimator) {
            m_estimator->process_frame(lidar_frame);
            
            // Get current pose estimate and convert to Matrix4f
            auto current_pose_se3 = m_estimator->get_current_pose();
            Eigen::Matrix4f current_pose = current_pose_se3.matrix();
            context.estimated_poses.push_back(current_pose);
            context.current_lidar_frame = lidar_frame;
        }
        
    } catch (const std::exception& e) {
        spdlog::error("[PLYPlayer] Error processing frame {}: {}", context.frame_index, e.what());
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    return duration.count() / 1000.0; // Convert to milliseconds
}

/**
 * [功能描述]：更新Pangolin可视化器显示内容（KITTI播放器风格）
 * 
 * 将当前帧的处理结果同步到3D可视化窗口，包括：
 * 1. 更新当前帧点云和位姿
 * 2. 更新局部地图点（用于显示当前关键帧的特征点）
 * 3. 添加新的关键帧到可视化器
 * 4. 更新最后一个关键帧（用于局部地图可视化）
 * 5. 更新ICP调试点云（优化前后的点云对比）
 * 
 * @param viewer：Pangolin可视化器引用
 * @param context：帧处理上下文，包含估计的位姿、当前帧等信息
 * @param point_cloud：当前帧的原始点云数据
 */
void PLYPlayer::update_viewer(viewer::PangolinViewer& viewer,
                             const PLYFrameContext& context,
                             util::PointCloudPtr point_cloud) {
    // 检查是否有估计的位姿，如果没有则跳过更新
    if (context.estimated_poses.empty()) return;
    
    // ===================================================================
    // 步骤1：更新当前帧点云和位姿
    // ===================================================================
    // 优先使用上下文中已处理的LidarFrame（包含特征点等信息）
    if (context.current_lidar_frame) {
        // 更新可视化器的当前帧显示（点云和位姿）
        viewer.update_current_frame(context.current_lidar_frame);
        // 将帧添加到轨迹中，支持动态位姿更新（如回环优化后）
        viewer.add_trajectory_frame(context.current_lidar_frame);
    } else {
        // 如果上下文中没有LidarFrame，发出警告并创建备用帧
        spdlog::warn("[PLYPlayer] No processed LidarFrame available in context");
        
        // 备用方案：使用估计的位姿和原始点云创建新的LidarFrame
        Eigen::Matrix4f current_pose = context.estimated_poses.back();  // 获取最新的估计位姿
        auto lidar_frame = std::make_shared<database::LidarFrame>(context.frame_index, context.timestamp, point_cloud);
        Sophus::SE3f se3_pose(current_pose);  // 将Eigen矩阵转换为Sophus SE3表示
        lidar_frame->set_pose(se3_pose);      // 设置帧的位姿
        viewer.update_current_frame(lidar_frame);
        viewer.add_trajectory_frame(lidar_frame);
    }
    
    // ===================================================================
    // 步骤2：从估计器更新局部地图点
    // ===================================================================
    if (m_estimator) {
        // 获取当前关键帧的局部地图点（边缘点和平面点）
        auto local_map = m_estimator->get_local_map();
        if (local_map && !local_map->empty()) {
            viewer.update_map_points(local_map);  // 更新可视化器的地图点显示
        }
        
        // ===================================================================
        // 步骤3：检查并添加新的关键帧
        // ===================================================================
        // 获取估计器中当前的关键帧总数
        size_t current_keyframe_count = m_estimator->get_keyframe_count();
        if (current_keyframe_count > m_last_keyframe_count) {
            // 有新的关键帧生成，逐个添加到可视化器
            for (size_t i = m_last_keyframe_count; i < current_keyframe_count; ++i) {
                auto keyframe = m_estimator->get_keyframe(i);
                if (keyframe) {
                    viewer.add_keyframe(keyframe);  // 添加关键帧到可视化器（显示为绿色坐标系）
                    spdlog::debug("[PLYPlayer] Added keyframe {} to viewer", keyframe->get_frame_id());
                }
            }
            // 更新已添加的关键帧计数
            m_last_keyframe_count = current_keyframe_count;
        }
        
        // ===================================================================
        // 步骤4：更新最后一个关键帧（用于局部地图可视化）
        // ===================================================================
        auto last_keyframe = m_estimator->get_keyframe(m_estimator->get_keyframe_count() - 1);
        if (last_keyframe) {
            viewer.update_last_keyframe(last_keyframe);  // 更新参考关键帧，用于显示局部地图点云
        }
        
        // ===================================================================
        // 步骤5：更新ICP调试点云（如果可用）
        // ===================================================================
        // 获取ICP优化前后的点云，用于可视化配准效果
        PointCloudConstPtr pre_icp_cloud, post_icp_cloud;
        m_estimator->get_debug_clouds(pre_icp_cloud, post_icp_cloud);
        if (pre_icp_cloud && post_icp_cloud) {
            // 更新可视化器的调试点云显示（红色=优化前，绿色=优化后）
            viewer.update_icp_debug_clouds(pre_icp_cloud, post_icp_cloud);
        }
    }
}

// KITTI player 스타일의 viewer 컨트롤
bool PLYPlayer::handle_viewer_controls(viewer::PangolinViewer& viewer, PLYFrameContext& context) {
    // Check for exit conditions
    if (viewer.should_close()) {
        spdlog::info("[PLYPlayer] User requested exit");
        return false;
    }
    
    // Process keyboard input and update context
    bool dummy_auto_play = context.auto_play;
    bool dummy_step_mode = context.step_mode;
    viewer.process_keyboard_input(dummy_auto_play, dummy_step_mode, context.advance_frame);
    
    // Update context based on viewer state
    context.auto_play = dummy_auto_play;
    context.step_mode = dummy_step_mode;
    
    return true;
}

void PLYPlayer::save_trajectory_kitti_format(const PLYFrameContext& context,
                                            const std::string& output_path) {
    std::ofstream file(output_path);
    if (!file.is_open()) {
        spdlog::error("[PLYPlayer] Failed to open trajectory file for writing: {}", output_path);
        return;
    }
    
    for (const auto& pose : context.estimated_poses) {
        file << pose_to_kitti_string(pose) << std::endl;
    }
    
    file.close();
}

void PLYPlayer::save_trajectory_tum_format(const PLYFrameContext& context,
                                          const std::string& output_path) {
    std::ofstream file(output_path);
    if (!file.is_open()) {
        spdlog::error("[PLYPlayer] Failed to open trajectory file for writing: {}", output_path);
        return;
    }
    
    for (size_t i = 0; i < context.estimated_poses.size(); ++i) {
        double timestamp = i * 0.1; // 10Hz
        file << pose_to_tum_string(context.estimated_poses[i], timestamp) << std::endl;
    }
    
    file.close();
}

std::vector<std::string> PLYPlayer::get_ply_files(const std::string& directory_path) {
    std::vector<std::string> ply_files;
    
    try {
        if (!std::filesystem::exists(directory_path)) {
            spdlog::error("[PLYPlayer] Directory does not exist: {}", directory_path);
            return ply_files;
        }
        
        for (const auto& entry : std::filesystem::directory_iterator(directory_path)) {
            if (entry.is_regular_file()) {
                std::string filename = entry.path().filename().string();
                if (filename.length() >= 4 && filename.substr(filename.length() - 4) == ".ply") {
                    ply_files.push_back(filename);
                }
            }
        }
        
        // Sort files numerically
        std::sort(ply_files.begin(), ply_files.end());
        
    } catch (const std::exception& e) {
        spdlog::error("[PLYPlayer] Error reading directory {}: {}", directory_path, e.what());
    }
    
    return ply_files;
}

std::string PLYPlayer::pose_to_kitti_string(const Eigen::Matrix4f& pose) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    
    // KITTI format: r11 r12 r13 t1 r21 r22 r23 t2 r31 r32 r33 t3
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 4; ++col) {
            if (row != 0 || col != 0) oss << " ";
            oss << pose(row, col);
        }
    }
    
    return oss.str();
}

std::string PLYPlayer::pose_to_tum_string(const Eigen::Matrix4f& pose, double timestamp) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    
    // Extract translation
    Eigen::Vector3f translation = pose.block<3,1>(0,3);
    
    // Extract rotation as quaternion
    Eigen::Matrix3f rotation = pose.block<3,3>(0,0);
    Eigen::Quaternionf quat(rotation);
    
    // TUM format: timestamp tx ty tz qx qy qz qw
    oss << timestamp << " "
        << translation.x() << " " << translation.y() << " " << translation.z() << " "
        << quat.x() << " " << quat.y() << " " << quat.z() << " " << quat.w();
    
    return oss.str();
}

int PLYPlayer::extract_frame_number(const std::string& filename) {
    // Extract number from filename like "000123.ply"
    std::string basename = filename;
    if (basename.length() >= 4 && basename.substr(basename.length() - 4) == ".ply") {
        basename = basename.substr(0, basename.length() - 4);
    }
    
    try {
        return std::stoi(basename);
    } catch (const std::exception&) {
        return 0;
    }
}

} // namespace app
} // namespace lidar_odometry