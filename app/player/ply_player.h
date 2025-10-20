/**
 * @file      ply_player.h
 * @brief     PLY dataset     bool enable_viewer = true;                  ///< Enable 3D visualization
    bool enable_statistics = true;              ///< Enable file statistics output
    bool enable_console_statistics = true;     ///< Enable console statistics output
    bool step_mode = false;                     ///< Step-by-step processing mode
    int start_frame = 0;                        ///< Start frame index
    int end_frame = -1;                         ///< End frame index (-1 for all)
    int frame_skip = 1;                         ///< Process every N frames
    bool save_trajectory = true;                ///< Save trajectory file
    std::string trajectory_format = "tum";      ///< Trajectory format ("tum" or "kitti")
    int viewer_width = 3000;                    ///< Viewer window width
    int viewer_height = 2000;                   ///< Viewer window heightr LiDAR odometry pipeline (based on KITTI player)
 * @author    Seungwon Choi
 * @date      2025-10-07
 * @copyright Copyright (c) 2025 Seungwon Choi. All rights reserved.
 *
 * @par License
 * This project is released under the MIT License.
 */

#pragma once

#include <string>
#include <vector>
#include <memory>
#include <chrono>
#include <Eigen/Dense>
#include "../../src/util/Types.h"

// Forward declarations to avoid heavy includes
namespace lidar_odometry {
    namespace processing {
        class Estimator;
    }
    namespace viewer {
        class PangolinViewer;
    }
    namespace util {
        struct SystemConfig;
        class PointCloud;
    }
    namespace database {
        class LidarFrame;
    }
}

namespace lidar_odometry {
namespace app {

/**
 * @brief PLY point cloud data structure with timestamp
 */
struct PLYPointCloudData {
    long long timestamp;           ///< Timestamp in nanoseconds
    std::string filename;          ///< Filename (e.g., "000001.ply")
    int frame_id;                  ///< Frame ID
    std::string full_path;         ///< Full path to PLY file
};

/**
 * @brief Configuration for PLY player
 */
struct PLYPlayerConfig {
    std::string config_path;                    ///< Path to YAML configuration file
    std::string dataset_path;                   ///< Path to PLY dataset directory
    std::string output_directory;               ///< Output directory for results
    bool enable_viewer = true;                  ///< Enable 3D visualization
    bool enable_statistics = true;              ///< Enable file statistics output
    bool enable_console_statistics = true;     ///< Enable console statistics output
    bool step_mode = false;                     ///< Step-by-step processing mode
    int start_frame = 0;                        ///< Start frame index
    int end_frame = -1;                         ///< End frame index (-1 for all)
    int frame_skip = 1;                         ///< Process every N frames
    bool save_trajectory = true;                ///< Save trajectory results
    std::string trajectory_format = "tum";      ///< Trajectory format ("tum" or "kitti")
    double playback_speed = 1.0;                ///< Playback speed multiplier
    int viewer_width = 3000;                    ///< Viewer window width
    int viewer_height = 2000;                   ///< Viewer window height
};

/**
 * @brief Result structure containing processing statistics
 */
struct PLYPlayerResult {
    bool success = false;
    size_t processed_frames = 0;
    double average_processing_time_ms = 0.0;
    std::vector<double> frame_processing_times;
    std::string error_message;
};

/**
 * @brief Frame processing context for PLY player
 */
struct PLYFrameContext {
    size_t current_idx = 0;
    size_t processed_frames = 0;
    size_t frame_index = 0;
    double timestamp = 0.0;
    std::vector<Eigen::Matrix4f> estimated_poses;
    
    // Current processed frame
    std::shared_ptr<database::LidarFrame> current_lidar_frame;
    
    // UI control
    bool auto_play = true;
    bool step_mode = false;    
    bool advance_frame = false;
};

/**
 * [功能描述]：PLY数据集播放器类（基于KITTI播放器）
 * 
 * 该类负责处理PLY格式的点云文件，执行LiDAR里程计处理，并可选地进行3D可视化。
 * 主要功能包括：
 * - 从目录加载PLY点云序列
 * - 执行帧到帧的里程计估计
 * - 实时3D可视化（可选）
 * - 保存轨迹结果（支持KITTI和TUM格式）
 */
class PLYPlayer {
public:
    /**
     * [功能描述]：默认构造函数
     * 创建一个PLYPlayer实例，成员变量将在运行时初始化
     */
    PLYPlayer() = default;
    
    /**
     * [功能描述]：默认析构函数
     * 清理资源，释放估计器和其他成员变量
     */
    ~PLYPlayer() = default;

    /**
     * [功能描述]：使用给定配置运行PLY播放器
     * 
     * 这是主要的执行函数，按照配置参数处理整个点云序列：
     * 1. 加载点云文件列表
     * 2. 初始化估计器和可视化器
     * 3. 逐帧处理点云数据
     * 4. 保存轨迹结果
     * 
     * @param config：播放器配置，包含数据集路径、帧范围、可视化选项等
     * @return 处理结果，包含统计信息（总帧数、处理时间等）
     */
    PLYPlayerResult run(const PLYPlayerConfig& config);
    
    /**
     * [功能描述]：仅使用YAML配置文件运行PLY播放器
     * 
     * 便捷函数，从YAML文件读取配置后调用run()函数
     * 
     * @param config_path：YAML配置文件的路径
     * @return 处理结果，包含统计信息
     */
    PLYPlayerResult run_from_yaml(const std::string& config_path);

private:
    // ===================================================================
    // 数据加载相关函数
    // ===================================================================
    
    /**
     * [功能描述]：从目录加载PLY点云文件列表
     * 
     * 扫描指定目录，根据帧范围和跳帧间隔加载PLY文件，按文件名排序。
     * 支持批量加载和帧跳过功能以提高处理效率。
     * 
     * @param dataset_path：PLY数据集目录路径
     * @param start_frame：起始帧索引（包含）
     * @param end_frame：结束帧索引（包含，-1表示处理到最后一帧）
     * @param frame_skip：帧跳过间隔（1表示处理所有帧，2表示每隔一帧处理）
     * @return PLY点云数据向量，每个元素包含点云和元数据
     */
    std::vector<PLYPointCloudData> load_ply_point_cloud_list(const std::string& dataset_path,
                                                             int start_frame,
                                                             int end_frame,
                                                             int frame_skip);
    
    /**
     * [功能描述]：从PLY文件加载单个点云
     * 
     * 解析PLY文件格式（支持ASCII和二进制），读取点的x, y, z坐标和可选的强度信息。
     * 自动检测文件格式并选择相应的解析方法。
     * 
     * @param ply_file_path：PLY文件的完整路径
     * @return 加载的点云智能指针，失败时返回nullptr
     */
    std::shared_ptr<lidar_odometry::util::PointCloud> load_ply_point_cloud(const std::string& ply_file_path);
    
    /**
     * [功能描述]：解析PLY文件头以了解文件结构
     * 
     * 读取PLY文件头部信息，提取顶点数量、是否包含强度字段、文件格式（ASCII/二进制）等元数据。
     * 这些信息用于后续的点云数据解析。
     * 
     * @param file_path：PLY文件路径
     * @param vertex_count：输出参数，顶点数量
     * @param has_intensity：输出参数，是否包含强度字段
     * @param is_binary：输出参数，是否为二进制格式
     * @return 解析成功返回true，失败返回false
     */
    bool parse_ply_header(const std::string& file_path, 
                         size_t& vertex_count, 
                         bool& has_intensity, 
                         bool& is_binary);

    // ===================================================================
    // 系统初始化相关函数
    // ===================================================================
    
    /**
     * [功能描述]：初始化可视化器（如果启用）
     * 
     * 根据配置创建Pangolin可视化窗口，设置窗口大小、相机参数等。
     * 如果配置中禁用可视化，则返回空指针。
     * 
     * @param config：播放器配置，包含可视化启用标志和窗口参数
     * @return 可视化器的智能指针，禁用时返回nullptr
     */
    std::shared_ptr<viewer::PangolinViewer> initialize_viewer(const PLYPlayerConfig& config);
    
    /**
     * [功能描述]：使用配置初始化估计器
     * 
     * 创建LiDAR里程计估计器实例，加载系统配置参数（特征提取、ICP优化、回环检测等）。
     * 
     * @param config：系统配置，包含特征提取器、优化器、回环检测器的参数
     */
    void initialize_estimator(const util::SystemConfig& config);

    // ===================================================================
    // 帧处理相关函数
    // ===================================================================
    
    /**
     * [功能描述]：通过LiDAR里程计管道处理单帧
     * 
     * 执行完整的里程计处理流程：
     * 1. 特征提取（边缘点、平面点）
     * 2. 帧间位姿估计（ICP优化）
     * 3. 关键帧选择
     * 4. 回环检测（可选）
     * 5. 位姿图优化（可选）
     * 
     * @param point_cloud：输入点云智能指针
     * @param context：帧处理上下文，包含当前位姿、轨迹等状态信息
     * @return 处理时间（毫秒）
     */
    double process_single_frame(std::shared_ptr<lidar_odometry::util::PointCloud> point_cloud,
                               PLYFrameContext& context);

    // ===================================================================
    // 可视化更新相关函数
    // ===================================================================
    
    /**
     * [功能描述]：使用当前帧数据更新可视化器
     * 
     * 将当前点云、轨迹、关键帧等信息渲染到Pangolin窗口。
     * 包括点云显示、轨迹线、坐标系等可视化元素。
     * 
     * @param viewer：可视化器引用
     * @param context：帧处理上下文，包含位姿和轨迹信息
     * @param point_cloud：当前帧点云，用于可视化显示
     */
    void update_viewer(viewer::PangolinViewer& viewer,
                      const PLYFrameContext& context,
                      util::PointCloudPtr point_cloud);
    
    /**
     * [功能描述]：处理可视化器UI控制
     * 
     * 响应用户交互（暂停、继续、步进、退出等），控制播放流程。
     * 支持的控制包括：空格键暂停/继续、N键单步执行、ESC退出等。
     * 
     * @param viewer：可视化器引用
     * @param context：帧处理上下文，用于控制播放状态
     * @return 返回true表示继续处理，false表示退出
     */
    bool handle_viewer_controls(viewer::PangolinViewer& viewer, PLYFrameContext& context);

    // ===================================================================
    // 结果保存相关函数
    // ===================================================================
    
    /**
     * [功能描述]：以KITTI格式保存轨迹结果
     * 
     * 将估计的位姿轨迹保存为KITTI格式文本文件。
     * 每行包含一个3x4变换矩阵的12个元素（R|t）。
     * 格式：r11 r12 r13 tx r21 r22 r23 ty r31 r32 r33 tz
     * 
     * @param context：帧处理上下文，包含完整轨迹信息
     * @param output_path：输出文件路径
     */
    void save_trajectory_kitti_format(const PLYFrameContext& context,
                                     const std::string& output_path);
    
    /**
     * [功能描述]：以TUM格式保存轨迹结果
     * 
     * 将估计的位姿轨迹保存为TUM格式文本文件。
     * 每行包含时间戳和位姿（平移+四元数）。
     * 格式：timestamp tx ty tz qx qy qz qw
     * 
     * @param context：帧处理上下文，包含完整轨迹信息
     * @param output_path：输出文件路径
     */
    void save_trajectory_tum_format(const PLYFrameContext& context,
                                   const std::string& output_path);

    // ===================================================================
    // 工具函数
    // ===================================================================
    
    /**
     * [功能描述]：从目录获取PLY文件列表
     * 
     * 扫描指定目录，筛选出所有.ply扩展名的文件，并按文件名排序。
     * 确保文件按照采集顺序处理。
     * 
     * @param directory_path：目录路径
     * @return 排序后的PLY文件名向量
     */
    std::vector<std::string> get_ply_files(const std::string& directory_path);
    
    /**
     * [功能描述]：将位姿矩阵转换为KITTI格式字符串
     * 
     * 将4x4变换矩阵转换为KITTI格式的单行字符串。
     * 提取3x4子矩阵（旋转+平移），按行展开。
     * 
     * @param pose：4x4变换矩阵（SE(3)）
     * @return KITTI格式字符串
     */
    std::string pose_to_kitti_string(const Eigen::Matrix4f& pose);
    
    /**
     * [功能描述]：将位姿矩阵转换为TUM格式字符串
     * 
     * 将4x4变换矩阵转换为TUM格式的字符串。
     * 提取平移向量和旋转矩阵，将旋转转换为四元数表示。
     * 
     * @param pose：4x4变换矩阵（SE(3)）
     * @param timestamp：时间戳（秒）
     * @return TUM格式字符串
     */
    std::string pose_to_tum_string(const Eigen::Matrix4f& pose, double timestamp);
    
    /**
     * [功能描述]：从PLY文件名提取帧编号
     * 
     * 解析PLY文件名，提取帧编号。
     * 例如："000123.ply" -> 123, "frame_0045.ply" -> 45
     * 
     * @param filename：PLY文件名（不包含路径）
     * @return 帧编号
     */
    int extract_frame_number(const std::string& filename);

private:
    // ===================================================================
    // 成员变量
    // ===================================================================
    
    std::shared_ptr<processing::Estimator> m_estimator;     ///< LiDAR里程计估计器，负责特征提取、位姿估计、回环检测等核心功能
    size_t m_last_keyframe_count = 0;                       ///< 上一次处理的关键帧数量，用于检测新关键帧的添加
};

} // namespace app
} // namespace lidar_odometry