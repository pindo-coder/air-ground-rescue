# 2026-12-02 · Gazebo D 场景雾天救援

本次归档记录北京时间 2026 年 12 月 2 日的算法工作树、中央危险区雾天场景和独立评测证据。场景使用 Gazebo Harmonic、ROS 2 Jazzy 和 WSL2，含三名伤员、河谷雾效和横穿动态障碍。车端运行 YOLO 复核、VCTP 与 IGHA* 全局规划和神经网络局部规划，专家混合比例为 0。伤员真值由独立评测器读取。

## 当前结果

| 运行 | 独立评测结果 |
| --- | --- |
| [run11 完整基线](baseline/data/evaluation/summary.json) | **2/3 有效投送、0 碰撞、0 车体接触、0 误报**。状态为 `MISSION_PARTIAL`，行驶 106.937 m。 |
| 接手后的初轮整场 codex12 | 0/3 有效投送、0 碰撞、0 车体接触、0 误报。该轮测的是此快照之前的中间版本。 |
| [#2 最新专项 probe9](probe9/evaluation/summary.json) | 0 投送、0 碰撞、0 车体接触、1 误报。共取得 18 帧一致检测，融合位置距车 2.3545 m，超出 1.70 m 的车端门限，系统保留物资。 |
| 当前算法的完整验收 | `codex14` 已人工停止，未生成整场评测。归档中的两次有效投送来自 `run11` 基线。 |

| run11 航拍候选 | 仿真时间 | 独立评测距离 | 独立评测停稳 |
| --- | ---: | ---: | ---: |
| #1 | 429.9 s | 1.6684 m | 2.4 s |
| #11 | 566.3 s | 0.9518 m | 2.5 s |

当前代码统一了近目标停车与跟踪容差，阻塞式重规划前先发零速，复核使用拍摄时刻的位姿并要求独立配对的 RGB-D 帧。低洼目标支持经四轮通过性审计的换位观察。投送同时检查到航拍位置和车载融合位置的距离。

用独立评测轨迹复算，`probe9` 在 48.4 s 停于沟沿，距 #2 对应伤员水平 1.3894 m，近岸地面比伤员所在沟底约高 1.13 m。这一停车点满足现有评测的 1.8 m 水平距离条件，实际报告位置仍偏离伤员 1.0076 m，未发出投送事件。Gazebo 当前用停稳和车体水平距离计分，并显示静态箱体。物资能否在高差下落到伤员可取得的位置需要单独验证。

本快照的本地回归为 135 项通过、1 项跳过。晚间另行试验的车载前景深度提取和障碍净空调整仍待专项仿真确认，本次快照沿用 0.33 m 车载障碍净空参数。

## 仿真和回放

- [scene/D-central-fog.tar.gz](scene/D-central-fog.tar.gz) 是 WSL 实际使用的场景文件包，含 SDF、碰撞网格、材质、启动脚本及评测专用的真值。场景种子为 5，伤员姿态为俯卧、侧卧和半掩埋。
- [prior/](prior/) 含 run11 使用的先验通行图、航拍候选及补拍记录。仓库里的航拍伤员专用 YOLO 权重配合 [dagger_r2_policy.pt](dagger_r2_policy.pt) 供复跑使用。按 [Gazebo 环境手册](../../../gazebo/README.md) 准备车载通用 YOLO 权重和 ROS 环境。run11 车载权重 `models/yolo11n.pt` 的 SHA-256 为 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`。
- [baseline/](baseline/) 含可播放的 RViz2 录包、两次投送标记、两张确认图、完整行驶轨迹和原始评测。可在 WSL 从仓库根目录运行 `bash validation/gazebo/2026-12-02/baseline/open_rviz2.sh`。这是任务总览回放，两次标记采用各自的原仿真时间。

从仓库根目录复跑当前分支的车端算法。此命令沿用 run11 航测结果，新结果保存在独立的运行目录。

```bash
source /opt/ros/jazzy/setup.bash
archive=validation/gazebo/2026-12-02
(cd "$archive" && sha256sum -c SHA256SUMS)
mkdir -p gazebo/generated
tar -xzf "$archive/scene/D-central-fog.tar.gz" -C gazebo/generated
.venv/bin/python gazebo/run_gazebo_mission.py \
  --case D --mode rescue --profile full \
  --bundle-dir gazebo/generated/D-central-fog --map-from "$archive/prior" \
  --planner igha_vctp --local-policy neural \
  --local-checkpoint "$archive/dagger_r2_policy.pt" \
  --local-expert-mix 0.0 --local-seed 17 --detector yolo \
  --max-victims 3 --gps-noise-m 0.04 --timeout-s 950 --headless --record-cameras
```

全新航飞验证可省略 `--map-from`。当前雾天构型在 WSLg 上逐场运行，避免多个 Gazebo 渲染实例同时起步。

## 待完善

- **验证沟壑内伤员 #2 的可投送性。** 从沟沿逐个核对可到达、可停稳、车载视线及投送距离，保持 VCTP 和投送门限。回放同一组 RGB-D，检查检测框内前景深度、姿态补偿和落地投影。用不同观察位核对落点，避免把连续帧共有的偏差当作可信结果。如果整圈沟沿都找不到同时满足条件的车位，记录为地面车不可投送。
- **完成当前分支的整场验收。** 先用归档先验复跑，再从新航飞复验。每场以三名不同伤员都获有效投送、0 错误投送、0 碰撞和 0 车体接触为验收条件。保留每段重规划耗时、神经局规控制比例及回退原因。
- **继续调整 YOLO。** 碰到框准而落点偏的样本时优先检查深度定位。把雾天、半掩埋和难负样本加入 A/B 训练，C 用于阈值与模型选择，未用于调参的 D 构型用于盲测。分别统计空中候选召回、地面误报和最终有效投送数。
