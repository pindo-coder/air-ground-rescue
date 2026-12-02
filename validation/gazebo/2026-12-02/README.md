# 2026-12-02 · Gazebo D 场景雾天救援

本次归档记录北京时间 2026 年 12 月 2 日的算法工作树、中央危险区雾天场景和独立评测证据。场景使用 Gazebo Harmonic、ROS 2 Jazzy 和 WSL2，含三名伤员、河谷雾效和横穿动态障碍。车端运行 YOLO 复核、VCTP（18° 俯仰硬约束）与 IGHA* 全局规划及神经网络局部规划（`dagger_r2_policy.pt`，专家混合比例为 `0.0`）。伤员真值仅由独立评测器读取，控制器零真值泄漏。

## 当前结果

| 运行 | 独立评测结果 |
| --- | --- |
| [run11 完整基线](baseline/data/evaluation/summary.json) | **2/3 有效投送（#1、#11）、0 碰撞、0 车体接触、0 误报**。状态 `MISSION_PARTIAL`，定位 RMSE `0.1565 m`，行驶 `106.937 m`。 |
| [#2 旧版专项 probe9](probe9/evaluation/summary.json) | 0/1 投送、0 碰撞、0 车体接触、1 误报。共取得 18 帧一致检测，但旧版中值深度落至沟壁背景，融合位置距车 `2.3545 m`（超 `1.70 m` 门限）且定位误差 `1.0076 m`。 |
| **[#2 修复后专项 probe10](probe10/evaluation/summary.json)** | **1/1 有效投送（`MISSION_SUCCESS`）、0 碰撞、0 车体接触、0 误报**。跨视角有效复核 `19` 帧，定位误差降至 **`0.4865 m`**，实际水平投送距离 **`1.2989 m`**（停稳 `5.5 s`），最大横滚/俯仰 `6.49° / 5.99°`。 |
| **[整场验收 run13（最新代码）](run13/evaluation/summary.json)** | **2/3 有效投送（#1、#2 沟壑伤员均已成功投送）、0 碰撞、0 车体接触、0 误报**。状态 `MISSION_PARTIAL`，定位 RMSE **`0.3164 m`**，行驶 `129.529 m`，最大横滚/俯仰 `12.83° / 13.25°`；`#11` 因投送 `#2` 时可视化补给箱落于车头正前方北向窄道出口而触发安全停车（详见待完善）。 |

### 各伤员跨运行实测投送证据（3 名伤员均已有独立评测认证的 0 碰撞有效投送记录）

| 航拍候选 | 对应伤员 | 验证运行 | 仿真时间 | 独立评测水平距离 | 独立评测停稳 | 跨视角命中 / 复核图 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `#1` | `search_victim_1`（俯卧） | [run13](run13/evaluation/summary.json) | 561.9 s | **1.4890 m** | 2.3 s | 7 帧 · [确认图](run13/rover/victim_01_confirm.jpg) |
| `#2` | `search_victim_3`（沟壑半掩埋） | [run13](run13/evaluation/summary.json) | 660.1 s | **1.3247 m** | 3.4 s | 18 帧 · [确认图](run13/rover/victim_02_confirm.jpg) |
| `#2` | `search_victim_3`（沟壑半掩埋） | [probe10](probe10/evaluation/summary.json) | 47.7 s | **1.2989 m** | 5.5 s | 19 帧 · [确认图](probe10/rover/victim_02_confirm.jpg) |
| `#11` | `search_victim_2`（侧卧） | [run11](baseline/data/evaluation/summary.json) | 566.3 s | **0.9518 m** | 2.5 s | 18 帧 · [确认图](baseline/data/rover/victim_11_confirm.jpg) |

### 本次更新已落地并经实跑验证的修复

1. **双峰沟壑前景深度聚类定位**（`controllers/search_agent/perception.py`）：针对矩形 YOLO 检测框同时包含前景伤员头部与背景沟壁的双峰深度分布，改用 25 分位前景锚点（`±0.35 m` 内点聚类）替代简单全局中位数，消除 `+0.85 m` 跳变至沟壁的问题；`#2` 定位误差由 `1.0076 m`（误报）降至 `0.4865 m`（`probe10`）/ `0.3164 m`（`run13` 双人 RMSE）。
2. **细栅格障碍净空去量化跳变**（`controllers/uav_map_rover/route_tracker.py`）：将默认 `obstacle_margin_m` 由 `0.33 m` 调整为 `0.30 m`（消除 `0.125 m` EDT 离散量化在 `0.3125 m` 处直接跃升至 `0.4375 m` 封死 `shrub_14` 旁 `0.85 m` 通道的伪堵塞），保持 `blocked_margin_m=0.36 m`、`prior_margin_m=0.25 m` 与 VCTP `18°` 硬约束不变。
3. **坡面原地转向防滑移位置保持**（`gazebo/ros2_rescue/rover_nav_node.py`）：在 `confirm_turn` 阶段记录到达锚点并加入沿车体纵轴的小幅位置保持负反馈（同时将转向角速度上限由 `0.55` 提至 `0.75 rad/s`），避免在 `+5.8°` 下坡面原地转向时滑出 `usable_fine` 确认区边界。
4. **确认地面起点安全起锚恢复**（`controllers/uav_map_rover/rescue_mission.py`）：仅当车体位于 `FREE` 先验地面且距 `usable_fine` 不超过 `0.48 m`、连线无障碍时，允许全局选点回锚至最近 `usable_fine` 格并继续接受完整 VCTP 审计（严格禁止在 `BLOCKED` / `UNKNOWN` 区域触发）。

同时保留前序快照的全部一致性机制：近目标停车与跟踪容差统一、阻塞重规划前零速保护、拍摄时刻位姿与独立配对 RGB-D 复核、低洼目标审计换位观察，以及航拍与融合双距离投送门限检查。

> 说明：Gazebo 当前独立评测以停稳时长与车体水平距离（≤ `1.80 m`）判定投送，并生成静态非碰撞可视化箱体；对于沟壑内约 `1.13 m` 高差的物理抛投落点可达性需在真机/动力学层面单独验证。

## 仿真和回放

- [scene/D-central-fog.tar.gz](scene/D-central-fog.tar.gz) 是 WSL 实际使用的场景文件包，含 SDF、碰撞网格、材质、启动脚本及评测专用的真值。场景种子为 5，伤员姿态为俯卧、侧卧和半掩埋。
- [prior/](prior/) 含 `run11` / `run13` 使用的先验通行图、航拍候选及补拍记录。仓库里的航拍伤员专用 YOLO 权重配合 [dagger_r2_policy.pt](dagger_r2_policy.pt) 供复跑使用。按 [Gazebo 环境手册](../../../gazebo/README.md) 准备车载通用 YOLO 权重和 ROS 环境。车载权重 `models/yolo11n.pt` 的 SHA-256 为 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`。
- [baseline/](baseline/) 含 `run11` 可播放的 RViz2 录包、两次投送标记、两张确认图、完整行驶轨迹和原始评测。可在 WSL 从仓库根目录运行 `bash validation/gazebo/2026-12-02/baseline/open_rviz2.sh`。
- [probe10/](probe10/) 与 [run13/](run13/) 含 2026-12-02 晚间修复后针对沟壑伤员 `#2` 与整场任务的独立评测摘要、轨迹、事件日志与车载复核图像（含 `run13` 在 `#11` 前因补给箱遮挡停车的实拍图 [abort_v11_fpv.jpg](run13/rover/abort_v11_fpv.jpg)）。

从仓库根目录复跑当前分支的车端算法（沿用归档航测先验，新结果写入独立运行目录）：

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

- **完成同场 3/3 全员零碰撞整场验收（修复 `#2 -> #11` 出口箱体自遮挡）。** 在 `run13` 中车体已零碰撞成功投送 `#1` 与沟壑内 `#2`（距 `#11` 仅剩 `2.73 m` 直线通道），但因 `DELIVERY_REAPPROACH` 复用近期复核跳过了到达后转向面对 `#2`，导致非碰撞可视化补给箱 `supply_crate_02` 生成于车头正前方 `0.42 m` 的北向窄道中（见 [abort_v11_fpv.jpg](run13/rover/abort_v11_fpv.jpg)），被车端 RGB-D 识别为障碍物触发 `STOPPED_SAFE`。下次在 WSL 上将 `DELIVERY_REAPPROACH` 改为到达后仍转向面对伤员再投放（使箱体落于沟沿而非北向出口走廊），随即复跑整场验收 `3/3 MISSION_SUCCESS` 并更新 3 人全流程 RViz2 录包。
- **完成无 `--map-from` 的全新航飞端到端复验与未见构型盲测。** 先用归档先验跑通同场 `3/3`，再执行完整航测 + 地面救援端到端验收；每次以 `3/3` 有效投送、`0` 误报、`0` 碰撞、`0` 车体接触为通过标准，并记录各段重规划耗时、神经网络直控比例与回退原因。
- **继续优化航拍与车端 YOLO 及极端天气鲁棒性。** 将雾天、半掩埋与难负样本补充至 A/B 训练集，C 场景做阈值与模型选择，未参与调参的 D 构型做盲测；分别统计空中候选召回率、地面误报率与最终有效投送数。
- **沟壑高差物理投送机构评估。** 针对沟沿与沟底约 `1.13 m` 高差场景，后续补充带物理碰撞与弹道落点验证的物资投放测试。
