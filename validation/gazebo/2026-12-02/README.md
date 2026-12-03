# 2026-12-02 / 2026-12-03 · Gazebo D 场景雾天救援（3/3 全员零碰撞 `MISSION_SUCCESS`）

本次归档记录北京时间 2026 年 12 月 2 日至 12 月 3 日的算法工作树、中央危险区雾天场景、完整 3/3 实跑独立评测证据及 RViz2 回放录包。场景使用 Gazebo Harmonic、ROS 2 Jazzy 和 WSL2，含三名伤员（俯卧、侧卧、沟壑半掩埋）、河谷雾效与横穿动态障碍。车端运行 YOLO 复核、VCTP（18° 俯仰硬约束）与 IGHA* 全局规划及神经网络局部规划（`dagger_r2_policy.pt`，专家混合比例 `0.0`）。伤员真值仅由独立评测器读取，控制器零真值泄漏。

## 当前结果（独立评测器验证）

| 运行 | 日期 | 独立评测结果 |
| --- | --- | --- |
| **[run20 整场 3/3 验收（最新代码）](run20/data/evaluation/summary.json)** | **2026-12-03** | **`MISSION_SUCCESS` · 3/3 有效投送（`#1`、`#11`、沟壑 `#2` 同场全部投送）、3/3 跨视角有效上报、0 误报、0 碰撞、0 车体接触**。定位 RMSE **`0.4207 m`**，最大横滚/俯仰 **`12.82° / 13.07°`**，行驶 `131.893 m`，耗时 `690.0 s`。 |
| [probe10 沟壑伤员 #2 专项](probe10/evaluation/summary.json) | 2026-12-02 | **1/1 有效投送（`MISSION_SUCCESS`）、0 碰撞、0 车体接触、0 误报**。跨视角复核 `19` 帧，定位误差 `0.4865 m`，实际水平距离 `1.2989 m`（停稳 `5.5 s`）。 |
| [run13 中间整场对比](run13/evaluation/summary.json) | 2026-12-02 | 2/3 有效投送（`#1`、`#2`）、0 碰撞、0 车体接触、0 误报、定位 RMSE `0.3164 m`（定位出 `#2` 投送后补给箱落于北向窄道出口导致的 `#11` 停车问题）。 |
| [run11 早期完整基线](baseline/data/evaluation/summary.json) | 2026-12-02 | 2/3 有效投送（`#1`、`#11`）、0 碰撞、0 车体接触、0 误报、定位 RMSE `0.1565 m`、行驶 `106.937 m`。 |
| [probe9 旧版对比](probe9/evaluation/summary.json) | 2026-12-02 | 0/1 投送、0 碰撞、1 误报（修复前中值深度跳变至沟壁背景，`1.0076 m` 误差）。 |

### `run20` 同场 3/3 全员独立评测投送明细

| 投送次序 | 航拍候选 | 对应伤员与姿态 | 仿真时间 | 独立评测水平距离 | 独立评测停稳 | 跨视角命中 / 车载确认图 |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | `#1` | `search_victim_1`（俯卧） | 561.7 s | **1.5000 m** | 2.3 s | 9 帧 · [确认图](run20/data/rover/victim_01_confirm.jpg) |
| 2 | `#11` | `search_victim_2`（侧卧） | 585.6 s | **1.5602 m** | 2.6 s | 17 帧 · [确认图](run20/data/rover/victim_11_confirm.jpg) |
| 3 | `#2` | `search_victim_3`（沟壑半掩埋） | 690.4 s | **1.2728 m** | 2.6 s | 17 帧 · [确认图](run20/data/rover/victim_02_confirm.jpg) |

### 关键算法修复汇总（均已通过本地 138 项回归测试 + `run20` 整场实跑验证）

1. **双峰沟壑前景深度聚类定位**（`controllers/search_agent/perception.py`）：矩形 YOLO 检测框改用 25 分位前景锚点（`±0.35 m` 内点聚类），消除沟壑背景墙 `+0.85 m` 跳变。
2. **细栅格障碍净空去量化跳变与起点恢复防误判**（`controllers/uav_map_rover/route_tracker.py`）：默认 `obstacle_margin_m` 调至 `0.30 m` 消除 `0.125 m` EDT 量化伪堵塞；`route_needs_replan` 保留已通过 VCTP 审计的恢复起锚点 `pts[0]`（同时继续严格校验 `pts[0] -> pts[1]` 实时障碍及 `pts[1..]` 全部路点）。
3. **坡面原地转向防滑移位置保持 + 面对伤员投放与短程靠拢精度收紧**（`gazebo/ros2_rescue/rover_nav_node.py`）：
   - `confirm_turn` 与 `depart_align` 均加入锚点纵轴位置保持负反馈，防止下坡原地转向滑出确认边界；
   - `DELIVERY_REAPPROACH` 到点容差收紧至 `0.11 m`，到达后依然转向面对伤员再投放（使箱体落于沟沿而非出口通道），并在贴边近距视角退化时保留 45 s 内已认证且在当前车位满足 `<= 1.70 m` 门限的近期复核；
   - `range_needs_new_view` 严格限制在 `1.12 m .. hard_limit_m - 0.10 m` 内环向内靠拢，不再误向外扩环。
4. **确认地面起点安全起锚恢复、通道居中偏好与低洼窄道拓扑避回溯**（`controllers/uav_map_rover/rescue_mission.py`）：
   - 仅在 `FREE` 地面允许 `<= 0.48 m` 安全起锚恢复并接受完整 VCTP 审计；
   - 局部靠拢评分加入净空居中偏好；
   - 当高优先级队列仅剩低洼沟壑窄道目标（`sunken_target=True`）时，优先顺路处置近旁（`<= 4.5 m`）平地目标（`#1 → #11 → #2`），同时严格保留平地高优先级目标的原有排序不变。

> 说明：Gazebo 当前独立评测以停稳时长与车体水平距离（≤ `1.80 m`）判定投送，并生成静态非碰撞可视化箱体；对于沟壑内约 `1.13 m` 高差的物理抛投落点可达性需在真机/动力学层面单独验证。

## 仿真和回放

- **[run20/](run20/)**（推荐）：含 **3/3 `MISSION_SUCCESS`** 完整 RViz2 录包（`rosbag/run20_rosbag_0.mcap`）、3 张车载确认图、全轨迹、独立评测报告及 RViz2 截图 [rviz2_run20.png](run20/rviz2_run20.png)。在 WSL 仓库根目录运行 `bash validation/gazebo/2026-12-02/run20/open_rviz2.sh` 即可一键回放。
- [scene/D-central-fog.tar.gz](scene/D-central-fog.tar.gz)：WSL 实际使用的场景文件包（种子 5，俯卧/侧卧/沟壑半掩埋 + 河谷雾效 + 横穿动态障碍）。
- [prior/](prior/)：先验通行图、航拍候选及补拍记录；配合仓库内航拍伤员权重与 [dagger_r2_policy.pt](dagger_r2_policy.pt) 复跑。车载权重 `models/yolo11n.pt` 的 SHA-256 为 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`。
- [baseline/](baseline/)、[probe9/](probe9/)、[probe10/](probe10/)、[run13/](run13/)：保留全过程消融与修复演进证据。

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

- **完成无 `--map-from` 的全新航飞端到端验收与未见构型盲测。** 当前 `run20` 复用归档航测先验已跑通同场 `3/3 MISSION_SUCCESS`；下一步需在不传 `--map-from` 的完整航测 + 地面救援端到端流程以及未见随机种子 D 构型上重复验收，每次仍以 `3/3` 有效投送、`0` 误报、`0` 碰撞、`0` 车体接触为硬标准，并汇总重规划耗时、神经直控占比与回退原因。
- **继续优化航拍与车端 YOLO 及极端天气鲁棒性。** 将雾天、半掩埋与难负样本补充至 A/B 训练集，C 场景做阈值与模型选择，未参与调参的 D 构型做盲测；压低空中 2-view 假阳性候选数量（当前 `run3` 先验中 11 个候选含 8 个 2-view 假候选，虽均在车端零误报过滤，但优化空中精度可进一步缩短搜索与规划开销）。
- **沟壑高差物理投送机构评估。** 针对沟沿与沟底约 `1.13 m` 高差场景，后续补充带物理碰撞与弹道落点验证的物资投放测试。
