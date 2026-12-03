# 2026-12-02 / 2026-12-03 · Gazebo D 场景雾天救援（3/3 全员零碰撞 `MISSION_SUCCESS` · 路径缩短 32.1%）

本次归档记录北京时间 2026 年 12 月 2 日至 12 月 3 日的算法工作树、中央危险区雾天场景、完整 3/3 实跑独立评测证据及 RViz2 回放录包。场景使用 Gazebo Harmonic、ROS 2 Jazzy 和 WSL2，含三名伤员（俯卧、侧卧、沟壑半掩埋）、河谷雾效与横穿动态障碍。车端运行 YOLO 复核、VCTP（18° 俯仰硬约束）与 IGHA* 全局规划及神经网络局部规划（`dagger_r2_policy.pt`，专家混合比例 `0.0`）。伤员真值仅由独立评测器读取，控制器零真值泄漏。

## 当前结果（独立评测器验证）

| 运行 | 日期 | 独立评测结果 |
| --- | --- | --- |
| **[run27 路径缩短版 3/3 验收（最新代码）](run27/data/evaluation/summary.json)** | **2026-12-03** | **`MISSION_SUCCESS` · 3/3 有效投送（`#1`、`#11`、沟壑 `#2`）、3/3 跨视角有效上报、0 误报、0 碰撞、0 车体接触**。行驶 **`89.568 m`（较 `run20` 缩短 `42.325 m / -32.1%`）**，耗时 **`654.0 s`（`-36.0 s`）**，最小安全裕度 **`+0.0287 m`**，最大横滚/俯仰 `13.24° / 15.43°`，定位 RMSE `0.5687 m`。 |
| [run20 首次整场 3/3 验收](run20/data/evaluation/summary.json) | 2026-12-03 | `MISSION_SUCCESS` · 3/3 有效投送、3/3 跨视角有效上报、0 误报、0 碰撞、0 车体接触。定位 RMSE `0.4207 m`，最大横滚/俯仰 `12.82° / 13.07°`，行驶 `131.893 m`（在 `d_tree_18` 树冠下方触发旧版高度上限 `1.45 m` 伪墙绕行），耗时 `690.0 s`。 |
| [probe10 沟壑伤员 #2 专项](probe10/evaluation/summary.json) | 2026-12-02 | 1/1 有效投送（`MISSION_SUCCESS`）、0 碰撞、0 车体接触、0 误报。跨视角复核 `19` 帧，定位误差 `0.4865 m`，实际水平距离 `1.2989 m`（停稳 `5.5 s`）。 |
| [run13 中间整场对比](run13/evaluation/summary.json) | 2026-12-02 | 2/3 有效投送（`#1`、`#2`）、0 碰撞、0 车体接触、0 误报、定位 RMSE `0.3164 m`。 |
| [run11 早期完整基线](baseline/data/evaluation/summary.json) | 2026-12-02 | 2/3 有效投送（`#1`、`#11`）、0 碰撞、0 车体接触、0 误报、定位 RMSE `0.1565 m`、行驶 `106.937 m`。 |
| [probe9 旧版对比](probe9/evaluation/summary.json) | 2026-12-02 | 0/1 投送、0 碰撞、1 误报（修复前中值深度跳变至沟壁背景，`1.0076 m` 误差）。 |

### `run27`（最新）同场 3/3 全员独立评测投送明细

| 投送次序 | 航拍候选 | 对应伤员与姿态 | 仿真时间 | 独立评测水平距离 | 独立评测停稳 | 跨视角命中 / 车载确认图 |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | `#1` | `search_victim_1`（俯卧） | 498.9 s | **1.5652 m** | 2.4 s | 13 帧 · [确认图](run27/data/rover/victim_01_confirm.jpg) |
| 2 | `#11` | `search_victim_2`（侧卧） | 523.1 s | **1.3768 m** | 2.6 s | 19 帧 · [确认图](run27/data/rover/victim_11_confirm.jpg) |
| 3 | `#2` | `search_victim_3`（沟壑半掩埋） | 654.3 s | **1.2915 m** | 2.6 s | 6 帧 · [确认图](run27/data/rover/victim_02_confirm.jpg) |

轨迹缩短对照图见 [run20_vs_run27_path_comparison.png](run27/run20_vs_run27_path_comparison.png)。

### 关键算法修复汇总（均已通过本地回归测试 + `run27` 整场实跑验证）

1. **树冠悬空枝叶高度上限过滤与林下直穿**（`controllers/uav_map_rover/route_tracker.py`）：
   - 将 LiDAR 与 RGB-D 地面障碍提取上限由 `1.50 / 1.45 m` 下调至贴合 `0.42 m` 车高的 **`0.70 m`**（未知区 `0.75 m`），同时严格保留原有下限（LiDAR `>= 0.16 m`、RGB-D `>= 0.15 m`）确保平躺伤员肢体仍被检出。彻底消除 `d_tree_18` 处 `0.75–1.45 m` 悬空树冠投影成 2D 伪墙导致的 `+46 m` 外圈大绕行，整场距离由 `131.893 m` 降至 **`89.568 m`（-32.1%）**。
2. **重规划树根微凸起避让光环与开阔区树干边界安全裕度**（`controllers/uav_map_rover/route_tracker.py`、`controllers/uav_map_rover/rescue_mission.py`）：
   - 在 `replan_with_audit` 中引入与全局一致的缓存 `bump_halo` 阶跃代价（`15.0 + 35.0 * (bh - 0.032) / 0.012`）并将开阔区 `edge_pen` 提至 `3.2`，确保直穿林下通道时仍稳健绕开 `2–3.5 cm` 地表树根与孤立树干，保持 `0` 碰撞与 `+0.0287 m` 正安全裕度。
3. **平躺伤员安全停靠距与近距二次靠拢防越体保护**（`controllers/uav_map_rover/rescue_mission.py`、`gazebo/ros2_rescue/rover_nav_node.py`）：
   - 将默认停靠距调至 `1.30 / 1.40 m`、当前活跃目标禁区扩至 `0.62 m`，平地腿到点容差统一至 `0.20 m`（`DELIVERY_REAPPROACH` 维持 `0.11 m`），并为近距重靠拢加入路径距伤员 `>= 0.95 m` 净空校验；同时将沟壑近距重靠拢上限设为 `hard_limit_m - 0.05`（`1.65 m`），保证南侧沟沿合法停靠点可达。
4. **双峰沟壑前景深度聚类定位**（`controllers/search_agent/perception.py`）：矩形 YOLO 检测框改用 25 分位前景锚点（`±0.35 m` 内点聚类），消除沟壑背景墙 `+0.85 m` 跳变。
5. **坡面原地转向防滑移、确认地面起点安全起锚与低洼窄道拓扑避回溯**（`gazebo/ros2_rescue/rover_nav_node.py`、`controllers/uav_map_rover/rescue_mission.py`）：`confirm_turn` / `depart_align` 纵轴位置保持；仅在 `FREE` 地面允许 `<= 0.48 m` 安全起锚恢复并经 VCTP 完整审计；优先顺路处置近旁平地目标（`#1 → #11 → #2`）再进入沟壑窄道。

> 说明：Gazebo 当前独立评测以停稳时长与车体水平距离（≤ `1.80 m`）判定投送，并生成静态非碰撞可视化箱体；对于沟壑内约 `1.13 m` 高差的物理抛投落点可达性需在真机/动力学层面单独验证。

## 仿真和回放

- **[run27/](run27/)**（最新推荐 · 89.57 m）：含 **3/3 `MISSION_SUCCESS`** 完整 RViz2 录包（`rosbag/run27_rosbag_0.mcap`）、3 张车载确认图、全轨迹、独立评测报告及轨迹对照图 [run20_vs_run27_path_comparison.png](run27/run20_vs_run27_path_comparison.png)。在 WSL 仓库根目录运行 `bash validation/gazebo/2026-12-02/run27/open_rviz2.sh` 即可一键回放。
- **[run20/](run20/)**（历史 3/3 对照 · 131.89 m）：保留缩短路径前的首次全员 `MISSION_SUCCESS` 录包与 RViz2 截图 [rviz2_run20.png](run20/rviz2_run20.png)。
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

- **完成无 `--map-from` 的全新航飞端到端验收与未见构型盲测。** 当前 `run27` 复用归档航测先验已跑通同场 `3/3 MISSION_SUCCESS` 并将路径缩短至 `89.568 m`；下一步需在不传 `--map-from` 的完整航测 + 地面救援端到端流程以及未见随机种子 D 构型上重复验收，每次仍以 `3/3` 有效投送、`0` 误报、`0` 碰撞、`0` 车体接触为硬标准，并汇总重规划耗时、神经直控占比与回退原因。
- **继续优化航拍与车端 YOLO 及极端天气鲁棒性。** 将雾天、半掩埋与难负样本补充至 A/B 训练集，C 场景做阈值与模型选择，未参与调参的 D 构型做盲测；压低空中 2-view 假阳性候选数量（当前 `run3` 先验中 11 个候选含 8 个 2-view 假候选，虽均在车端零误报过滤，但优化空中精度可进一步缩短搜索与规划开销）。
- **沟壑高差物理投送机构评估。** 针对沟沿与沟底约 `1.13 m` 高差场景，后续补充带物理碰撞与弹道落点验证的物资投放测试。
