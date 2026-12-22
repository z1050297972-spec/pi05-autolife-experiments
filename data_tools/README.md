# Data Tools：三路 `umi_ego` 无损剥离为纯双腕 `umi`（LeRobot v3.0）

本目录提供与 Stage 3/4/5 及方案 A 训练包装脚本严格对齐的无损数据集剥离与验证工具：

| 文件 | 作用 |
| :--- | :--- |
| [`strip_head_to_umi.py`](strip_head_to_umi.py) | 将任意已导出的 3 路 `umi_ego` LeRobot v3.0 数据集无损剥离为 2 路纯双腕 `umi` 数据集（含 `--verify` 全量验证） |
| [`test_strip_head_to_umi.py`](test_strip_head_to_umi.py) | 单元测试与负向变异回归测试（代数消元、`b"pandas"`/`b"huggingface"` 页脚清理、多段/偏移指纹、物理排序与缺视频拦截、`QUANTILES` 常数维校验） |

---

## 1. 剥离原理（方案一 · 零视频重编码 · 严格同源消融）

1. **视频**：仅保留 `videos/observation.images.left_wrist_0_rgb/` 与 `right_wrist_0_rgb/`（默认 `copy` 零重编码，支持 `--video-mode hardlink` 零额外磁盘占用），彻底移除 `base_0_rgb`。
2. **`data/chunk-*/file-*.parquet`**：
   - `action`（规范指尖系 `E*` 局部相对 SE(3) 单步增量 + 绝对夹爪）与 `timestamp`/`frame_index`/`episode_index`/`index`/`task_index` **逐位原样保留**；
   - `observation.state`（20D）由头摄系 `canonical_c_e_star_20d` 代数消元转换为双爪相对系 `canonical_inter_hand_e_star_20d`：
     - 左爪 `[0:9]` = 精确单位阵 $I_4$（`[0,0,0, 1,0,0, 0,1,0]`），`[9]` = $g_L$；
     - 右爪 `[10:19]` = $T_{E^*_L \leftarrow E^*_R} = (T_{C \leftarrow E^*_L})^{-1} T_{C \leftarrow E^*_R}$，`[19]` = $g_R$（头摄位姿 $T_{W\leftarrow C}$ 与手眼外参严格抵消）；
   - 自动校验全部 episode 全部步转移的 `SE(3)` 几何闭合 $H_{t+1} = \Delta_L^{-1} H_t \Delta_R$、夹爪对齐与末帧原地保持。
3. **`meta/` 全量同步清理**：
   - 清理 `info.json`、`stats.json` 与 `meta/episodes/*.parquet` 中的全部 `base_0_rgb` 列及其 `b"huggingface"` / `b"pandas"` 页脚元数据；
   - 重算每条 episode 及全局 `observation.state` 统计量（锁定 `[0:9]` 精确常数 `std=0.0`，使 `QUANTILES` 归一化恒为精确 `-1.0`）；
   - 重算并复核 `pi05_chunk_anchored_stats.json`，更新 `autolife_deploy_meta.json`（`mode="umi"`、`expected_state_format="canonical_inter_hand_e_star_20d"`、`handeye_yaml=null`、以及与 `pika_to_lerobot_pi05.py --mode umi` 一致的 `calibration_fingerprint`）。

---

## 2. 常用命令（复用剥离未来的三路数据集）

### 2.1 无损剥离并执行全量验收（推荐）
```bash
PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python \
  "/home/shawn/Desktop/pi0.5微调实验记录/data_tools/strip_head_to_umi.py" \
  --src /home/shawn/pika_datasets/<你的三路数据集>_lerobot_pi05 \
  --dst /home/shawn/pika_datasets/<你的纯UMI数据集>_umi_lerobot_pi05 \
  --video-mode copy --verify
```
> 若希望省磁盘空间，可将 `--video-mode copy` 改为 `--video-mode hardlink`（要求源与目标在同一文件系统）。

### 2.2 运行单元测试
```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python \
  "/home/shawn/Desktop/pi0.5微调实验记录/data_tools/test_strip_head_to_umi.py" -v
```

---

## 3. 纯 UMI 微调与 AutoLife 310 真机部署注意事项

1. **微调开训必传 `--policy.empty_cameras=1`**（以及 `--policy.use_relative_actions=false`）：
   ```bash
   /home/shawn/miniconda3/envs/lerobot/bin/python \
     "/home/shawn/Desktop/pi0.5微调实验记录/train/train_pi05_scheme_a.py" \
     --autolife-domain-adapt \
     --dataset.repo_id=local/2camera_umi_30ep \
     --dataset.root=/home/shawn/pika_datasets/2camera_umi_batch3_recovered_30ep_lerobot_pi05 \
     --policy.path=/home/shawn/.cache/huggingface/hub/models--lerobot--pi05_base/snapshots/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0 \
     --policy.device=cuda --policy.dtype=bfloat16 --policy.gradient_checkpointing=true \
     --policy.train_expert_only=true --policy.use_relative_actions=false --policy.push_to_hub=false \
     --policy.chunk_size=50 --policy.n_action_steps=50 --policy.empty_cameras=1 \
     --batch_size=4 --steps=5000 --save_freq=1000 \
     --output_dir="/home/shawn/Desktop/pi0.5微调实验记录/train/outputs/pi05_umi_30ep"
   ```
   - `--autolife-domain-adapt` 已适配 `mode="umi"`：保留双腕相机视场角对齐/旋转/黑指角中和与光照增广，**自动跳过头摄系 SE(3) 状态平移/旋转和 `q01/q99` 扩张**，严格锁定左爪 `[0:9] = I_4`。
2. **真机部署（AutoLife 310）**：
   - 客户端 [inference/robot/client.py](../inference/robot/client.py) 必须传 **`--state-format canonical_inter_hand_e_star_20d`**；
   - 工作站服务端 [inference/workstation/server.py](../inference/workstation/server.py) 会自动识别纯 UMI 权重，丢弃头摄帧并保持 `empty_camera_0` 零掩码；
   - 注：当前 C2 传输协议与机载采集仍要求 `rgbd_head` SHM 流保持在线（尽管服务端与模型完全忽略头摄画面），310 正常开启 `vision-service` 即可。
3. **对照防泄露提醒**：
   - `2camera_umi_batch3_recovered_30ep_lerobot_pi05` 的 30 条与 `2camera_umi_merged_48ep_lerobot_pi05` 的 `ep18..ep47` 完全同源，切勿将其中一批当作另一批的验证集。
