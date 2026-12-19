# HDAAGT-conbine（精简版）

轨迹预测当前主线：**运动特征 → MLP → 车体系残差 + 匀速(CV)基线**。
原先的 Encoder_DAAG（图注意力/时序卷积/交通嵌入/混合注意力）、起步门控、
CV+CA 混合、弧线修正、信号相位等可选分支已删除（SinD 上用不到或不影响结果）。

## 目录结构

```
main.py                 入口：读 config → 数据（缓存/重建）→ 训练 → 测试
train.py                训练循环（早停看验证 loss）
test.py                 评估循环（ADE/FDE）
configs/sind2.yaml      当前唯一配置（SinD_v2）
models/
  HDAAGT.py             模型入口（薄包装，只调 MotionResidualHead）
  motion/
    kinematics.py       纯数学：fit_velocity / constant_velocity_baseline / to_local / to_world / heading_basis
    features.py         历史轨迹 + 场景 → 271 维运动特征；feature_dim 算维度
    head.py             MotionResidualHead：特征 → 残差 → 预测（唯一的 nn.Module）
utilz/
  scenes.py             Scenes 数据集容器（CPU 张量缓存 + 滑窗 + 屏蔽已见车）
  dataset.py            Scene_Process：CSV 表格 → 切块 → 滑窗 → 时间块划分
  metrics.py            有效掩码（hist_slot_mask）+ ADE/FDE 指标 + 损失
  rawcsv.py             读 CSV（有/无表头，只取前 n 列）
  utils.py              savelog / count_parameters / DataLoader_Scene
tools/
  check_motion.py       自检：维度 / 速度拟合 / 基线 / 零初始化 / 无历史槽位 / 钳位
```

## 数据与配置（configs/sind2.yaml）

- `detection_path`：SinD_v2_full_merged.csv（无表头 24 列，只取 `Columns_to_keep` 的 7 列）
- `sl=30, future=30, sw=4, sn=10, dwn_smple=1`：block 长 = 30+30+9×4 = 96 帧 → 8487 block × 10 窗
  → 训练 59400 / 验证 12730 / 测试 12726（屏蔽已见车之后）
- `split_mode: chronological_disjoint`：时间块前 70/15/15 划分，且后面的 split 把前面
  split 见过的车从 `Target_Valid` 剔掉（整条样本 target 全空则丢弃）
- `generate_data: true` 重建缓存并写 `Pickled/`；之后设 `false` 复用
- 特征维度 = `feature_dim(config)`（SL=30 时 271）：
  基础 147（朝向2+速度1+局部位移60+三档速度6+逐帧差分58+位置相位12+运动学7+时间隙1）
  + 全局运动64 + 观测掩码30 + 交通 one-hot 30（Zone12+Tr1 9+Tr2 9）
- `motion_baseline`: `constant_velocity`（纯 CV，默认）或 `cv_ca_blend`（CV+CA 混合；
  CA 二阶项按 `exp(−t/accel_decay_steps)` 衰减，`accel_fit_steps` 为加速度拟合窗）

## 运行

```bash
python tools/check_motion.py -c configs/sind2.yaml     # 先自检，应 PASS / FAIL 0
python -u main.py -c configs/sind2.yaml
```

训练结束会把最佳权重存到 `Pickled/best_trained_model{时间戳}.pth`，
在 Test 集上打印 `Average Displacement Error / Final Displacement Error`。
