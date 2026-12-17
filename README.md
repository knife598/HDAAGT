# HDAAGT 车道输入与多轨迹输出合并版

默认采用 main 的车体坐标系运动残差与车辆图交互主干，接入 jwj 的 GMM 多候选输出。`main.py` 默认读取 `configs/config_sind_gmm_full.yaml`，使用服务器现有的 `SinD_v2_full_merged.csv` 全量数据，从头训练三候选模型。每条候选由匀速外推与网络残差相加得到，输出均值直接以米表示。

```bash
conda activate hdaagt310
cd /home/ky1/sjkx/HDAAGT_J
python -u main.py --config configs/config_sind_gmm_full.yaml
```

新配置采用独立缓存 `Pickled/SinDFullMotionGMM`，并读取 CSV 同名 `.meta.json` 的录制边界。首次运行重新生成缓存，之后可以将 `generate_data` 改为 `false`。新结构需要重新训练，权重保存到 `Pickled/SinDFullMotionGMM/best_model.pth`。设 `Train: false`、`Load_Model: true`、`Test: true` 后用相同命令评测。旧 jwj 配置由入口自动转入 `legacy/` 的原训练链路，原配置、旧网格输出、回归头和旧 GMM 实验仍可运行。

### 合并后的指标与候选修正

- top-1 依据预测置信度，为每辆车选择一条完整候选，整个预测时域固定模式编号。
- mixture mean 计算候选加权均值，用于和旧混合均值实验对照。
- oracle 按整条轨迹的 ADE 选择候选，再报告同一候选的 FDE。它使用未来真值，仅作为候选覆盖能力的参考。
- GMM NLL、WTA、DAD、MTR、NLL+WTA 损失及时间和熵权重设置均保留。计算只覆盖显式有效未来点，最佳权重默认依据验证集 top-1 ADE 选择。
- main 的车道、红灯等待、首车转绿和后车延时规则逐条作用于候选均值。权重保留，标准差仍表示网络原始输出，经过规则处理后的标准差需要另外做概率校准验证。

全量转换 CSV 当前含位置和灯组类别，缺少真实 Lane 和首车字段。默认配置的 `Lane: null` 表示未知车道，图分支仍使用车辆距离交互。要验证真实车道和排队规则的增益，应使用 main 的长春标注 CSV、参考车道文件和对应配置。跨路口不能套用长春的区域到灯组映射、停止线几何或反应时间分布。

### 多候选图片与独立预测

```bash
python tools/visualize_sind_trajectories.py \
  --config configs/config_sind_gmm_full.yaml \
  --checkpoint Pickled/SinDFullMotionGMM/best_model.pth \
  --split Test --sample-index 3 --show-candidates \
  --output outputs/sind_full_sample3.png

python tools/visualize_sind_trajectories.py \
  --config configs/config_sind_gmm_full.yaml \
  --checkpoint Pickled/SinDFullMotionGMM/best_model.pth \
  --split Test --all-samples --show-candidates \
  --output outputs/sind_full_all

python predict.py --config configs/config_sind_gmm_full.yaml \
  --checkpoint Pickled/SinDFullMotionGMM/best_model.pth \
  --input history.npz --output prediction.npz
```

图片采用蓝色历史、绿色真实未来、橙色所选预测、紫色其他候选，真实终点为菱形，预测终点为五角星。`predict.py` 的 NPZ 输出包括 `predicted_xy_m`、`agent_valid`、`future_offset_s`，以及 GMM 的 `candidate_xy_m`、`candidate_weights`、`candidate_std_m`。输入只包含历史观测及显式有效性掩码。

### 合并检查

```bash
python -m unittest discover -s tests -v
```

使用 `python -u main.py --config configs/config_changchun_gmm_train.yaml` 可从头训练带真实车道、灯色及首车输入的三候选模型。该配置采用 main 的长春标注 CSV，权重保存在 `Pickled/ChangchunMotionGMM/best_model.pth`。训练后使用 `python -u main.py --config configs/config_changchun_gmm_eval.yaml` 执行逐候选排队与车道修正，所需的 main 常规基线权重和车道参考文件需在服务器上存在。

以下内容保留 main 原有长春模型的使用说明，命令显式指定长春配置。车道参考文件和训练权重由服务器提供，这些文件原本未进入 Git。

## main 分支原有长春队列模型

当前版本用约 3 秒历史预测未来 3 秒的米制轨迹。图注意力结合车道、灯色和首车标记。区域 3、7 看灯 1，区域 5、9 看灯 2。转绿后，首车起步修正对训练段中可能的反应时间求平均。最近 0.4 秒内缺少持续前移证据时，采用较慢的反应样本，并减弱轨迹中过早的前移。同车道前后车都确认在排队时，后车按直接前车的预测起步时间留出约 0.7 秒的最短反应时间。

历史灯色连续且最近三个完整周期足够稳定时，模型用最短观测周期估计最早转绿时间，额外预留 1 秒余量。若首车仍在等红灯，过早的起步轨迹会推迟到估计的放行时刻。转绿后，模型会减小静止首车预测轨迹中的横向漂移，随着预计起步距离增长逐步放松。周期估计只使用预测时刻及此前的灯色。

移动中的车辆接近路口或刚进入路口时，模型可用最近一次稳定的进口车道修正轨迹。车道 1 的候选路径为直行和左转，车道 2 为直行和右转。参考路径取自训练段已完整驶出路口的原始米制轨迹。模型结合已观测轨迹和初步预测，在两条允许的参考路径中选择一条并向它平滑修正。修正采用软约束，输出仍可能偏离参考路径。车道或方向不明确、车辆在排队等待时，沿用原预测。实际预测只用历史观测。

## 服务器复跑

将整个模型目录上传后，在该目录执行。

```bash
python -m pip install -r requirements.txt
python -u main.py --config configs/config_changchun_queue_eval.yaml
```

长春单轨迹评测使用 `configs/config_changchun_queue_eval.yaml`，需要服务器上的标注车辆轨迹、车道参考路径和两份已有权重。首次运行会在 `Pickled/ChangchunQueueCausalFeatures` 生成场景缓存。以后可将 `generate_data`（重建场景缓存开关）设为 `false` 复用这份缓存。若要直接从当前数据评测并跳过缓存写入，可运行 `python -u main.py --config configs/config_changchun_queue_eval.yaml --csv data/changchun_signals_with_first_car.csv`。

- `data/changchun_signals_with_first_car.csv` 是当前模型数据。
- `data/changchun_lane_routes.json` 提供长春四个进口的米制参考路径。配置中的 `lane_routes`（车道路径修正）指定文件及其混合权重。评测其他路口时，使用相应米制坐标的参考路径或去掉这项配置。
- `Pickled/ChangchunFirstCar/best_motion.pth` 提供排队起步预测。
- `Pickled/ChangchunGraphQueueBaseline/best_motion.pth` 提供常规轨迹预测。两份权重共同组成这版模型。

终端和 `logs/log-*.txt` 都会记录两份权重已有的逐轮训练和验证结果，并标记验证时选中的轮次。紧接着的测试结果用这两份选中的权重计算。若开启训练，每轮结束时也会实时写入当前训练和验证指标。

继续训练首车模型时使用单独配置。它从现有 `Pickled/ChangchunFirstCar/best_motion.pth`（首车模型权重）载入参数，将新权重保存到 `Pickled/ChangchunFirstCarContinued/best_motion.pth`，不覆盖原权重。该配置以 `learning_rate`（学习率）0.0001 微调，数据划分种子保持 42，首次运行会按当前 CSV 重建场景缓存。运行命令如下：

```bash
python -u main.py --config configs/config_changchun_continue_train.yaml
```

当前训练程序从旧权重继续模型参数，但会重新创建优化器，不会恢复上次的优化器状态或训练轮次计数。训练完成后，评测和全景可视化仍使用评测配置，并将其 `Load_Model_Path`（加载权重路径）及 `--checkpoint`（检查点路径）改为新生成的权重。

### 原版与当前模型

| 部分 | 最原始的 HDAAGT | 当前长春版 |
|---|---|---|
| 坐标与输出 | 像素位置分桶，预测离散坐标类别 | 连续米制坐标，以匀速外推为基线，在车辆朝向坐标系里预测运动残差 |
| 车辆交互 | 位置编码器内已有图注意力 | 延用图注意力机制并接到运动分支，新增同进口同车道直接前车边 |
| 场景输入 | 像素坐标、区域和灯组类别 | CSV 可按列映射，增加车辆类别、车道、首车标记，以及按进口匹配的灯色和已观测到的红转绿 |
| 放行和走向 | 从轨迹预测中学习车辆运动 | 增加排队起步分支、首车红绿灯修正、后车反应间隔和车道参考路径 |
| 扰动 | 像素历史坐标的训练增强 | 可选的米制历史坐标加噪评测 |

坐标单位、数据划分、模型输出结构和训练损失属于版本差异。用原版做定量对照时，需要把两版放在相同的数据划分和预测时长上，并将输出转换到同一米制坐标系。下面的开关用于固定当前两份权重的推理消融。

### 推理模块开关

在默认配置的 `inference_modules`（推理模块开关）下面将对应项改为 `false`，再运行 `python -u main.py --config configs/config_changchun_queue_eval.yaml`。该段默认全开。顶层结构字段要和两份权重匹配。

| 开关 | 关掉后的效果 |
|---|---|
| `motion_residual`（运动残差） | 两个网络分支的基础轨迹使用匀速外推，后续启用的修正继续生效。 |
| `graph_attention`（运动分支的图注意力） | 以零向量代替图注意力输出，保留训练好的融合层。 |
| `front_vehicle_edge`（图中的直接前车边） | 图里只剩距离邻接。后车反应规则仍可独立使用直接前车。 |
| `vehicle_type_input`（网络车辆类别输入） | 屏蔽网络的车辆类别编码。 |
| `lane_input`（网络车道输入） | 屏蔽网络的车道编码。图邻接、排队规则和路径修正的开关各自管理对车道的使用。 |
| `signal_input`（网络信号输入） | 屏蔽网络的灯色、灯组匹配和红转绿特征。红绿灯修正规则可独立控制。 |
| `first_car_input`（网络首车输入） | 屏蔽网络的首车标记及其已知状态。首车后处理和评测仍可使用原标签。 |
| `queue_startup_model`（排队起步分支混合） | 轨迹使用常规模型作为起点。起步网络仍提供起步指标，其位移门控只有在参与混合时才影响最终轨迹。 |
| `startup_gate`（起步概率门控） | 起步分支输出位移时跳过概率门控。 |
| `green_start`（转绿后首车起步修正） | 跳过转绿后的首车轨迹修正，包括其中的横向漂移抑制。 |
| `green_lateral_damping`（静止首车横向漂移抑制） | 只关闭转绿修正中的横向部分。 |
| `red_release_guard`（红灯等待修正） | 跳过基于历史信号周期的首车延时。 |
| `follower_delay`（后车最短反应时间约束） | 跳过后车起步顺序和间隔的轨迹修正。 |
| `lane_routes`（车道路径软约束） | 跳过车道参考路径对轨迹的修正。 |

用 `--ablate`（逐项关闭模块评测）可以在一次运行里自动对比。以下命令读取同一份 CSV，逐项使用同一批测试窗和权重。输出包含基准、误差变化、首车检出与误报、后车抢跑。基准使用配置当时的开关状态。已关的项目会跳过。

```bash
python -u main.py --config configs/config_changchun_queue_eval.yaml --csv data/changchun_signals_with_first_car.csv --ablate
```

只测两项可以这样运行。

```bash
python -u main.py --config configs/config_changchun_queue_eval.yaml --csv data/changchun_signals_with_first_car.csv --ablate lane_routes --ablate follower_delay
```

当前配置的直接前车限距是 20 米，距离邻接尺度也是 20 米。这些边的原始权重至少为约 0.368，超过图注意力使用的 0.25 阈值。因此，`front_vehicle_edge`（图中的直接前车边）提高了邻接权重，但并未改变图注意力实际使用的边。这次对照的指标完全一致，后车反应约束有独立作用。

### 历史坐标加噪评测

```bash
python -u main.py --config configs/config_changchun_queue_eval.yaml --csv data/changchun_signals_with_first_car.csv --noise-std-m 0.01
```

`--noise-std-m`（每轴坐标噪声标准差，单位为米）设为 `0.01` 时，程序用同一批测试窗口先评测原始输入，再评测历史坐标加入标准差为 1 厘米的零均值高斯噪声后的输入。噪声使用 `seed`（全局随机种子）初始化独立的随机序列，只作用于有效的历史横纵坐标。程序会重算运动特征和车辆邻接，使用原始轨迹评定未来位置和起步真值。两次结果会分别显示 ADE（平均位移误差）、FDE（最终位移误差）和起步统计。省略 `--noise-std-m`（每轴坐标噪声标准差，单位为米）时只运行原始评测。

## 轨迹可视化

在模型目录里，用运行模型的 Python 环境安装绘图库。首次出图需要场景缓存。若缓存还没生成，将 `generate_data`（重建场景缓存开关）设为 `true`，运行一次 `python -u main.py --config configs/config_changchun_queue_eval.yaml`。默认评测配置会生成缓存，再加载现有权重评测。此前若用 `--csv`（本次运行使用的 CSV 路径）评测，程序会跳过缓存写入。

```bash
python -m pip install matplotlib
python tools/visualize_sind_trajectories.py \
  --config configs/config_changchun_queue_eval.yaml \
  --checkpoint Pickled/ChangchunFirstCar/best_motion.pth \
  --split Test \
  --sample-index 3 \
  --max-agents 8 \
  --selection moving \
  --output outputs/sind_test_3.png
```

`--sample-index`（样本索引）从 0 开始。用 `--selection node`（按场景节点顺序选车）优先显示节点编号较小的车辆，用 `--selection moving`（按真实未来位移选车）优先显示真实未来位移较大的车辆。图中显示历史轨迹、真实未来轨迹和预测未来轨迹，坐标单位均为米。控制台会打印所画节点的车辆编号和各自误差。未来终点缺测时，FDE（最终位移误差）显示为 N/A。

添加 `--panorama`（路口全景模式）时，图片会以配置中的车道路线参考线确定全景范围，绘出所有有历史观测车辆的历史轨迹和预测轨迹，再用颜色突出当前选中的车辆。全景图中的路线是路径参考线，不是车道边界。可以将 `--max-agents`（突出显示车辆数）设小一些，让全路口车辆作为背景、重点车辆保持醒目。例如：

```bash
python tools/visualize_sind_trajectories.py \
  --config configs/config_changchun_queue_eval.yaml \
  --checkpoint Pickled/ChangchunFirstCar/best_motion.pth \
  --split Test \
  --sample-index 3 \
  --max-agents 3 \
  --selection node \
  --panorama \
  --output outputs/sind_test_3_panorama.png
```

`--checkpoint`（主权重路径）指向首车模型。脚本按配置加载第二份常规轨迹权重及车道参考路径，使用与正式评测相同的信号时钟和推理开关。`cache_dir`（场景缓存目录）指向对应的场景，且配置所指定的 CSV 仍用于读取信号状态。

批量导出时，你可以沿用逐个样本的循环，也可使用 `--all-samples`（导出整个数据划分），同一进程会加载一次模型和数据。将 `--output`（输出位置）设为目录，脚本按实际样本数生成 `sample_0.png`、`sample_1.png` 等文件。

```bash
python tools/visualize_sind_trajectories.py \
  --config configs/config_changchun_queue_eval.yaml \
  --checkpoint Pickled/ChangchunFirstCar/best_motion.pth \
  --split Test \
  --all-samples \
  --max-agents 8 \
  --selection moving \
  --output outputs/sind_test_moving
```

## 独立预测

```bash
python -u predict.py --input history.npz --output predictions.npz
```

输入包含 `raw_history`（原始历史输入）和 `valid_mask`（历史观测掩码）。历史输入的形状是 30 帧 × 对象数 × 10，列顺序为米制横纵坐标、区域、两列零值占位、灯 1、灯 2、对象类别、车道、首车。最多 64 个对象，每个对象在整段输入中使用固定槽位，输出沿用输入的对象顺序。灯值 0 表示绿灯，−1 表示黄灯，正值表示红灯。

可提供 `green_phase_age_s`（两组灯已持续绿灯的秒数）和 `red_release_earliest_s`（两组红灯预计最早转绿还需的秒数），均按灯 1、灯 2 的顺序填写。每组缺少有效观测时填 −1。红灯输入可来自实时信号或根据过去灯色估计，填写已留出安全余量的秒数。只有轨迹历史时可省略这两个字段。输出包括 `predicted_xy_m`（未来米制坐标）、`agent_valid`（可预测对象掩码）和 `future_offset_s`（相对历史末帧的未来秒数）。

## 已验证结果

使用相同权重对比两轮首车推理修正。在长春单条记录的 240 个常规测试窗口中，首车误报依次从 27 个降到 5 个、3 个。真实起步检出从 40/43 变为 31/43，第二轮保持 31/43。1,299 个可核对的前后车窗口中，预测后车早于或同时于前车起步为 0 个。

在同一测试时段，按原始信号表的转绿时刻取样，逐帧回放转绿后 12 秒内的预测。以原始米制轨迹连续两个采样步达到 0.8 米/秒确认起步。若模型在未来 3 秒内预测首车起步，而原始轨迹在这 3 秒内仍未起步，则记为一次误报。两轮首车修正后，误报依次从 305/555 降到 151/555、146/555，真实起步检出从 426/464 变为 374/464、373/464。按车辆和放行事件合并，出现过误报的组合从 15/17 降到 8/17，第二轮仍为 8/17。至少正确检出一次的组合均为 16/17。这些结果来自同一条长春录像。

在保留相同两份权重的情况下，加入车道路径修正后，240 个常规测试窗口的 ADE（平均位移误差）从 0.5126 米变为 0.5127 米，FDE（最终位移误差）从 1.3284 米降至 1.3209 米。按完整轨迹确认转向的路口样本中，右转 FDE（最终位移误差）从 2.9122 米降至 2.7149 米，左转从 2.6481 米变为 2.6620 米。常规测试仍检出 31/43 次首车真实起步，误报 3 次，后车抢跑 0/1299。
