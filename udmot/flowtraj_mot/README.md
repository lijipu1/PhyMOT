# FlowTraj-MOT Phase 2 / Stage 1

实现遵循 `docs/FlowTraj_MOT_Architecture_Spec.md` 及 Antigravity 的 Phase 1.5 精修和 Phase 2 指令。源码、配置、测试和验收记录均在本目录；没有修改原生 MOTIP、历史实验或输入权重。验收全程 CPU，没有启动正式训练、后台任务或批量长评测。

## 文件与实现

| 文件 | 作用 |
|---|---|
| `__init__.py` | 导出配置、模型、在线 tracker |
| `config.py` | 不可变 dataclass、YAML 覆盖及参数校验；默认 `cfm_weight=0.25`、`deg_calib_weight=0.2`、`grad_clip_norm=1.0` |
| `degradation_probe.py` | 亮度、对比度、Sobel 能量与暗区指示；三层深度可分离卷积；中性 alpha bias 0 |
| `clfr.py` | 四尺度条件速度场、Heun 积分、零初始化、软限幅；CFM 速度残差按 detached 目标 RMS 归一化；L2/off 对照 |
| `ssm_predictor.py` | 选择性 SSM、恒速基线、零初始化框残差、O(1) 正速率漏帧方差膨胀、清晰原型更新 |
| `tp_sft.py` | valid ratios、截断高斯、重叠归一化、轨迹年龄与置信度、退化门控及零初始化残差 |
| `pc_dev.py` | 反事实双证据、新生跨帧相干、严格非负 ID 几何门控及可行方向反向传播；单路/off 对照 |
| `losses.py` | 原生检测与 ID 损失、CFM、物理退化校准、运动 NLL、显式幽灵监督；最多四轮候选校准 |
| `model.py` | 原生 MOTIP 包装、干净主干检查、严格原生权重加载、训练专用冻结 HQ Teacher、300 个标准查询 |
| `tracker.py` | 原生 object-max / id-max / Hungarian，FIFO/LRU ID 队列、29 帧历史和同步 SSM 淘汰；固定阈值 |
| `data_paired.py` | 双源联合数据集、真实帧间隔、同步多尺度几何变换、原生线性辐射衰减、步级确定性配对 |
| `train_pilot.py` | ft_ctrl 学习率分组、全局梯度裁剪、明确更新预算、稳定采样顺序、模型/优化器/RNG 断点恢复 |
| `eval_pilot.py` | 单序列小帧验收、序列集导出、原生/FlowTraj checkpoint 加载；推理不构建 HQ Teacher |
| `compat.py` | 实例级 CPU attention 适配，调用原生 `ms_deform_attn_core_pytorch`；CUDA 保留原生路径 |
| `native.py`、`native_carla.yaml` | 使用真实原生类离线构建完整 MOTIP，支持标准配置继承，默认 CARLA 四类别 |
| `sequence.py` | 训练历史打包和运行时原生矩阵打包，保持轨迹列顺序和缺观测标签 |
| `stage1_runner.py` | 七个标准分支，活跃参数分组、warmup/cosine、TBPTT、预检/训练/评测、续训和配对 bootstrap |
| `tests/conftest.py`、`tests/test_flowtraj_mot.py` | CPU 隔离、原六类验收、27 种模式组合、Phase 1.5 数学测试及 Phase 2 对齐/配对/训练/评测验收 |

## 精修的具体语义

几何系数使用 `NonNegZeroInitSoftplus`。前向是零中心 softplus 后截断到非负值，初始化精确为零。反向仅在未截断区域或上游梯度为负时通过 `sigmoid(x)`。因此关闭的门仍能沿增大 beta 的方向学习，距离惩罚不会反向奖励远处轨迹。它是指定的自定义反向规则，不是普通 clamp 的解析导数。

退化校准目标由 LQ/HQ 投影特征的 detached 余弦差构成，按有效像素监督空间图，再按四尺度有效区域均值监督 alpha。真实 HQ 额外参与 alpha 排序与零锚定；`anchor_is_hq=False` 的 I10 回退样本仅保留特征漂移监督，不运行 HQ alpha 分支。兼容旧 clip 时，缺失该字段按真实 HQ 处理，自定义数据加载器应明确提供此标记。

SSM 的基础方差及正膨胀率都从无漏帧输入计算，漏帧嵌入继续影响位置和隐状态演化。初始膨胀率为 0.15。工作量不随 miss_count 增长。规定的上限 `logstd=-0.7` 意味着到达上限后保持不变；严格递增只适用于未饱和区间。连续全命中时膨胀率乘以零，故训练另外使用从 t-1 预测 t+1 的两帧缺观测监督，与普通下一帧 NLL 取均值，让新头能从真实轨迹学习。它只使用过去状态作为输入，未来 GT 仅用作训练目标。

候选校准最多四轮。前三轮补入新匹配正样本，若仍未收敛，最后一轮校准全部原生查询，确保保留所有最终匹配正样本，同时限制匹配次数。没有增加检测查询。

训练使用原生 SetCriterion 的 matcher、`loss_labels`、`loss_boxes` 和原生 IDCriterion，避免原生 criterion 引入旧训练入口。入口为单进程训练。`train_pilot.py` 保留短程固定学习率验收；正式 Stage 1 入口 `stage1_runner.py` 使用 warmup 和 cosine 调度，不使用 DDP。

## 验收复现

在仓库根目录设置环境。测试读取真实 `lin1.pth` 和 `benchmark/data/v1`，不下载模型，也不缩减网络层数。

```bash
export PYTHONPATH=udmot/MOTIP/models/ops:udmot/MOTIP:.
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=''
export PYTEST_ADDOPTS='-o cache_dir=udmot/flowtraj_mot/artifacts/pytest_cache'
/home/abc/Mjm/miniconda3/envs/unirestore/bin/python -m pytest -v udmot/flowtraj_mot/tests/test_flowtraj_mot.py
```

逐参数指标见 `artifacts/acceptance_metrics.json`，完整 pytest 输出见 `artifacts/pytest.log`。JSON 同时保留裁剪前与裁剪后的模块梯度，避免把裁剪后的数值误认为原始梯度已经相等。

## 有界训练与断点恢复

默认 `lr=1e-5`、`lr_new_scale=10`，对应 ft_ctrl。保留 native 配置中的 backbone / linear projection / dictionary 倍率。默认情况下只允许 1..10 步；显式 `--max-steps` 可以指定下一阶段的总更新预算，包括已恢复的更新次数。

```bash
/home/abc/Mjm/miniconda3/envs/unirestore/bin/python -m udmot.flowtraj_mot.train_pilot \
  --checkpoint udmot/ckpt_links/lin1.pth --max-steps 2 --frames 4 \
  --height 64 --width 96 --lr 1e-5 --lr-new-scale 10 --seed 7 \
  --save-every 1 --out udmot/flowtraj_mot/artifacts/pilot_seed7

# 恢复到总预算 4 步，即再做 2 步；配置、数据协议、学习率和 seed 必须一致。
/home/abc/Mjm/miniconda3/envs/unirestore/bin/python -m udmot.flowtraj_mot.train_pilot \
  --resume udmot/flowtraj_mot/artifacts/pilot_seed7/checkpoint.pth \
  --max-steps 4 --frames 4 --height 64 --width 96 --seed 7 \
  --save-every 1 --out udmot/flowtraj_mot/artifacts/pilot_seed7
```

保存采用临时文件后原子替换，包含冻结 Teacher、AdamW 状态、global_step、配置、数据协议和 Python/NumPy/Torch RNG。CPU 路径不读取 CUDA RNG。步数决定数据抽样位置，独立采样 RNG 避免不同消融的随机消耗改变样本顺序。重启恢复验证使用真实 AdamW 更新，参数和损失最大误差为零。

对照实验应使用相同起点、数据范围、帧数、总步数及 seed 列表，分别通过 `--flow-config` 控制消融。没有自动创建或启动双种子实验。

## 推理输出与评估器对接

单序列模式保留默认 4 帧验收。未指定固定尺寸时，单序列和序列集均使用与原生 SeqDataset 相同的 torchvision v2 管线。小帧 CPU 验收应显式指定尺寸。

```bash
/home/abc/Mjm/miniconda3/envs/unirestore/bin/python -m udmot.flowtraj_mot.eval_pilot \
  --checkpoint udmot/ckpt_links/lin1.pth \
  --images benchmark/data/v1/carla_all_views/train/A1_road_17__scene_01__Fog_Custom_10 \
  --frames 4 --height 256 --width 448 --out udmot/flowtraj_mot/artifacts/single_eval
```

序列集模式从两套 CARLA 源的 `<source>/annotations/<split>.json` 中只读取 `images` 元数据，不使用目标标注或 HQ 路径。默认按短边 800、长边上限 1440 等比缩放，显式 `--height/--width` 可覆盖。缺省 `--max-frames` 表示完整序列；指定它则限制每个序列的帧数，是否完整会记录到 `inference_manifest.json`。

```bash
/home/abc/Mjm/miniconda3/envs/unirestore/bin/python -m udmot.flowtraj_mot.eval_pilot \
  --checkpoint udmot/ckpt_links/lin1.pth \
  --dataset-root /path/to/tiny_dataset --split val --max-frames 2 \
  --height 256 --width 448 --out udmot/flowtraj_mot/artifacts/dataset_eval
```

输出结构是 `<out>/result/tracking/<source>/<sequence>.json`，可直接交给原有入口：

```bash
/home/abc/Mjm/miniconda3/envs/unirestore/bin/python udmot/eval_track.py \
  --result-root udmot/flowtraj_mot/artifacts/dataset_eval/result \
  --data-root /path/to/tiny_dataset --split val \
  --out-dir udmot/flowtraj_mot/artifacts/dataset_metrics
```

这里的 `eval_track.py --result-root` 不要求外部综合评测的 metadata 文件，但要求两套源目录及精确的序列文件集合。截断推理未处理的后续帧会被原评估器视为无预测，不能当作完整序列成绩。测试只处理一个真实序列的两帧，生成七条非空记录，并通过实际 `_prediction_frames()` 解析。没有运行完整数据集评测。

训练后的 FlowTraj checkpoint 使用 `--flow-checkpoint --checkpoint <checkpoint.pth>`；原生权重推理可传 `--flow-config` 做相同模式对照。模型从原生加载仍支持完整 719 项权重；Phase 1.5 新增的 miss-rate 参数意味着旧 FlowTraj 训练断点不能作为严格续训断点。

## 验证边界

本次验证完整 ResNet50、6 层 encoder、6 层 decoder、6 层 ID decoder、300 查询与四尺度。两步更新的图像为 64×96，端到端跟踪为 256×448。小步校准信号和非零梯度不代表已经学会 I70/I90 外推；尚未运行正式跟踪效果或 GPU 性能评测。CPU 路径复用现有安装中可导入的 deformable attention 包，完全未安装扩展二进制的环境未在本次验收范围内。

## Phase 1.5 历史 CPU 实测（保留对照）

- 指定 pytest 命令：39 passed，2 个上游警告，58.75 秒。
- 真实 lin1 权重首帧及活跃轨迹帧：logits / boxes / ID logits 最大误差均为 0。
- 真实四帧两步 AdamW：13.11 秒；Teacher 最大参数变化为 0。
- 物理校准平均损失：第一步 0.414134，第二步 0.406993；全部 24 个 probe 参数张量在第二步有非零梯度和更新。
- 完整模式第二步共 159 个参与参数张量均有有限非零梯度与更新，含新增 miss-rate head。
- 几何门零初始化输出精确为 0；指定负上游梯度下 beta 权重梯度精确为 [-1, -0.5]，反向拉负方向被截断。
- miss=0/1/5/25/1000000 时 selective delta 层均调用两次，每次输入大小相同，验证工作量不随 miss 增长。
- 两帧、单序列的 dataset CLI 生成 7 条记录，通过原评估器 JSON 解析。

| 模块 | 第二步原始梯度 L2 | 第二步裁剪后 L2 | 两步参数变化 L2 |
|---|---:|---:|---:|
| degradation_probe | 0.412021 | 0.002026 | 0.015956 |
| clfr | 19.284465 | 0.094829 | 0.116199 |
| ssm_predictor | 1.567588 | 0.007708 | 0.011044 |
| tp_sft | 3.379743 | 0.016620 | 0.101953 |
| pc_dev | 1.163892 | 0.005723 | 0.009088 |

CLFR 原始梯度从 Phase 1 记录的 58.93 降到 19.28，裁剪后为 0.09483。全模型裁剪后范数为 1.00000022（浮点累计误差范围内）。这是整体精修和成熟微调协议下的实测对比，不能单独归因于 CFM 权重变化；也不表示各模块的相对梯度已经相等。

## Phase 2 的公平实验协议

`ARMS` 固定为 `ctrl`、`full`、`only_clfr`、`clfr_tpsft`、`ablate_l2_distill`、`ablate_const_gate`、`ablate_concat_score`。所有分支从同一原生 checkpoint 开始。`ctrl` 只运行原生检测和 ID 损失，不调用 probe、Teacher 或附加训练损失。优化器仅包含可训练的原生参数，关闭的新模块不会因 weight decay 漂移。其余分支排除未启用参数；恒定门控分支还排除学习式空间 gate 和 SSM 动态头，仅保留实际参与恒速更新的 update_gate。单路打分分支只优化 PC-DEV 的 concat_head。

默认 AdamW 为 base_lr=1e-5、weight_decay=5e-4。原生 backbone.0 用 0.1 倍，reference_points / sampling_offsets 用 0.05 倍，其余原生参数用 1 倍，新模块用 lr_new_scale=10 倍。前 10% 更新线性 warmup，之后 cosine 衰减，最后一步为峰值的 0.1。每次更新前累积各分段梯度，再进行全模型 L2=1 的裁剪和一次 AdamW 更新。

联合数据集按两套 CARLA 源的合法起点拼接，因此按合法 clip 数量抽样，不额外做源间重加权。默认 12 帧、frame_interval=2，跨越 23 帧时序。整段共享短边采样（480/512/544/576/608/640，长边不超过 1088）、可选裁剪和水平翻转。衰减直接调用原生 `udm.attenuate`，参数为 prob=.5、gamma_min=.25、dark_prob=.3、beta_min=.002、linear=True、noise_max=1、group=clip_length，仅作用于归一化前的 LQ。

`get_deterministic_clip(dataset, seed, step)` 使用稳定哈希产生独立的 Python 和 Torch 随机流，不读取或修改模型的全局随机状态。序列、起点、帧索引、几何参数和衰减噪声在各分支之间逐像素一致。幽灵和模型前向另有独立的步级随机流。恢复训练使用原来的绝对 step，因此配对和学习率进度不会重置。

`forward_chunked` 默认每 4 帧反传一次，按该段帧数 / 整段帧数加权。每段结束只切断梯度，SSM 状态值、已观测的 ID 历史、上一帧纯观测 encoder 特征完整传到下一段。跨段值连续，跨段梯度按 TBPTT 定义截断；它不会等同于整段反传的梯度。`backward=False` 支持调用方统一反传，跨段仍保留截断语义。

在线默认协议为 object-max，三种分配函数保留原生排序、冲突和阈值语义。ID 队列每帧把已匹配槽位移到末尾，新生目标从队首取槽位，必要时回收未匹配历史槽位，超过词表容量则截断。历史先保留 28 帧再追加当前帧，最多 29 帧输入历史加 1 帧当前观测。缺观测列保留自身 ID 和 True mask，全窗口失活时同步淘汰 SSM 状态。原生 id-max 辅助函数不支持空候选，在线入口在空帧时跳过关联。

## Stage 1 入口

以下 GPU 命令供架构师交付后执行，本次没有运行。GPU 2 通过 CUDA_VISIBLE_DEVICES 映射为进程内 cuda:0。CPU 小步验收用 `--device cpu --height 64 --width 96`，并限制步数及评测数据范围。

```bash
# 零步评测，默认 dev64 和 scene32，800/1440 原生等比预处理。
CUDA_VISIBLE_DEVICES=2 /home/abc/Mjm/miniconda3/envs/unirestore/bin/python -m udmot.flowtraj_mot.stage1_runner zero-eval \
  --checkpoint udmot/ckpt_links/lin1.pth --device cuda:0 \
  --out-dir udmot/flowtraj_mot/artifacts/zero_eval

# 5 步预检，默认每段 2 帧，12 帧分为六段；只保存 JSON，不保存权重。
CUDA_VISIBLE_DEVICES=2 /home/abc/Mjm/miniconda3/envs/unirestore/bin/python -m udmot.flowtraj_mot.stage1_runner preflight \
  --arm full --seed 7 --steps 5 --device cuda:0 \
  --out-dir udmot/flowtraj_mot/artifacts/preflight_full_s7

# 同预算对照，训练完成后自动评测两个默认数据集。
CUDA_VISIBLE_DEVICES=2 /home/abc/Mjm/miniconda3/envs/unirestore/bin/python -m udmot.flowtraj_mot.stage1_runner run \
  --arm ctrl --seed 7 --steps 300 --device cuda:0 \
  --out-dir udmot/flowtraj_mot/artifacts/ctrl_s7

# 完整模型，读取上述同种子对照，自动产生逐序列差值和场景 bootstrap CI。
CUDA_VISIBLE_DEVICES=2 /home/abc/Mjm/miniconda3/envs/unirestore/bin/python -m udmot.flowtraj_mot.stage1_runner run \
  --arm full --seed 7 --steps 300 --device cuda:0 \
  --out-dir udmot/flowtraj_mot/artifacts/full_s7 \
  --ref-eval-dirs dev64=udmot/flowtraj_mot/artifacts/ctrl_s7/dev64 scene32=udmot/flowtraj_mot/artifacts/ctrl_s7/scene32
```

第二个种子通过相同命令改 `--seed` 和输出目录执行。不要在同一输出目录混用分支或种子。训练集默认 `udmot/data/ces_v4_balanced112`，可以用 `--train-root` 切换；评测集用 `--eval-roots 名称=路径 ...` 覆盖，参考结果按同名映射。未指定 `--max-frames` 时评测完整序列；截断结果标记 complete=false，禁止用于自动配对比较。

`run --resume <out>/latest_resume.pth` 从最后一个完整优化器更新续跑，保持原有 `--steps` 总预算、arm、seed 和数据协议。默认每 50 步原子覆盖一个 latest_resume.pth。成功保存 final_model.pth 后删除 optimizer 断点；最终权重不包含 Teacher 或 AdamW 状态，可用 `eval_pilot --flow-checkpoint` 或 `stage1_runner zero-eval` 加载。训练报告每步落盘，最近一次保存前的未持久化更新可由 step 确定性采样重算。

输出包括 preflight_report.json 或 training_report.json、最终 final_model.pth、每个评测集下的 result/tracking/<source>/<sequence>.json、标准 summary.json、report_combined.json，以及汇总的 experiment_summary.json。有参考结果时另存 paired_comparison.json。评测直接调用现有 `eval_track.summarize` 和 `compare_track.compare`，没有另写指标算法。极小测试中缺失的天气/强度分组以 JSON null 表示，真实覆盖组沿用原生数值。

本轮验收在 CPU 上覆盖真实 lin1 的 6 帧逐帧对齐、双源真实 24 帧切片、12 帧配对、ctrl/full 各两步训练、分段梯度、七分支参数分组、原生指标汇总及恢复后权重完全一致。GPU 显存、800/1440 下的速度和最终 HOTA 收益仍需 Stage 1 实验测量。

## Phase 2 最终 CPU 实测

- 指定完整 pytest：56 passed，4 warnings，199.68 秒。两个警告来自原生代码，另外两个来自极小数据集缺失天气/强度组时的原生均值计算。有效组指标正常，缺失组保存为 null。
- 真实 lin1 连续 6 帧，每帧目标数为 3/4/4/4/4/4；ID、类别、score、bbox 和原生历史矩阵完全相同，最大误差 0。
- 跨模型实例的同一步配对误差 0，HQ 衰减污染误差 0。12 帧、间隔 2，真实时序跨度 23 帧。
- ctrl / full 各两步、每步 12 帧、chunk_size=4，CPU 耗时分别为 21.05 / 38.95 秒；full 共生成 33 条有效幽灵监督。
- ctrl 新模块梯度与参数变化全部为 0；full 五个模块均有有限非零梯度和更新，Teacher 参数保持不变。
- 分段与整段前向损失均为 25.895679473876953；单段反传的 loss_scale=.5 梯度检查通过，跨段状态已脱离计算图。
- 真实 AdamW 中断恢复后损失及完整模型 SHA256 完全相同；最终权重约 237 MiB，不含 Teacher 或 optimizer。测试权重已清理。
- 两套源各一条两帧序列已调用真实 summarize 和 compare，重复结果的配对差值及 CI 均为 0。

下表为 Stage 1 full 第二步模块梯度及两步累计参数变化，不与旧四帧实验作因果对比。

| 模块 | 原始梯度 L2 | 裁剪后 L2 | 两步参数变化 L2 |
|---|---:|---:|---:|
| degradation_probe | 0.411607 | 0.003669 | 0.008513 |
| clfr | 13.375096 | 0.119218 | 0.054679 |
| ssm_predictor | 4.281561 | 0.038163 | 0.004391 |
| tp_sft | 4.290531 | 0.038243 | 0.053543 |
| pc_dev | 1.457253 | 0.012989 | 0.003102 |

完整记录位于 `artifacts/acceptance_metrics.json` 和 `artifacts/pytest.log`。两份独立预检报告位于 `artifacts/stage1_cpu/{ctrl,full}/preflight_report.json`。

## PNG I/O 加速

推理默认 `--io-workers 4`，最多预取 8 帧，PNG 解码和确定性 transform 在线程池中执行，跟踪仍严格按帧序执行。`--io-workers 1` 为同步参考路径。序列集默认复用已有且能解析为 list 的 JSON，只清理结果目录里的 `*.tmp`；有效结果文件不重写。复用目录应保持相同 checkpoint、尺寸和帧数设置，需重算时显式指定 `--no-resume-existing`。

训练使用单工作线程只预取下一步 clip，所有几何和衰减随机数均为局部、步级独立随机流。默认 `--chunk-size 2 --cpu-threads 4`；`--io-workers` 控制评测预解码，训练 Step 预取线程数固定为 1。直接调用 PairedGeometry 时可显式传 seed/step，缺省为 0/0，也不再读取全局 RNG。

快速 CPU 验收：`pytest -v udmot/flowtraj_mot/tests/test_flowtraj_mot.py -k 'test_21_io or test_22_io'`，2 passed / 56 deselected，10.52 秒。真实 lin1 的多线程跟踪输出误差 0，异步 clip 的 LQ/HQ/targets 误差 0，全局 Python/Torch RNG 不变。记录见 `artifacts/pytest_io.log` 和 `artifacts/acceptance_io_metrics.json`；本轮没有运行 GPU 或重新运行完整训练验收，也未访问 stage1_runs/zero_lin1。
