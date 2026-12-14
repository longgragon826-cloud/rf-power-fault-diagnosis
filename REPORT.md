# 射频电源与功率器件故障诊断实验报告

> **项目根目录**：`D:\AI_Workspace\projects\power-fault-diagnosis`  
> **复现环境**：Python 3.11.18（Windows 10/11）、pandas 3.1.2、scikit-learn 1.9.1、imbalanced-learn 0.14.2、xgboost 3.2.0、catboost 1.2.10、shap 0.51.0、scipy 1.17.1、xlrd 2.0.2，全局随机种子 `seed = 42`（集中配置于 [config.yaml](config.yaml)）。  
> **数据性质声明**：任务一所用 AI4I 2020 为公开工业设备维护半合成/仿真数据集（UCI Dataset ID 601，CC BY 4.0），并非真实射频电源台架实测数据；任务二所用 NASA PCoE 数据为实测半导体器件 SMU 表征曲线与热过应力加速老化记录。

---

## 一、数据概况与清洗决策

### 1.1 任务一数据：AI4I 2020 工业设备维护数据集

- **原始规模与分布**（由 [load_ai4i.py](src/data/load_ai4i.py) 审计并写入 [metrics.json](results/metrics.json)）：
  - 形状：`10,000` 行 × `14` 列；重复行：`0`；原始缺失值：`0`。
  - 型号等级 `Type`：`L = 6,000`、`M = 2,997`、`H = 1,003`。
  - 二分类正例（`Machine failure = 1`）：**`339` 条（`3.39%`）**，属于极度不平衡分类任务。
  - 五类故障模式原始计数：`HDF = 115`、`OSF = 98`、`PWF = 95`、`TWF = 46`、`RNF = 19`（合计 `373 > 339`）。
- **物理量单位与异常值核查**：
  - 气温 `[295.3, 304.5] K`、工艺温度 `[305.7, 313.8] K`、转速 `[1168, 2886] rpm`、扭矩 `[3.8, 76.6] Nm`、磨损 `[0, 253] min`。
  - 经规则校验：转速 ≤ 0 (`0` 条)、扭矩 ≤ 0 (`0` 条)、磨损 < 0 (`0` 条)、工艺温度 ≤ 气温 (`0` 条)，全部物理合理。
- **防泄露字段剔除**：
  - 建模前显式删除流水号列 `UDI` 与 `Product ID`，防止顺序/批次泄露。
- **多标签冲突裁决与异常标注规则（人工复核规则）**：
  - 实测存在 **`24` 行多故障位同时为 `1` 的冲突记录**：`OSF+PWF` (`11`)、`HDF+OSF` (`6`)、`HDF+PWF` (`3`)、`OSF+TWF` (`2`)、`TWF+RNF` (`1`)、`OSF+PWF+TWF` (`1`)。
  - 按工程严重度与物理可测性设定显式优先级裁决规则：**`HDF (1) > OSF (2) > PWF (3) > TWF (4) > RNF (5)`**，正常样本记为 `0`，合并生成单标签 `fault_code`（分布：`0: 9652, 1: 115, 2: 92, 3: 80, 4: 43, 5: 18`）。
  - 同时发现并记录 AI4I 原始数据的两个固有标签不一致现象：`18` 条记录满足 `Machine failure = 0` 但 `RNF = 1`；`9` 条记录满足 `Machine failure = 1` 但 5 个子故障位全为 `0`。在多分类评估中同时汇报 **全 6 类 Macro-F1** 与 **剔除纯随机 `RNF` 后的 5 类确定性故障 Macro-F1 (`det5`)**。
- **MCAR 缺失注入与补全对照**：
  - 因原始数据零缺失，按 `seed = 42` 对 `Tool wear [min]`、`Torque [Nm]`、`Process temperature [K]` 三列各自独立注入 **3% MCAR 缺失**（每列 `300` 个 NaN，共 `879` 行存在至少 1 个缺失，占 `8.79%`）。

### 1.2 任务二数据：NASA PCoE 功率器件加速老化数据集

- **数据覆盖**（由 [load_igbt.py](src/data/load_igbt.py) 解析校验）：
  - 共解析 **`45` 个器件 × `3` 条曲线 = `135` 个 CSV 文件**，严格校验每个文件均为 `200` 行、`2` 列（`V, I`）、无 NaN、无静默跳过：
    - 新品 IGBT（`IGBT-IRG4BC30K`）：`20` 个（正则提取 `part_id` 兼容 `1A~1L`、`8J~8L`、`11~19`），`is_aged = 0`；
    - 新品 MOSFET（`MOSFET-IRF520Npbf`）：`20` 个（`Part 1~20`），`is_aged = 0`；
    - 老化后表征器件（`SMU Parameter Characterization`）：`5` 个（`Part 1~5`，元数据 `.txt` 明确记录为 `F520` MOSFET，采集日期 `2008-12-18`），`is_aged = 1`。
- **老化日志核对**（`Device Aging log.xls`）：
  - 包含 `Device 2`（32×12）、`Device 3`（28×14）、`Device 4`（29×6）、`Device 5`（18×6）4 个工作表，记录了热过应力老化过程中真实的失效现象（电流卡滞、温升迟钝、器件闩锁 latchup 及彻底无法取流）。

### 1.3 任务三数据：三电平 NPC 逆变器跨负载特征表

- 路径：`data/npc_inverter/final_dataset.csv`（由 [load_npc.py](file:///D:/AI_Workspace/projects/power-fault-diagnosis/src/data/load_npc.py) 审计清洗）：
  - 原始形状 `288 × 12`（与公开文档标注 `255` 条差 `33` 条），无缺失值，包含 **`9` 条完全重复的正常记录（`FaultType = 0`）**；去重后保留 **`279` 行**防泄露。
  - 涵盖 **`13` 档负载**（`Load_pct ∈ {10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100, 110}%`）、**`8` 类故障码**（`0:37, 2:39, 3:37, 4:39, 5:31, 6:24, 7:39, 8:33`）与 **4 级严重度**（`0:37, 1:86, 2:80, 3:76`）。
  - **结构约束核验**：全部 `37` 条 `FaultType = 0` 样本严格对应 `Severity = 0`，全部 `242` 条故障样本严格对应 `Severity ∈ {1, 2, 3}`；另核查发现在极端重载区（`90%–110%`, `n=49`）中 `FaultType = 6` 样本数为 `0`，故外推评测统一按测试集实际存在类别计算 Macro-F1。

### 1.4 任务五数据：NASA 功率器件全生命周期 `.mat` 加速老化波形

- 由自研流式低内存 MAT-v5 解析器 [load_aging_mat.py](file:///D:/AI_Workspace/projects/power-fault-diagnosis/src/data/load_aging_mat.py)（2 MB 限流解压缓冲，峰值内存 < 30 MB，直接跳过 `frequencyDomain` 大数组）解包全部 `12` 个 `.mat` 文件，抽取并拼接 **5 颗完整方波加速老化器件**，共 **`1,106` 个高频瞬态开关周期** 与 **`110,124` 条有效稳态热电记录**，落盘至 [aging_trajectories.csv](file:///D:/AI_Workspace/projects/power-fault-diagnosis/results/aging_trajectories.csv)：
  - **同批次阶梯增压老化组（2008-12，`Device 2–5`）**：`Device_2`（`175` 周期 / 17,411 稳态点）、`Device_3`（`152` 周期 / 15,074 点）、`Device_4`（`255` 周期 / 25,377 点）、`Device_5`（`106` 周期 / 10,510 点），多段 `.mat` 严格按 `timeEpoch` 升序拼接，并识别出 `Device* -> Device*b` 间的停机冷却复位阶段。
  - **恒定母线电压 IGBT 基准组（2008-04，`IGBT_A17`）**：`april22nd-23rdIgbtIRCG40BC30kd-A17.mat`（87.7 MB 压缩 / 1.37 GB 未压缩），共 **`418` 周期** / `41,752` 稳态点；代码显式兼容了该文件中 NASA 原始字段别名拼写差异（`timeSinceEpoch`、`packageTempurature`、`heatSinkTempurature`）。
  - **特殊文件隔离**：3 个 `Device*check  1.mat`（停机复检 2 周期）与 1 个直流栅压过应力文件 `20080429T135531.mat` 单列隔离，不混入主退化轨迹；`steadyState` 中明显断线热电偶异常值（超出 `[0, 400] °C`）与首尾 `NaN` 均已显式过滤。

---

## 二、方法

### 2.1 任务一：防泄露表格分类与可解释流水线

实现脚本：[train_tabular.py](src/train_tabular.py)、[explain.py](src/explain.py)

1. **验证划分**：统一采用 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。所有标准化（`StandardScaler`）、缺失补全（`SimpleImputer` / `KNNImputer`）、类别编码（`OneHotEncoder` / `OrdinalEncoder`）及过采样（`SMOTE` / `SMOTENC`）均封装在 `Pipeline` / `ImbPipeline` 或单个训练折内部执行 `fit`，严禁在全量数据上预处理后再划分。
2. **五模型 × 三不平衡方案对照**：
   - 模型：`LogisticRegression`（L2 可解释基线）、`GaussianNB`、`SVM_RBF`（`CalibratedClassifierCV(SVC, cv=3)`）、`XGBoost`、`CatBoost`（保留 `Type` 为原生类别特征，配合 `SMOTENC` 省去独热编码）。
   - 不平衡策略：`none`（不处理）、`class_weight`（类别均衡权重 / `sample_weight='balanced'` / `auto_class_weights='Balanced'`）、`smote`（仅在训练折过采样）。
3. **可解释性与阈值优化**：
   - 使用 `shap.TreeExplainer` 对 5 折训练的 `XGBoost` 输出折外验证集 SHAP 值，绘制汇总图并统计全局 Top-5 特征在 5 折各自的 Top-5 中出现的稳定性频次。
   - 在 5 折折外（OOF）预测概率上绘制 PR 曲线，在「漏报 1 台返修电源代价 = 误报代价 5 倍」假设下搜索期望代价最小的工作点阈值。

### 2.2 任务二：V-I 曲线物理特征工程与可分离性检验

实现脚本：[curve_features.py](src/features/curve_features.py)、[analyze_degradation.py](src/analyze_degradation.py)

1. **特征提取（45 器件 × 22 列，含 15 项连续电学特征，0 NaN）**：
   - **转移特性（`Turn On.csv`）**：按数据手册定义在 $I_D = 250\,\mu\text{A}$ 处线性插值求阈值电压 `V_GE_th`，并计算邻域斜率 `V_GE_th_slope`、最大电流 `I_D_max` 与 Savitzky-Golay 平滑残差标准差 `curve_noise_turnon`。
   - **击穿特性（`Breakdown.csv`）**：检测电流跃升超过 $10^{-5}\,\text{A}$ 的击穿电压 `V_BR`（未触发 SMU 限流的 650V IGBT 取扫压上限并记录标志位 `br_compliance_tripped`）、击穿区斜率 `V_BR_slope` 与曲线残差 `curve_noise_breakdown`。
   - **阻断漏电（`LeakageIV.csv`）**：鉴于 IGBT 扫压至 `600 V` 而 MOSFET 扫压上限为 `110–115 V`，为避免跨量程外推导致 NaN 或虚假插值，统一提取全器件共同覆盖压区的 `I_leak_50V`、`I_leak_100V`、`R_off_100V`，以及各器件最高测试电压处的 `V_leak_max`、`I_leak_vmax`、`R_off_vmax`、高电压段对数斜率 `I_leak_slope` 和曲线残差 `curve_noise_leakage`。
2. **分组统计检验**：
   - 采用非参数双侧 **Mann-Whitney U 检验**（不依赖正态假设）与 **Cohen's d 效应量**，分别在 **同型号严谨对照（新品 MOSFET n=20 vs 老化 MOSFET n=5）** 与 **全量对照（全部新品 n=40 vs 老化 n=5）** 两个口径下评估可分离性。

### 2.3 任务三：NPC 逆变器跨负载物理对齐与层级有序严重度评估

实现脚本：[load_npc.py](file:///D:/AI_Workspace/projects/power-fault-diagnosis/src/data/load_npc.py)、[train_npc.py](file:///D:/AI_Workspace/projects/power-fault-diagnosis/src/train_npc.py)

1. **6 项负载无关物理特征（`physics_norm`）**：基于电功率、脉动率与谐波机理构造 `TorqueRipple_ratio`、`SpeedRipple_ratio`、`Current_per_Load`、`MechPower_proxy`、`Harmonic_Current`、`THD_per_Load`，与原始 10 特征合并为 16 维输入。
2. **三组特征/域对齐消融 × 五类小样本模型**：对比 `raw`（10 维标准化）、`physics_norm`（16 维标准化）与 `physics_coral`（在 16 维基础上执行无监督 **CORAL 协方差对齐**，仅用目标负载无标签特征矩阵对齐源域均值与协方差，零目标标签泄露），横评 `ExtraTrees`、`XGBoost`、`CatBoost`、`SVC_RBF`、`MLP`。
3. **两套跨负载验证协议**：① 按 `Load_pct` 分组的 **5 折 `GroupKFold`**（确保测试折均为未见过的新负载档位）；② **极端负载外推**（仅用中间负载 `25%–80%`、`n=182` 训练，分别外推测试极端轻载 `10%–20%`、`n=48` 与极端重载 `90%–110%`、`n=49`）。
4. **层级有序严重度建模**：第一阶段利用物理约束门控（预测 `FaultType = 0` 直接输出 `Severity = 0`）；第二阶段针对故障样本（`Severity ∈ {1, 2, 3}`）在 5 折 `GroupKFold` 下对比三类策略——无序多分类（`ExtraTrees` / `XGBoost`）、**Frank-Hall 有序二分类分解**（拆分为 $P(y \ge 2)$ 与 $P(y \ge 3)$）、**连续回归 + 训练折内层 CV 寻优截断阈值**（`Ridge` / `GradientBoostingRegressor`），重点考核 **有序 MAE** 与 **二次加权 Kappa（QWK）**。

### 2.4 任务四：零老化先验异常检测与产线不确定性量化

实现脚本：[uncertainty_and_anomaly.py](file:///D:/AI_Workspace/projects/power-fault-diagnosis/src/uncertainty_and_anomaly.py)

1. **NASA 零老化先验单类异常检测**：针对老化样本极稀缺（`n=5`）的真实工业痛点，严格剔除 Task 2 查明的 SMU 扫压/限流混杂特征（`I_D_max`、`V_leak_max`、`I_leak_vmax`、`I_leak_slope`、`R_off_vmax`），仅保留 **10 项纯物理本质特征**（并对跨量级漏电/电阻/残差噪声取 `log10`）。在新品 MOSFET 上做 5 折交叉验证（每折仅用 **16 个新品、0 个老化样本** 拟合健康基线，测试剩余 4 新品 + 5 老化 F520；另附 40 全新品基线对照），对比 **稳健马氏距离（MinCovDet，满秩子空间投影）**、**PCA 统计监控（$T^2 + \text{SPE}$）**、**One-Class SVM**、**Isolation Forest** 与 **LOF（`novelty=True`）**。
2. **AI4I 概率校准 + Mondrian 保形分流 + Confident Learning 噪声审计**：沿用 Task 1 最优 `XGBoost (class_weight)` 与同一套 5 折划分，每折内部再按 75%/25% 分层切分 `proper_train` 与 `cal_set`（零泄露）：
   - **概率校准**：对比 `Uncalibrated`、**Platt Scaling (Sigmoid)** 与 **Isotonic Regression** 的 ECE（10 桶）、Brier Score、LogLoss 与 PR-AUC；
   - **Mondrian Split Conformal Prediction**：在校准集上按正常/故障两类分别计算非一致性分位数 $\hat{q}_0(\alpha), \hat{q}_1(\alpha)$，在 $\alpha \in \{0.02, 0.05, 0.10\}$ 下将产线样本分流为「自动放行 `{0}` / 自动拦截 `{1}` / 转人工复检 `{0,1}`」，量化覆盖率与人工复检率权衡；
   - **Confident Learning 审计**：基于 5 折折外校准概率计算自置信度与类别阈值，检验自动检出 AI4I 已知 27 条矛盾记录（9 条 `MF=1` 无子故障位 + 18 条 `MF=0 & RNF=1`）的召回率与提升倍数。

### 2.5 任务五：全生命周期健康指标（HI）与在线滚动 RUL 预测

实现脚本：[load_aging_mat.py](file:///D:/AI_Workspace/projects/power-fault-diagnosis/src/data/load_aging_mat.py)、[aging_features.py](file:///D:/AI_Workspace/projects/power-fault-diagnosis/src/features/aging_features.py)、[analyze_rul.py](file:///D:/AI_Workspace/projects/power-fault-diagnosis/src/analyze_rul.py)

1. **高频开关物理特征抽取**：对每个 100k–125k 点高频开关周期（`dt = 1 ns / 8 ns`）基于 $V_{GE}$ 平台腐蚀分离导通/关断核心区，提取 $V_{CE,\text{peak}}$、$V_{CE,99.9\%}$、饱和压降 $V_{CE,\text{on}}$、电压比归一化压降 `Vce_on_norm_Vsup`、导通电流 $I_{C,\text{on}}$、等效导通电阻 $R_{\text{on}}$、关断沿最大 $dV_{CE}/dt$、高频振铃残差能量与稳态热阻温差 $\Delta T = T_{\text{pkg}} - T_{\text{hs}}$。
2. **PHM 三维特征优选与因果 Miner 损伤 HI**：
   - 将人工调控输入（`V_supply_ss`、`gate_sig_amp`）与真实器件退化特征隔离，按 **单调性（Monotonicity）+ 趋势相关性（Spearman $|\rho|$）+ 可预测性（Prognosability）** 三维均值及 **Mann-Kendall 趋势检验 ($Z, p$)** 排序优选；
   - 针对 `Device 2–5` 两段 `.mat` 之间的停机冷却回落现象，采用**严格因果的 Miner 不可逆疲劳损伤累积**（$\text{HI}(t)=\sum_{\tau \le t}\max(0, \Delta \text{EWMA}(\tau))$，停机冷却不产生虚假“自愈”），对比单物理指标 `Single_Vce_on`、`Fused_PCA1_HI` 与 `Fused_Entropy_HI`；对恒压基准 `IGBT_A17` 采用 NASA PCoE 经典关断峰值压降相对衰减指标 $(V_{CE,\text{peak},0}-V_{CE,\text{peak}}(t))/V_{CE,\text{peak},0}$（在热稳定后 $t_{\text{warm}}=60$ 周期进入稳态退化跟踪）。
3. **留一器件在线滚动 RUL 预测（LODO，严防泄露）**：
   - 在同质 `Device 2–5` 上执行 4 折 **Leave-One-Device-Out（LODO）**，缩放系数、特征权重、先验漂移分布与工程失效阈值 $D_{\text{fail}}$ 仅由 3 颗训练器件拟合；在测试器件运行至寿命 `30% / 50% / 70% / 80%` 时刻仅允许观测截至 $t_k$ 的历史前缀，同台对比：
     1. **线性漂移 Wiener 过程（贝叶斯共轭更新 + 逆高斯首达时间分布 FPT）**；
     2. **非线性加速 Wiener 过程（幂律时间变换 $\Lambda(t)=t^b$）**；
     3. **在线高斯过程回归（GPR：`DotProduct + RBF + WhiteKernel` + 后验蒙特卡洛越阈采样）**；
     4. **滚动线性外推基线**；
   - 另在 418 周期恒压基准 `IGBT_A17` 上开展同口径 4 算法稳态滚动预测与提前预警分析。

---

## 三、实验结果

### 3.1 任务一：基线与五模型 × 三方案 5 折交叉验证结果

**基线参照**（来源：[metrics.json](results/metrics.json)）：
- **基线 A（全预测正常）**：二分类 PR-AUC = **`0.0339`**（正例率），Binary F1 = `0.0000`，6 分类 Macro-F1 = `0.1637 ± 0.0001`。
- **基线 B（单变量规则 `Tool wear > 200`）**：二分类指示器 PR-AUC = `0.0761 ± 0.0047`（连续值 PR-AUC = `0.1309 ± 0.0217`），Binary F1 = `0.2143 ± 0.0097`。

**15 组模型 × 不平衡策略对比表（5 折 `mean ± std`，来源：[cv_compare.csv](results/cv_compare.csv)）**：

| 模型 | 不平衡方案 | Binary PR-AUC | Binary F1 | Binary ROC-AUC | Macro-F1 (全6类) | Macro-F1 (确定性5类) |
|---|---|---:|---:|---:|---:|---:|
| **XGBoost** | **class_weight** | **0.8041 ± 0.0395** | 0.6783 ± 0.0247 | **0.9786 ± 0.0021** | 0.5921 ± 0.0237 | 0.7105 ± 0.0285 |
| **XGBoost** | **smote** | 0.8025 ± 0.0396 | 0.6210 ± 0.0198 | 0.9727 ± 0.0028 | **0.6133 ± 0.0245** | **0.7360 ± 0.0293** |
| CatBoost | none | 0.7987 ± 0.0331 | 0.7109 ± 0.0398 | 0.9770 ± 0.0046 | 0.5498 ± 0.0199 | 0.6598 ± 0.0238 |
| XGBoost | none | 0.7947 ± 0.0284 | **0.7130 ± 0.0675** | 0.9767 ± 0.0032 | 0.5868 ± 0.0203 | 0.7042 ± 0.0243 |
| CatBoost | class_weight | 0.7452 ± 0.0362 | 0.5501 ± 0.0189 | 0.9729 ± 0.0043 | 0.3917 ± 0.0099 | 0.4686 ± 0.0136 |
| CatBoost | smote | 0.7408 ± 0.0325 | 0.5424 ± 0.0290 | 0.9680 ± 0.0040 | 0.5504 ± 0.0142 | 0.6545 ± 0.0187 |
| SVM_RBF | none | 0.7159 ± 0.0366 | 0.0345 ± 0.0279 | 0.9532 ± 0.0141 | 0.1776 ± 0.0070 | 0.2132 ± 0.0084 |
| SVM_RBF | smote | 0.6370 ± 0.0281 | 0.5239 ± 0.0207 | 0.9559 ± 0.0020 | 0.5566 ± 0.0101 | 0.6639 ± 0.0094 |
| SVM_RBF | class_weight | 0.6326 ± 0.0492 | 0.0288 ± 0.0257 | 0.9553 ± 0.0035 | 0.1810 ± 0.0194 | 0.2172 ± 0.0233 |
| LogisticRegression | none | 0.4617 ± 0.0351 | 0.2924 ± 0.0584 | 0.8958 ± 0.0090 | 0.5008 ± 0.0214 | 0.6010 ± 0.0257 |
| LogisticRegression | class_weight | 0.4310 ± 0.0501 | 0.2322 ± 0.0047 | 0.9003 ± 0.0089 | 0.3813 ± 0.0072 | 0.4565 ± 0.0085 |
| LogisticRegression | smote | 0.4232 ± 0.0525 | 0.2370 ± 0.0051 | 0.9001 ± 0.0076 | 0.5148 ± 0.0166 | 0.6178 ± 0.0199 |
| GaussianNB | none | 0.2936 ± 0.0217 | 0.2577 ± 0.0304 | 0.8676 ± 0.0268 | 0.3640 ± 0.0229 | 0.4368 ± 0.0275 |
| GaussianNB | class_weight | 0.2936 ± 0.0217 | 0.2272 ± 0.0235 | 0.8676 ± 0.0268 | 0.2401 ± 0.0186 | 0.2872 ± 0.0229 |
| GaussianNB | smote | 0.2891 ± 0.0235 | 0.1852 ± 0.0254 | 0.8482 ± 0.0304 | 0.3110 ± 0.0167 | 0.3715 ± 0.0202 |

- **指标达标核验**：
  - 最优二分类 PR-AUC = **`0.8041 ± 0.0395`**（`XGBoost + class_weight`），超过 `0.75` 门槛，相对基线 A (`0.0339`) 提升 **`23.72` 倍**（≥ 20 倍）。
  - 最优多分类 Macro-F1 = **`0.6133 ± 0.0245`**（`XGBoost + smote`，全 6 类，超过 `0.55` 门槛；若剔除纯随机 `RNF` 标签，5 类确定性故障 Macro-F1 达 **`0.7360 ± 0.0293`**）。
  - **不平衡策略结论**：在二分类异常检测中，`class_weight` 对 `XGBoost` 最优（PR-AUC 0.8041 vs none 0.7947 / smote 0.8025），避免合成样本引入边界噪声；在多分类稀缺故障辨识中，`SMOTE` 显著拉高了小类召回（`XGBoost` 6 类 Macro-F1 由 `0.5868` 升至 `0.6133`，`SVM_RBF` 由 `0.1776` 升至 `0.5566`）。

### 3.2 3% MCAR 缺失补全消融实验

来源：[imputation_compare.csv](results/imputation_compare.csv)（使用 `class_weight` 在同一 5 折划分内拟合补全器）：

| 模型 | 补全策略 | Binary PR-AUC | Binary F1 | 训练/验证样本保留率 |
|---|---|---:|---:|---:|
| XGBoost | median | 0.7667 ± 0.0622 | 0.6738 ± 0.0194 | 100.0% |
| XGBoost | **knn (k=5)** | **0.7850 ± 0.0371** | 0.6765 ± 0.0163 | 100.0% |
| XGBoost | drop_rows | 0.7953 ± 0.0449 | 0.6875 ± 0.0246 | **91.21%**（丢失 8.79%） |
| LogisticRegression | median | 0.3929 ± 0.0506 | 0.2266 ± 0.0064 | 100.0% |
| LogisticRegression | **knn (k=5)** | **0.4306 ± 0.0522** | 0.2354 ± 0.0069 | 100.0% |
| LogisticRegression | drop_rows | 0.4348 ± 0.0511 | 0.2344 ± 0.0043 | **91.21%**（丢失 8.79%） |

- 结论：直接删行虽在完整子集上略高，但会导致 **8.79%** 的产线测试记录直接被丢弃（生产环境不可接受）；保留全量样本时，**KNN 补全稳定优于中位数补全**（`XGBoost` PR-AUC +0.0183 且标准差由 0.0622 收敛至 0.0371），因物理量之间存在强耦合（如转速-扭矩功率约束、气温-工艺温度温差约束）。

### 3.3 SHAP 可解释性与 5 折稳定性

来源：[shap_stability.csv](results/shap_stability.csv)、[shap_summary.png](results/shap_summary.png)

| 全局排名 | 特征 | 平均 \|SHAP\| | 在 5 折中进入 Top-5 次数 |
|---:|---|---:|---:|
| 1 | `Torque [Nm]` | 2.0658 | **5 / 5** |
| 2 | `Tool wear [min]` | 1.8687 | **5 / 5** |
| 3 | `Rotational speed [rpm]` | 1.5150 | **5 / 5** |
| 4 | `Air temperature [K]` | 1.0797 | **5 / 5** |
| 5 | `Process temperature [K]` | 0.5156 | **5 / 5** |

- 全局 Top-5 特征在全部 **5 个交叉验证折中均 5/5 次稳定出现**（远超“至少 4 折”要求），归因与物理失效机理（过载功率、累积磨损、散热温差）高度一致。

### 3.4 阈值代价分析（PR 曲线与工作点选择）

来源：[threshold_analysis.csv](results/threshold_analysis.csv)、[pr_curve.png](results/pr_curve.png)

| 漏报 / 误报代价倍数 $N$ | 最优工作点阈值 | Precision | Recall | F1 | 期望总代价 |
|---:|---:|---:|---:|---:|---:|
| 1× | 0.8966 | 0.9068 | 0.6313 | 0.7443 | 147.0 |
| 3× | 0.7560 | 0.7500 | 0.7345 | 0.7422 | 353.0 |
| **5×（选定工作点）** | **0.6225** | **0.6675** | **0.7699** | **0.7151** | **520.0** |
| 10× | 0.2618 | 0.4540 | 0.8584 | 0.5939 | 830.0 |

- 在「漏报 1 台返修电源代价 = 误报复检代价 5 倍」假设下，最优工作点阈值为 **`0.6225`**，对应 **Precision = `0.6675`**、**Recall = `0.7699`**（OOF 整体 PR-AUC = **`0.8028`**）。

### 3.5 任务二：功率器件 V-I 曲线特征与统计分化结果

- **完整性与物理合理性**：`45` 个器件 × `22` 列（[device_features.csv](results/device_features.csv)），`0` NaN。所有 45 个器件在 $I_D = 250\,\mu\text{A}$ 下的 `V_GE_th` 均落在 **`[3.0, 6.5] V`** 合理区间（越界数 = **`0`**）：
  - 新品 IGBT (`IRG4BC30K`, n=20)：`5.0227 ± 0.0793 V`（`[4.8985, 5.2042] V`）
  - 新品 MOSFET (`IRF520Npbf`, n=20)：`3.3599 ± 0.0189 V`（`[3.3300, 3.3894] V`）
  - 老化 MOSFET (`F520`, n=5)：`3.3036 ± 0.0442 V`（`[3.2529, 3.3437] V`）

- **分化检验核心结果**（来源：[degradation_test.csv](results/degradation_test.csv)，详见 [vth_boxplot.png](results/vth_boxplot.png)、[leakage_compare.png](results/leakage_compare.png)、[curves_overlay.png](results/curves_overlay.png)）：
  - **同型号 MOSFET 对照（新品 n=20 vs 老化 n=5）**：共 **`14`** 项特征满足 $p < 0.05$ 且 $|d| > 0.8$；
  - **全量对照（全部新品 n=40 vs 老化 n=5）**：共 **`11`** 项特征满足 $p < 0.05$ 且 $|d| > 0.8$。

同型号 MOSFET 对照的关键物理特征摘录：

| 特征 | 新品 MOSFET 均值 | 老化 MOSFET 均值 | Mann-Whitney $p$ | Cohen's $d$ | 工程物理解读 |
|---|---:|---:|---:|---:|---|
| `V_GE_th` [V] | 3.3599 | 3.3036 | **0.00425** | **-2.233** | 真实退化信号：栅氧/界面电荷诱发阈值负偏 |
| `curve_noise_turnon` [A] | 2.11e-6 | 7.85e-6 | **3.76e-5** | **+23.133** | 真实退化信号：转移曲线导通区抖动噪声升高约 3.7 倍 |
| `V_BR` [V] | 114.18 | 114.70 | **0.00312** | **+1.994** | 击穿拐点出现小幅右移 |
| `I_leak_100V` [A] | 1.85e-9 | 4.29e-10 | **0.04235** | **-1.765** | 100V 漏电处于纳安级测量底噪边界 |
| `V_leak_max` [V] | 114.64 | 110.01 | 3.76e-5 | -13.510 | **测试量程差异**：老化批次扫压止于 110V，新品扫至 ~115V 雪崩前沿 |
| `I_D_max` [A] | 3.00031e-4 | 3.00020e-4 | 7.36e-4 | -31.936 | **仪器限流差异**：SMU 限流设定差 `0.011 uA`，非器件退化 |

### 3.6 任务三：NPC 逆变器跨负载诊断与层级有序严重度结果

来源：[npc_cross_load_compare.csv](file:///D:/AI_Workspace/projects/power-fault-diagnosis/results/npc_cross_load_compare.csv)、[npc_severity_compare.csv](file:///D:/AI_Workspace/projects/power-fault-diagnosis/results/npc_severity_compare.csv)、[npc_cross_load.png](file:///D:/AI_Workspace/projects/power-fault-diagnosis/results/npc_cross_load.png)

**1）5 折 `GroupKFold`（未见负载档位）五模型 × 三特征方案 OOF Macro-F1 对照**：

| 模型 | `raw` (10维) | `physics_norm` (16维) | `physics_coral` (16维+CORAL) | 最优折间 Macro-F1 (mean±std) |
|---|---:|---:|---:|---:|
| **MLP** | 0.7735 | 0.8130 | **0.8186** (Acc **0.8280**) | **0.8141 ± 0.0400**（std 较无对齐降 48%） |
| **SVC_RBF** | 0.6936 | 0.6746 | **0.7264** (Acc 0.7312) | 0.7209 ± 0.0220 |
| **XGBoost** | 0.6742 | **0.7067** | 0.6523 | 0.6979 ± 0.0340 |
| **CatBoost** | 0.6736 | **0.7052** | 0.6750 | 0.6970 ± 0.0205 |
| **ExtraTrees** | 0.6699 | **0.6946** | 0.6602 | 0.6938 ± 0.0384 |

- **特征与对齐发现**：① 物理无量纲特征 `physics_norm` 使树模型与 MLP 在未见负载上全线涨点（+2.5 ~ +4.0 pct）；② 无监督 `CORAL` 对连续平滑决策边界模型（`MLP` / `SVC_RBF`）增益显著，`MLP + physics_coral` 取得全场最高 **OOF Macro-F1 `0.8186`（Acc `0.8280`）** 且折间方差几乎减半（`0.0768 → 0.0400`），但稠密协方差旋转会破坏轴对齐树模型的分裂稀疏性，导致树模型在 `physics_coral` 下反降。
- **极端负载外推（训练 `25%–80%`，n=182）**：
  - **极端重载（`90%–110%`, n=49）**：`MLP (physics_coral)` 准确率最高（**`0.8367`**，Macro-F1 `0.7186`），`MLP (raw)` Macro-F1 最高（**`0.7476`**，Acc `0.8163`）；`SVC_RBF` 引入 `physics_norm` 后 Macro-F1 由 `0.5468` 大幅跃升至 **`0.6915`**（+14.47 pct）。
  - **极端轻载（`10%–20%`, n=48, 全 8 类）**：最难外推场景，`XGBoost (raw)` 达最高 Macro-F1 **`0.6478`**（Acc `0.6667`）；`MLP` 引入 CORAL 后由 `0.4942` 回升至 `0.5516`（轻载低 `Load_pct` 分母放大噪声的原因见第四节）。

**2）层级有序严重度分级（5 折 `GroupKFold`，Stage 1 使用最优 `MLP + physics_coral`）**：

| 策略类别 | 方法 | 端到端 Acc | 端到端 Macro-F1 | **端到端有序 MAE ↓** | **端到端 QWK ↑** | 仅故障样本 MAE ↓ | 仅故障样本 QWK ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| 无序多分类 | **unordered_extratrees** | **0.7563** | **0.7663** | **0.2688** | **0.8482** | **0.2727** | **0.7534** |
| Frank-Hall 有序 | **frank_hall_extratrees** | 0.7348 | 0.7449 | 0.3226 | 0.8007 | 0.3306 | 0.6758 |
| 连续回归+截断 | **regression_ridge** | 0.7097 | 0.7241 | 0.3262 | 0.8005 | 0.3264 | 0.7024 |
| 连续回归+截断 | regression_gbr | 0.6057 | 0.6325 | 0.4659 | 0.7170 | 0.4876 | 0.5358 |
| Frank-Hall 有序 | frank_hall_xgboost | 0.6022 | 0.6295 | 0.4695 | 0.7138 | 0.4835 | 0.5409 |
| 无序多分类 | unordered_xgboost | 0.6272 | 0.6522 | 0.4659 | 0.6980 | 0.4793 | 0.5171 |

- 结论：结合 `FaultType=0 → Severity=0` 物理门控后，`unordered_extratrees` 取得最高端到端 **QWK = `0.8482`** 与最低 **有序 MAE = `0.2688`**；纯线性 `regression_ridge` + 内层 CV 截断阈值即达到 **QWK = `0.8005`**（仅故障 QWK `0.7024` 超过 Frank-Hall 树模型），且 `frank_hall_xgboost` 在 QWK 上优于 `unordered_xgboost`（`0.7138 vs 0.6980`）。

### 3.7 任务四：零老化先验异常检测与产线不确定性量化结果

来源：[anomaly_zero_prior.csv](file:///D:/AI_Workspace/projects/power-fault-diagnosis/results/anomaly_zero_prior.csv)、[calibration_compare.csv](file:///D:/AI_Workspace/projects/power-fault-diagnosis/results/calibration_compare.csv)、[conformal_triage.csv](file:///D:/AI_Workspace/projects/power-fault-diagnosis/results/conformal_triage.csv)、[noisy_label_audit.csv](file:///D:/AI_Workspace/projects/power-fault-diagnosis/results/noisy_label_audit.csv)、[calibration_conformal.png](file:///D:/AI_Workspace/projects/power-fault-diagnosis/results/calibration_conformal.png)

**1）NASA 功率器件零老化先验异常检测（10 项纯物理特征，0 老化样本训练）**：

| 对照口径 | 检测算法 | 5 折 ROC-AUC | 5 折 PR-AUC | Recall@FPR≤5% | 汇总 OOF ROC-AUC |
|---|---|---:|---:|---:|---:|
| 同型号 MOSFET (16新品训) | **MinCovDet / PCA($T^2$+SPE) / OCSVM / IF / LOF** | **1.0000 ± 0.0000** | **1.0000** | **1.0000** | **1.0000** |
| 全新品混合 (32新品训) | **MinCovDet / PCA($T^2$+SPE) / OCSVM / LOF** | **1.0000 ± 0.0000** | **1.0000** | **1.0000** | **1.0000** |
| 全新品混合 (32新品训) | IsolationForest | 0.9800 ± 0.0292 | 0.9687 | 0.8400 | 0.9900 |

- 结论：即使完全剔除 SMU 扫压/限流混杂特征且训练阶段不接触任何老化器件，仅依靠健康器件物理流形即可实现 **100% 老化检出（ROC-AUC = `1.0000`，Recall@FPR≤5% = `1.0000`）**；在混合 IGBT+MOSFET 多型号健康基线上，子空间/密度方法（`PCA T²+SPE` / `MinCovDet` / `OCSVM` / `LOF`）显著稳健于随机轴对齐孤立森林（`1.00 vs 0.84` Recall@FPR≤5%）。

**2）AI4I 概率校准对比（5 折 `mean ± std`，XGBoost `class_weight`）**：

| 校准方法 | 5 折 ECE ↓ | 汇总 OOF ECE ↓ | Brier Score ↓ | LogLoss ↓ | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Uncalibrated | 0.0205 ± 0.0041 | 0.0203 | 0.0185 ± 0.0012 | 0.0675 ± 0.0049 | 0.7829 ± 0.0442 |
| **Platt_Sigmoid** | **0.0073 ± 0.0015** | **0.0041** | **0.0133 ± 0.0012** | **0.0535 ± 0.0041** | **0.7829 ± 0.0442** |
| Isotonic | 0.0075 ± 0.0022 | 0.0047 | 0.0136 ± 0.0015 | 0.0593 ± 0.0067 | 0.7492 ± 0.0472 |

- 结论：因 `class_weight='balanced'` 抬高了正例预测概率，原始模型存在明显过估（OOF ECE = `0.0203`）；**Platt Scaling** 将 5 折平均 ECE 降低 **`64.3%`**（OOF ECE 由 `0.0203` 降至 **`0.0041`**），Brier Score 由 `0.0185` 降至 **`0.0133`**，且完全不损 PR-AUC（`0.7829`）；Isotonic 在稀缺正例区间易产生阶梯平局，导致 PR-AUC 下降至 `0.7492`。

**3）Mondrian Split Conformal Prediction 产线分流（基于 Platt 校准概率，5 折均值）**：

| 目标错覆率 $\alpha$ | 目标覆盖率 | 整体覆盖率 | **故障类覆盖率** | 人工复检率 | 自动判定准确率 | 自动放行故障漏放率 ↓ |
|---:|---:|---:|---:|---:|---:|---:|
| **0.02** | 98.0% | 98.10% | **99.41%** | 48.81% | **95.34%** | **0.59%** |
| **0.05** | 95.0% | 94.86% | **97.94%** | 32.09% | 90.62% | **2.06%** |
| **0.10** | 90.0% | 89.77% | **91.76%** | **2.65%** | 91.32% | 5.60% |

- 结论：在 3.39% 极度不平衡条件下，类别条件 Mondrian 保形预测在全部三档 $\alpha$ 下均严格达成少数类故障覆盖率 $\ge 1 - \alpha$（如 $\alpha=0.05$ 时故障覆盖率 **`97.94%`**、自动放行漏放故障率仅 **`2.06%`**；$\alpha=0.10$ 时仅需 **`2.65%`** 人工复检即可保障 **`91.76%`** 故障覆盖）。

**4）Confident Learning 噪声标签自动审计（基于 10,000 条 5 折 OOF 校准概率）**：

| 审计截断范围 | 选中样本数 | 命中 `MF=1 且无子故障位` (共9条) | 召回率 | **提升倍数 (Lift)** | 命中 `MF=0 & RNF=1` (共18条) |
|---|---:|---:|---:|---:|---:|
| **Top-25 (0.25%)** | 25 | **7 / 9** | 77.8% | **311.1×** | 0 / 18 |
| **Top-50 (0.50%)** | 50 | **8 / 9** | 88.9% | **177.8×** | 0 / 18 |
| **Top-100 (1.00%)** | 100 | **9 / 9** | **100.0%** | **100.0×** | 0 / 18 |
| **Confident Joint 自动标记** | 51 | **7 / 9** | 77.8% | **152.5×** | 0 / 18 |

- 结论：仅复核全量数据中最可疑的 **Top 1%（100 条）** 即可 **100%（9/9，100× Lift）** 自动召回所有「传感正常却标为故障」的矛盾记录；同时，对 `MF=0 & RNF=1` 的 `0/18` 命中率从反面印证了 Confident Learning 捕获的是**特征—标签物理冲突**而非独立于传感特征的随机元数据标志。

### 3.8 任务五：全生命周期健康指标（HI）与在线滚动 RUL 预测结果

来源：[hi_feature_ranking.csv](file:///D:/AI_Workspace/projects/power-fault-diagnosis/results/hi_feature_ranking.csv)、[rul_eval_compare.csv](file:///D:/AI_Workspace/projects/power-fault-diagnosis/results/rul_eval_compare.csv)、[hi_trajectories.png](file:///D:/AI_Workspace/projects/power-fault-diagnosis/results/hi_trajectories.png)、[rul_prediction_fan.png](file:///D:/AI_Workspace/projects/power-fault-diagnosis/results/rul_prediction_fan.png)

**1）PHM 三维退化特征优选 Top-5（已剔除人工电源调控变量 `V_supply_ss` / `gate_sig_amp`）**：

| 排名 | 退化特征 | 单调性 (EWMA) | 趋势性 (\|Spearman\|) | 可预测性 (Prog) | **PHM 综合得分** | Mann-Kendall \|Z\| | `IGBT_A17` Spearman |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **`Vce_on`**（导通饱和压降） | 0.710 | 0.650 | **0.873** | **0.745** | 11.80 | -0.578 |
| 2 | `Vce_off`（关断平台电压） | **0.795** | 0.499 | 0.814 | 0.703 | 10.84 | +0.050 |
| 3 | **`R_on`**（等效导通电阻） | 0.568 | **0.685** | 0.820 | 0.691 | **12.27** | -0.578 |
| 4 | **`Vce_p999`**（关断过冲 99.9% 分位） | 0.699 | 0.525 | 0.802 | 0.675 | 10.73 | **-0.825** |
| 5 | `Vce_on_norm_Vsup`（母线比压降） | 0.469 | 0.610 | 0.825 | 0.635 | 11.54 | -0.578 |

**2）因果 Miner 不可逆健康指标（HI）构造对比（`Device 2–5` 同质组）**：

| HI 构造方法 | 单调性 | 趋势性 (\|Spearman\|) | 可预测性 | **综合得分** | Mann-Kendall \|Z\| |
|---|---:|---:|---:|---:|---:|
| **`Single_Vce_on`（选定主 HI）** | **0.842** | **0.999** | 0.843 | **0.895** | **19.00** |
| `Fused_Entropy_HI`（6 特征熵权融合） | 0.801 | 0.999 | 0.861 | 0.887 | 18.94 |
| `Fused_PCA1_HI`（6 特征 PCA-1 融合） | 0.786 | 0.999 | **0.873** | 0.886 | 18.92 |

**3）4 器件严格 LODO 在线滚动 RUL 预测汇总（`Device 2–5`，覆盖 `30%/50%/70%/80%` 共 16 次在线评估）**：

| 预测算法 | 总 MAE (周期) ↓ | 总 RMSE (周期) ↓ | 平均相对误差 RE (%) ↓ | $\alpha$-$\lambda$ (±20%) ↑ | **90% 置信区间覆盖率 PICP ↑** | 50% 寿命 MAE / $\alpha$-$\lambda$ | 80% 寿命 MAE / PICP90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Wiener_Nonlinear_PowerLaw** ($b\approx 0.73–0.80$) | **30.76** | **37.22** | **45.61%** | **31.25%** | 43.75% | **24.64c / 75.0%** | **13.43c / 75.0%** |
| **Wiener_Linear_Bayesian** | 35.03 | 42.67 | 50.41% | 12.50% | 12.50% | 34.82c / 25.0% | 18.07c / 0.0% |
| Rolling_Linear_Baseline | 37.80 | 46.90 | 52.93% | 12.50% | 0.00% | 37.83c / 25.0% | 16.83c / 0.0% |
| **GPR_Online** (`DotProduct+RBF+White`) | 44.25 | 61.98 | 62.90% | 25.00% | **68.75%** | 77.75c / 0.0% | 19.25c / **75.0%** |

- **LODO 核心结论**：两类贝叶斯随机过程模型在点预测 MAE 与 RMSE 上**全部优于滚动线性外推基线**；其中**非线性幂律 Wiener 过程**（自动学习出 $b \in [0.73, 0.80]$ 刻画中后期疲劳漂移形态）表现最优，较线性基线将 **MAE 降低 `18.6%`**（`37.80 → 30.76` 周期）、**RMSE 降低 `20.6%`**（`46.90 → 37.22` 周期）、**$\alpha$-$\lambda$ (±20%) 准确率提升 2.5 倍**（`12.5% → 31.25%`，在 50% 寿命处达 `75.0%`，80% 寿命处 MAE 收敛至 **`13.43` 周期**）；**在线 GPR** 在无先验条件下取得了最高的 **90% 置信区间覆盖率（`68.75%` vs 基线 `0.0%`）**。
- **`IGBT_A17` 恒压基准（418 总周期 / 358 稳态周期，30%/50%/70%/80%）**：因缺乏同型号恒压训练样本（仅用初始 60 周期弱信息先验），滚动线性基线 MAE 为 `70.86` 周期（PICP90 = `0.0%`），而非线性 Wiener 与线性 Wiener 均实现了 **`100.0%` 90% 置信区间覆盖率（4/4）**（MAE 分别为 `109.42` / `132.70` 周期）。

**4）早期预警提前量（Early Warning Lead Time，连续 3 周期超过 $0.35\,D_{\text{fail}}$）**：

| 器件 | 总周期数 | 触发告警周期 | **预警提前量（周期）** | **寿命提前比例** | 对应 `Device Aging log.xls` 失效事件 |
|---|---:|---:|---:|---:|---|
| `Device_2` | 175 | 38 | **137** | **78.3%** | 电流卡滞 ~1.8A、温升迟钝至热过应力终止 |
| `Device_3` | 152 | 31 | **121** | **79.6%** | 温升波形迟钝并最终发生器件闩锁（latchup） |
| `Device_4` | 255 | 47 | **208** | **81.6%** | 260–270 °C / 6V 长期热过应力失效 |
| `Device_5` | 106 | 37 | **69** | **65.1%** | 彻底无法取流（完全开路/退化失效） |
| `IGBT_A17` | 418 (稳态 358) | 100 (稳态 40) | **318** | **88.8%** | 恒定母线电压热疲劳至闩锁终止 |

---

## 四、局限与未达标项

1. **任务一数据集领域近似性**：AI4I 2020 为半合成机械加工传感数据集（包含 `Rotational speed` / `Torque` / `Tool wear`），与真实射频电源测试台指标（入射/反射功率、VSWR、谐波 THD）存在物理载体差异，因此只能作为方法学与流水线能力验证，不能将 AI4I 描述为实测射频电源数据。
2. **多分类极限与标签噪音**：AI4I 中 `RNF`（19 条）为均匀随机注入噪声、`9` 条 `Machine failure=1` 样本缺少子故障位标记，导致全 6 类 Macro-F1（`0.6133 ± 0.0245`）受随机类拖累；剔除 `RNF` 后 5 类确定性故障 Macro-F1 达 `0.7360 ± 0.0293`。
3. **任务二批次混杂与测试仪设置差异（关键工程局限）**：
   - `SMU Parameter Characterization` 仅有 `5` 个老化样本，且全部为 2008-12-18 采集的 `F520` MOSFET（而非 `IRG4BC30K` IGBT）；新品 `IRF520Npbf` 则是 2009-02-25 由不同操作者在不同 SMU 扫压上限（115V vs 110V）与限流（300.03uA vs 300.02uA）下测得。
   - 因此，`I_D_max`、`V_leak_max`、`I_leak_vmax`、`I_leak_slope` 虽呈现极大统计效应量（$|d|>6$），但主因是**测试工步/量程差异**而非纯退化物理效应；真正不受扫压上限影响、可作为在线健康阈值候选的信号是 **`V_GE_th` 漂移（$d=-2.23$）** 与 **`curve_noise_turnon`（$d=+23.13$）**。
4. **任务三轻载外推与小样本局限**：NPC 数据为 MATLAB/Simulink 仿真数据且仅 `279` 条（去重后），极端重载区缺失 `FaultType = 6`；此外 `Current_per_Load` 与 `THD_per_Load` 在极端轻载（`Load_pct = 10%`）下因分母过小产生数值放大，导致物理归一化特征在轻载外推时弱于原始特征（`0.6021 vs 0.6478`），工程部署应对低负载比特征引入带下界阻尼的分母（如 `Load_pct + c`）。
5. **任务四保形分流非对称代价特性**：在 3.39% 低故障率下，对正常/故障采用对称 $\alpha = 0.05$ 会令 5% 正常样本（约占全量 4.8%）落入自动拦截区，拉低自动拦截精确率（`36.4%`）；产线落地可进一步升级为**非对称 Mondrian 保形控制**（例如 $\alpha_{\text{normal}} = 0.005, \alpha_{\text{fault}} = 0.05$）兼顾高拦截纯度与低漏报。
6. **任务五样本量与跨台架异质性局限**：
   - 完整方波老化器件仅 5 颗，且 `Device 2–5`（阶梯升压 `Vps 2.5→6V`，存在 `Device* → Device*b` 停机冷却复位）与 `IGBT_A17`（恒定 `Vps=3.94V`，关断峰值压降反向单调衰减 $\rho=-0.828$）属于不同试验台架与器件型号，不能混用同一失效阈值；
   - 在严格 LODO 下仅有 3 颗训练器件用于估计先验漂移方差与 $D_{\text{fail}}$，导致 `Device 2–5` 在 30% 早期寿命处的相对误差仍偏大（MAE ~52 周期），且非线性 Wiener 的 PICP90 为 `43.75%`（低于名义 90% 覆盖），表明小样本场景下需结合层级贝叶斯收缩或保形预测区间校准进一步收紧覆盖保证。

---

## 五、简历可直接引用指标模板（已回填实测值）

> **工业设备测试记录的分类建模、概率校准与保形分流（任务一 + 任务四）**  
> 基于 10,000 条设备测试记录（14 字段，故障率 3.39%，5 类故障模式、多标签冲突），设计字段统一与异常类型标注规则，自建优先级裁决逻辑解决 **24** 条多标签冲突，注入 3% MCAR 缺失并对比 3 种补全策略（KNN 补全 PR-AUC **0.7850** 优于中位数 **0.7667**）；构建 XGBoost / CatBoost / SVM / 朴素贝叶斯对比流水线，分层 5 折交叉验证防泄露，最优模型 PR-AUC 由基线 **0.0339** 提升至 **0.8041±0.0395**（**23.72×**），6 分类 Macro-F1 **0.6133±0.0245**（确定性 5 类 **0.7360±0.0293**），SHAP Top-5 特征 5 折均 5/5 稳定；进一步引入 **Platt 概率校准**将折外 ECE 由 `0.0203` 降至 **`0.0041`**（Brier `0.0185 → 0.0133`），结合 **Mondrian 保形预测**实现故障类覆盖率 **`97.94%`**（$\alpha=0.05$，自动放行漏放率仅 **`2.06%`**），并以 **Confident Learning** 仅复核 Top 1% 样本即 **100%（9/9，100× Lift）** 自动检出无子故障位矛盾记录。

> **功率器件 V-I 曲线退化特征提取与零老化先验异常检测（任务二 + 任务四）**  
> 解析 NASA PCoE 公开的 45 个功率器件（20×IGBT IRG4BC30K + 20×MOSFET IRF520Npbf + 5×老化 F520）135 条 V-I 曲线（各 200 采样点），按数据手册定义（$I_D=250\,\mu\text{A}$）插值提取 15 项电学特征（0 NaN，0 越界），通过 Mann-Whitney U 与 Cohen's d 剔除 SMU 扫压/限流混杂后锁定阈值电压负偏（$p=0.0043, d=-2.23$）与导通残差噪声（$p=3.76\times 10^{-5}, d=+23.13$）；针对老化样本稀缺痛点，仅用 10 项纯物理特征构建**零老化先验**单类检测（`MinCovDet` / `PCA T²+SPE` / `OCSVM` / `LOF`，0 老化样本参与训练），5 折交叉验证均达 **ROC-AUC `1.0000` / Recall@FPR≤5% `1.0000`**。

> **三电平 NPC 逆变器跨负载故障诊断与层级有序严重度评估（任务三）**  
> 清洗去重 NPC 逆变器跨工况数据集（288 → 279 条，13 档负载 `10%–110%`，8 类故障 × 4 级严重度），构造转矩脉动率、有效谐波电流等 **6 项负载无关物理特征**并结合**无监督 CORAL 协方差对齐**；在按负载分组的 5 折 `GroupKFold` 下，最优 `MLP + physics_coral` 将未见负载 OOF Macro-F1 由原始 `0.7735` 提升至 **`0.8186`**（Acc **`0.8280`**，折间标准差降 48%），极端重载（`90%–110%`）外推准确率达 **`0.8367`**；基于「健康态必为 0 级」物理约束构建层级严重度分级，对比无序分类、Frank-Hall 有序分解与连续回归截断，端到端二次加权 Kappa 达 **`0.8482`**（有序 MAE **`0.2688`**）。

> **功率器件高频开关全生命周期健康指标与贝叶斯 RUL 剩余寿命预测（任务五）**  
> 研发低内存流式 MAT-v5 解析管线（峰值内存 < 30 MB，直接处理 1.37 GB 未压缩 `IGBT_A17` 波形），抽取 NASA PCoE 5 颗全生命周期器件共 **1,106 个高频瞬态周期（100k–125k 点/周期）** 与 **110,124 条稳态热电记录**；剔除人工电源调控变量后以 PHM 三维指标与 Mann-Kendall 检验优选饱和压降 $V_{CE,\text{on}}$（综合得分 `0.745`，$|Z|=11.80$）与导通电阻 $R_{\text{on}}$，引入**因果 Miner 不可逆损伤累积 HI**（综合得分 `0.895`）消除段间停机冷却伪恢复；在严格**留一器件（LODO）在线滚动验证**中，**非线性幂律 Wiener 过程**（$\Lambda(t)=t^b$，贝叶斯在线更新 + 逆高斯 FPT）较线性外推基线将 MAE 降低 **`18.6%`**（`37.8 → 30.8` 周期，80% 寿命处 MAE 达 **`13.4` 周期**）、RMSE 降低 **`20.6%`**、$\alpha$-$\lambda$(±20%) 提升 **2.5 倍**；在线 GPR 取得 **`68.8%`** 的 90% 置信区间覆盖率，并实现 **69–318 周期（65%–89% 寿命）** 的稳定早期失效预警。
