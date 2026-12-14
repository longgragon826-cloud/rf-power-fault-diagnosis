# 射频电源与功率器件故障诊断与寿命预测（Power Fault Diagnosis & PHM）

基于 **AI4I 2020** 工业设备维护数据集、**NASA PCoE** 功率器件加速老化数据集（静态 V-I 曲线 + 全生命周期高频 `.mat` 开关波形）与 **三电平 NPC 逆变器**跨负载特征数据集，构建覆盖「表格故障分类 → V-I 曲线退化检验 → 跨负载域对齐与有序严重度 → 零先验异常检测与保形分流 → 全生命周期健康指标与贝叶斯 RUL 剩余寿命预测」的五阶段端到端 PHM 诊断流水线（v3.0）。

## 目录结构

```text
power-fault-diagnosis/
├── README.md
├── REPORT.md                         # 完整中文实验报告（Tasks 1-5 数据、方法、结果与局限分析）
├── requirements.txt
├── config.yaml                       # 全局路径、超参数与随机种子（seed=42）配置
├── data/                             # 指向 D:\AI_Workspace\datasets 的目录联接（已 .gitignore）
├── src/
│   ├── data/
│   │   ├── load_ai4i.py              # Task 1: 清洗、故障码优先级裁决、3% MCAR 缺失注入
│   │   ├── load_igbt.py              # Task 2: 45 器件 × 3 曲线（135 CSV）解析与 200 点校验
│   │   ├── load_npc.py               # Task 3: NPC 逆变器去重（288→279）与 6 项物理无量纲特征
│   │   └── load_aging_mat.py         # Task 5: 流式低内存 MAT-v5 解析（<30 MB RAM 处理 1.37 GB 波形）
│   ├── features/
│   │   ├── curve_features.py         # Task 2: V_GE(th), V_BR, I_leak, R_off, curve_noise 等 15 项特征
│   │   └── aging_features.py         # Task 5: 100k-125k 点高频开关周期电-热物理特征提取
│   ├── train_tabular.py              # Task 1: 5 模型 × 5 折 × 3 不平衡方案 + 缺失消融 + 阈值分析
│   ├── explain.py                    # Task 1: SHAP TreeExplainer 汇总图与 5 折稳定性检验
│   ├── analyze_degradation.py        # Task 2: Vth 校验 + Mann-Whitney U + Cohen's d
│   ├── train_npc.py                  # Task 3: 跨负载 CORAL 对齐 + 极端负载外推 + 层级有序严重度
│   ├── uncertainty_and_anomaly.py    # Task 4: NASA 零先验异常检测 + AI4I 校准/保形分流/噪声审计
│   ├── analyze_rul.py                # Task 5: PHM 三维优选 + 因果 Miner HI + Wiener/GPR 在线 LODO RUL
│   └── report.py                     # 全量 25 项交付物完整性核验脚本
└── results/                          # 全部实验输出（metrics.json, 15 个 CSV, 9 张 PNG）
```

## 一键运行

在项目根目录下使用专用环境 `D:\AI_Workspace\envs\rf-diag` 依次运行：

```powershell
# Task 1: AI4I 表格数据故障分类 + 消融 + SHAP + 阈值分析
D:\AI_Workspace\envs\rf-diag\Scripts\python.exe -m src.train_tabular --config config.yaml

# Task 2: NASA 功率器件 V-I 曲线特征提取 + 统计分化检验
D:\AI_Workspace\envs\rf-diag\Scripts\python.exe -m src.analyze_degradation --config config.yaml

# Task 3: NPC 逆变器跨负载物理对齐 + 极端外推 + 层级有序严重度分级
D:\AI_Workspace\envs\rf-diag\Scripts\python.exe -m src.train_npc --config config.yaml

# Task 4: NASA 零老化先验异常检测 + AI4I 概率校准 / Mondrian 保形分流 / Confident Learning 审计
D:\AI_Workspace\envs\rf-diag\Scripts\python.exe -m src.uncertainty_and_anomaly --config config.yaml

# Task 5: NASA 5 颗全生命周期 .mat 流式抽取 + HI 优选 + Wiener/GPR 在线滚动 LODO RUL 预测
D:\AI_Workspace\envs\rf-diag\Scripts\python.exe -m src.data.load_aging_mat --config config.yaml
D:\AI_Workspace\envs\rf-diag\Scripts\python.exe -m src.analyze_rul --config config.yaml

# 核验全部 25 项交付物与汇总指标
D:\AI_Workspace\envs\rf-diag\Scripts\python.exe -m src.report --config config.yaml
```

## 核心指标速览

| 任务模块 | 核心方法 | 关键实测指标（全部落盘 `results/metrics.json`） |
|---|---|---|
| **Task 1 (AI4I 分类)** | `XGBoost (class_weight / smote)` + 5 折防泄露 | Binary PR-AUC **`0.8041 ± 0.0395`**（`23.72×` 基线）；6 类 Macro-F1 **`0.6133 ± 0.0245`**；SHAP Top-5 5/5 稳定 |
| **Task 2 (NASA 退化)** | 135 CSV × 200 点解析 + Mann-Whitney U & Cohen's d | 0 NaN、0 Vth 越界；同型号 MOSFET **`14`** 项特征显著（$p<0.05, |d|>0.8$），剔除混杂后锁定 Vth 与导通噪声 |
| **Task 3 (NPC 跨负载)** | 6 项物理无量纲特征 + 无监督 CORAL + 层级严重度 | 5 折 `GroupKFold` OOF Macro-F1 **`0.8186`**（Acc **`0.8280`**）；端到端有序 QWK **`0.8482`** / MAE **`0.2688`** |
| **Task 4 (异常与不确定性)** | 零老化先验 5 检测器 + Platt + Mondrian Conformal + CL | NASA 零先验 ROC-AUC **`1.0000`**；Platt OOF ECE `0.0203 → 0.0041`；$\alpha=0.05$ 故障覆盖 **`97.94%`**；Top-100 召回 **`9/9` (100× Lift)** |
| **Task 5 (全生命周期 RUL)** | 流式 MAT-v5 + 因果 Miner HI + 非线性 Wiener / GPR LODO | 5 器件 1,106 周期；非线性 Wiener LODO MAE **`30.8c`**（降 **`18.6%`**，80% 寿命 **`13.4c`**）；GPR PICP90 **`68.8%`**；预警提前 **`69–318c`** |

## 配套全栈采集与可视化平台

英文功率 MOSFET 手册参数采集、SQLite 幂等入库、FastAPI 后端接口与 React/ECharts 曲线校验平台见独立仓库：[power-device-param-platform](https://github.com/longgragon826-cloud/power-device-param-platform)。
