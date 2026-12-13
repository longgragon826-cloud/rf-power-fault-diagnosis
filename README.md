# 射频电源与功率器件故障诊断（Power Fault Diagnosis）

基于 **AI4I 2020** 工业设备维护数据集与 **NASA PCoE** 功率器件加速老化数据集，构建从「多传感测试记录分类」到「功率器件 V-I 曲线退化特征提取」的端到端诊断流水线。

## 目录结构

```text
power-fault-diagnosis/
├── README.md
├── REPORT.md                     # 中文实验报告（数据清洗、方法、指标、局限）
├── requirements.txt
├── config.yaml                   # 全局路径与随机种子（seed=42）配置
├── data/                         # 指向 D:\AI_Workspace\datasets 的目录联接
├── docs/
│   └── 项目交接书_电源故障诊断.md
├── src/
│   ├── data/
│   │   ├── load_ai4i.py          # 清洗、故障码优先级裁决、3% MCAR 缺失注入
│   │   └── load_igbt.py          # 45 器件 × 3 曲线（135 CSV）解析与 200 点校验
│   ├── features/
│   │   └── curve_features.py     # V_GE(th), V_BR, I_leak, R_off, curve_noise 等特征
│   ├── train_tabular.py          # 任务一：5 模型 × 5 折 × 3 不平衡方案 + 缺失消融 + 阈值分析
│   ├── explain.py                # SHAP TreeExplainer 汇总图与 5 折稳定性检验
│   ├── analyze_degradation.py    # 任务二：Vth 校验 + Mann-Whitney U + Cohen's d
│   └── report.py                 # 交付物完整性核验脚本
└── results/                      # 实验输出（metrics.json, CSV, PNG）
```

## 一键运行

### 1. 环境准备

使用 Python 3.11+ 安装依赖（或本地专用环境 `D:\AI_Workspace\envs\rf-diag`）：

```bash
pip install -r requirements.txt
```

> 数据集需按 [config.yaml](config.yaml) 中的路径放置公开的 **AI4I 2020** 与 **NASA PCoE IGBT/MOSFET** 数据集于 `data/` 下（仓库默认忽略 `data/` 大文件目录）。

### 2. 运行流水线

在项目根目录下运行（若使用本地专用环境，将 `python` 替换为 `D:\AI_Workspace\envs\rf-diag\Scripts\python.exe`）：

```powershell
# 任务一：表格数据故障分类 + 消融 + SHAP + 阈值分析
python -m src.train_tabular --config config.yaml

# 任务二：功率器件 V-I 曲线特征提取 + 统计检验 + 可视化
python -m src.analyze_degradation --config config.yaml

# 核验所有交付物与汇总指标
python -m src.report --config config.yaml
```

## 实验报告与结果

详细实验设计、消融对比、SHAP 可解释性分析与 V-I 曲线退化统计检验结果请见：[REPORT.md](REPORT.md)（全部图表与指标保存在 `results/` 目录）。
