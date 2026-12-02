# PINO-Based 3D Surface Temperature Field Reconstruction for Metal DED (Jupyter Notebook)

[中文说明](#-中文说明) | [English](#-english)

---

## 📖 中文说明

这是一个**面向代码新手的 AI4S（AI for Science）入门实践项目**。我们将金属激光定向能量沉积（Metal DED，Fe 316 单道送粉）的**物理信息神经算子（ProcessPINO）**全流程代码整合到了单个 Jupyter Notebook（`PINO_Integrated.ipynb`）中——无需复杂的工程配置或命令行操作，打开 Notebook 按顺序运行单元格，即可完成从**模型自检、快速试训（Smoke Test）、正式训练、误差评估到三维温度场可视化**的完整流程。

### ✨ 项目特点
- **单文件即开即用**：所有网络架构、物理方程、数据加载、训练循环与可视化绘图均整合在 `PINO_Integrated.ipynb` 中，适合新手逐行阅读与调试。
- **物理与数据融合（AI4S）**：
  - **2D FNO 侧视编码器**：从历史 X–Z 侧视温度图序列提取时空特征。
  - **双分支连续坐标解码器**：结合工艺参数（激光功率 $P$、扫描速度 $v$）与三维坐标 $(x, y, z, t)$ 连续预测温度场。
  - **物理约束（PINO）**：内置 Fe 316 温变热物性与固液相变焓方程（$\rho(T)\partial_t H + \nabla\cdot(-k(T)\nabla T) = 0$），以及移动高斯激光、对流/辐射和底面绝热边界条件。
- **内置多套实验配置**：提供默认 PINO、不同训练轮次、熔池等温线监督及纯数据 FNO 对照基线共 5 套预设，一键切换。

### 🚀 新手快速上手（3 步运行）

#### 第 1 步：准备 Python 环境
推荐使用 Python 3.10+ 与支持 CUDA 的 PyTorch 2.5+（CPU 也可运行无数据自检与小规模测试）：

```bash
pip install numpy torch matplotlib scipy jupyter
```

#### 第 2 步：无需数据集先跑通自检
1. 克隆或下载本仓库，用 Jupyter Lab / Notebook 或 VS Code 打开 `PINO_Integrated.ipynb`。
2. 从上到下依次运行 **第 1–11 节** 的代码单元格，完成环境加载与模块定义。
3. 运行 **第 11 节「示例 1」**：使用合成张量直接测试 `ProcessPINO` 前向传播与 PDE 自动求导链路，确认环境正常。

#### 第 3 步：挂载数据集并开始简单训练
在 **第 11 节** 中取消对应代码行的注释即可运行训练：

```python
# 1. 快速流程验证（Smoke Test，仅 1 轮小网络，几秒即可验证全流程）
run_dir, hist = train_model(preset="default", smoke=True, frame=799)

# 2. 正式训练（可选预设：default / train9_10ep / train9_60ep / train9_20ep_melt_pool / train9_fno_10ep）
run_dir, hist = train_model(preset="train9_10ep")

# 3. 测试集评估与单帧三维预测
eval_res = evaluate_checkpoint(run_dir / "best.pt", split="test")
pred_res = predict_frame(run_dir / "best.pt", case_id="case114", frame=799)
```

> **新手提示**：在 Windows 下运行 Notebook 训练时，请保持默认 `workers=0`，避免多进程 `DataLoader` 序列化报错。

### 📦 数据集说明与致谢
本仓库**不包含**大体积数据集文件。训练与评估使用的同步侧视/三维表面热场数据基于公开的 FLOW-3D AM 仿真数据集构建：
- **源数据集**：*A FLOW-3D AM Process-Map Thermal Field Dataset for Single-Track Directed Energy Deposition*
- **作者**：Huaqing Zhang, Zhibin Zhao
- **DOI**：[10.5281/zenodo.21549522](https://zenodo.org/records/21549522)

**项目数据集已经上传至HuggingFace**：https://huggingface.co/datasets/phophe/DED-SideView2Thermal3D
请将数据目录 `PINN-dataset` 放置在项目根目录下，或在调用 `get_config(..., dataset_root="你的数据路径")` 时手动指定路径。

---

## 📖 English

This is a **beginner-friendly AI4S (AI for Science) project** packaged as a single, self-contained Jupyter Notebook (`PINO_Integrated.ipynb`). It implements a **Process-Conditioned Physics-Informed Neural Operator (ProcessPINO)** for 3D surface temperature field reconstruction in single-track metal Directed Energy Deposition (DED, Fe 316). No complex CLI setup is required—just open the notebook and run the cells sequentially to test, train, evaluate, and visualize the model.

### ✨ Highlights
- **All-in-One Notebook**: Model architecture, physics constraints, data loading, training, evaluation, and 3D rendering are unified in `PINO_Integrated.ipynb`, making it easy for beginners to read, modify, and run cell by cell.
- **Physics-Informed AI4S Pipeline**:
  - **2D FNO Side-View Encoder**: Encodes temporal X–Z side-view temperature sequences and validity masks.
  - **Dual-Branch Continuous Decoder**: Predicts 3D temperature continuously at arbitrary $(x, y, z, t)$ given laser power $P$ and scan speed $v$.
  - **Embedded Heat Transfer Physics**: Incorporates temperature-dependent Fe 316 properties with smooth solid–liquid phase-change enthalpy ($\rho(T)\partial_t H + \nabla\cdot(-k(T)\nabla T) = 0$), moving Gaussian laser heat input, convection/radiation, and adiabatic bottom boundary conditions.
- **Ready-to-Use Presets**: Includes 5 built-in configurations (default PINO, 10/60-epoch splits, melt-pool contour supervision, and a pure data-driven FNO baseline).

### 🚀 Quickstart for Beginners (3 Steps)

#### Step 1: Install Dependencies
Python 3.10+ and PyTorch 2.5+ (CUDA recommended; CPU works for sanity checks) are required:

```bash
pip install numpy torch matplotlib scipy jupyter
```

#### Step 2: Run the Zero-Data Sanity Check
1. Clone or download this repository and open `PINO_Integrated.ipynb` in Jupyter Notebook / JupyterLab / VS Code.
2. Execute **Sections 1–11** sequentially to load all modules and presets.
3. Run **Section 11 (Example 1)** to verify the `ProcessPINO` forward pass and PDE autograd residual using synthetic tensors—no dataset needed.

#### Step 3: Train with Your Dataset
Uncomment the lines in **Section 11** to launch training and evaluation:

```python
# 1. Quick smoke test (1 epoch, tiny network) to verify the end-to-end pipeline
run_dir, hist = train_model(preset="default", smoke=True, frame=799)

# 2. Standard training (presets: default / train9_10ep / train9_60ep / train9_20ep_melt_pool / train9_fno_10ep)
run_dir, hist = train_model(preset="train9_10ep")

# 3. Evaluate on test cases and predict a 3D frame
eval_res = evaluate_checkpoint(run_dir / "best.pt", split="test")
pred_res = predict_frame(run_dir / "best.pt", case_id="case114", frame=799)
```

> **Tip for Windows Users**: Keep `workers=0` (the default) when running `DataLoader` inside a Jupyter Notebook on Windows to avoid multiprocessing pickle issues.

### 📦 Dataset & Acknowledgement
Large dataset files are **not included** in this repository. The paired side-view and 3D surface thermal data are derived from the public FLOW-3D AM dataset:
- **Source Dataset**: *A FLOW-3D AM Process-Map Thermal Field Dataset for Single-Track Directed Energy Deposition*
- **Authors**: Huaqing Zhang, Zhibin Zhao
- **DOI**: [10.5281/zenodo.21549522](https://zenodo.org/records/21549522)
 
**The dataset has been uploaded to HuggingFace**:https://huggingface.co/datasets/phophe/DED-SideView2Thermal3D
Place the prepared `PINN-dataset` folder under the project root, or pass a custom path via `get_config(..., dataset_root="/path/to/PINN-dataset")`.
