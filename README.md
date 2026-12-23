# realsense-d435-measurement-notes

一台 Intel RealSense D435 在室内 3–6 m 场景下的实测记录：单视角深度建图、暗室参数噪声标定与 30 分钟温漂、点云物体级 3D 坐标管线、自算 SGBM 立体 vs 出厂深度、深度-彩色对齐、DepthAnythingV2 单目度量深度对照，以及一个负结果（用 MDE 补洞做物体级聚类）。

特点：全部数字来自真机实读（2026-12-23，Win11 + RTX 5070 Ti 16GB + Ryzen 7 7800X3D），脚本可复算，失败与弯路一并保留——包括两条没达到预期的结果（自算立体在远距被视差量化主导、MDE 补洞反而让聚类变粗）。

## 实验一览

| 目录 | 主题 | 关键结果 |
|---|---|---|
| [`01_d435_depth`](01_d435_depth/) | 单视角深度建图与滤波 | 120 帧 640×480@30 录 6.10 s；单帧对 60 帧中值 RMSE 0.8865 m → 15 帧中值 0.3008 m；有效像素率 0.6475 → 0.6975；2.5D 网格 214,280 顶点 / 424,438 面（开放曲面，非 watertight） |
| [`10_d435_calib`](10_d435_calib/) | 暗室 22 组参数噪声标定 + 30 min 温漂 | 默认 σ 中位 0.356 m；HighAccuracy σ 0.201 m（覆盖 −35%）；laser 360 σ 0.305 m（不降覆盖）；后处理滤波链降幅 <4%；hole_filling 覆盖拉到 0.94/0.99 但中位深度 6.52 → 7.28/8.15 m；暗室 30 min 漂移 ≤0.167 m，t=1680 s 开灯阶跃 −0.29 m、σ −34% |
| [`11_d435_objects`](11_d435_objects/) | 单视角点云物体级 3D 坐标管线 | 27 组参数扫参；最佳 voxel 0.02 / eps 0.04 / 平面 0.025 m：35 簇，跨时间窗匹配 18 簇，中心位移中位 0.139 m，包围盒尺寸相对差 27.6%；簇是家具/墙面级碎片 |
| [`12_d435_stereo`](12_d435_stereo/) | 自算 SGBM 立体 vs 出厂深度（负结果） | 基线 49.946 mm，7 组 SGBM 参数 × 发射器 on/off；最佳 (nd=128, bs=7)：覆盖 0.461、中位绝对误差 0.343 m、RMSE 0.812 m；主因是整数视差量化 Δz = z²/19.349（5 m 处 1.29 m）；发射器 off 对照不成立（红外自动曝光把画面拉亮） |
| [`14_d435_rgbd_align`](14_d435_rgbd_align/) | 深度-彩色对齐与彩色点云 | `rs.align` 到彩色网格；145,062 点彩色 PLY；42,223 个强深度边到 Canny 彩色边中位 4.0 px（随机对照 7.59 px），仅像素级粗核验 |
| [`15_mde_compare`](15_mde_compare/) | DepthAnythingV2 度量深度 vs D435 | n=161,178 px；中位绝对误差 0.517 m、RMSE 1.088 m、absrel 9.37%、δ1 0.812；4–6 m 最好（0.411 m）；<2 m 不可用（模型最小输出 1.875 m）；整体 100% 稠密可补空洞 |
| [`16_mde_fusion_objects`](16_mde_fusion_objects/) | MDE 补洞后重跑聚类（负结果） | 补 90,588 px（点数 +56%）；eps 0.04 下簇数 43 → 37、簇对角线中位 0.895 → 1.047 m、小簇 18 → 15；eps 0.06 出现 47,720 点巨簇；补洞没有把簇切细 |

每个目录里的 `README.md` 是完整实验记录（思路、实测细节、走过的弯路、有效性与适用边界、证据文件说明）。

## 目录结构

```
<实验目录>/
  README.md        实验记录（正文）
  scripts/         跑该实验用的脚本
  data/            输入数据（小体积的 npy/json 才随库提交）
  outputs/         summary.json / 扫参结果 csv / npy / ply
  evidence/        图中引用的证据图与 txt 表
```

## 快速开始

```bash
python -m venv .venv
pip install -r requirements.txt        # torch/transformers 仅 15_mde_compare 需要，可少装
```

脚本用相对路径定位数据（`ROOT = 目录脚本所在目录的上级`），按实验目录分别运行：

- **直接可复算（不需相机）**：`16_mde_fusion_objects/scripts/fusion_object_pipeline.py`（依赖 `15_mde_compare/data/*.npy`、`15_mde_compare/outputs/mde_depth_m.npy` 与 `11_d435_objects/scripts/object3d_pipeline.py`，均已提交）。
- **需要 D435 重跑采集**（大体积帧 npy 未随库提交）：
  - `01_d435_depth/scripts/capture_d435.py` → `sweep_depth.py`（需接 D435）
  - `10_d435_calib/scripts/probe_d435.py`、`sweep_d435_params.py`、`drift_d435.py`（需在暗室、关灯；`sweep_d435_params.py` 每组独立进程运行，见 README）
  - `11_d435_objects/scripts/object3d_pipeline.py`（读 `01_d435_depth/data/depth_*.npy`）
  - `12_d435_stereo/scripts/stereo_vs_factory.py`（需接 D435 采 IR1/IR2/深度）
  - `14_d435_rgbd_align/scripts/align_colored_cloud.py`（需接 D435、开灯）
  - `15_mde_compare/scripts/capture_lit_rgbd.py` → `mde_compare.py` → `plot_mde.py`（模型权重需自行从 Hugging Face 下载 `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`，放在 `15_mde_compare/_model/`）

未提交的大文件：`01_d435_depth/data/` 的 120 帧深度 npy（约 72 MB）、`10_d435_calib/data/` 的 22 组中值 npy（约 27 MB）、`12_d435_stereo/data/` 的 IR/深度 npy（约 15 MB）、`15_mde_compare/_model/` 模型权重（约 95 MB）。

未提交的含实景/人像图片：`15_mde_compare/data/color_median.png` 与四联对照图 `d435_vs_mde_depth_side_by_side.png`（画面中有作者本人）、`14_d435_rgbd_align/evidence/d435_depth_edges_overlaid_on_rgb.png`、`12_d435_stereo/evidence/d435_stereo_sgbm_vs_factory_depth.png`、`01_d435_depth/evidence/D435_powered_on_RGB_depth_dual_stream.png`。对应记录里已注明，可用各目录脚本重新生成。

## 环境与版本

- Python 3.12.14，独立 venv
- pyrealsense2 2.59.2、numpy 2.5.5、opencv-python-headless 5.1.0、scipy、trimesh 5.2.6、matplotlib
- `15_mde_compare`：torch（CUDA，RTX 5070 Ti）+ transformers + Pillow
- 相机：Intel RealSense D435，固件 5.17.0.9，USB 3.2；所有数据为同一台设备

## 数据与隐私

- 设备序列号已在所有提交文件（文档、JSON、元数据）中替换为 `REDACTED`；作者姓名、本机路径、内部资料库引用已清除。
- 仓库不包含任何第三方数据集副本与第三方模型权重。

## 许可

- 代码（`scripts/`）：MIT，见 [LICENSE](LICENSE)
- 实测数据与文档（`data/`、`outputs/`、`evidence/`、`README.md`）：CC BY 4.0，见 [LICENSE-DATA](LICENSE-DATA)

## 引用

如果这些实测数字帮到你，引用请写：

```
luohaoyu07. realsense-d435-measurement-notes: RealSense D435 measurement experiments (single-view mapping,
parameter/noise calibration, object-level 3D pipeline, SGBM vs factory depth, depth-color alignment,
DepthAnythingV2 comparison). GitHub, 2026. https://github.com/luohaoyu07/realsense-d435-measurement-notes
```
