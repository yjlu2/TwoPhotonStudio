# TwoPhoton Studio

<img src="app/assets/twophoton-studio.png" width="96" alt="TwoPhoton Studio 图标">

TwoPhoton Studio 是基于 Suite2p 的双光子钙成像处理软件。**v0.2.0** 支持删减 ROI 后保留曲线、恢复旧会话实际使用的配准设置，并改进配准电影预览和 ROI 检测，界面使用英文。[English README](README.md) · [版本说明](docs/releases/v0.2.0.md)

<a id="local-installation"></a>

## 本地安装（Local installation）

### 系统要求

- Windows 10 或 11，64 位。
- 安装 [Miniforge](https://github.com/conda-forge/miniforge#miniforge3)、Miniconda 或 Anaconda 中任意一种。
- GPU 模式需要 NVIDIA 显卡及支持 CUDA 12.8 PyTorch 构建的驱动。安装脚本使用预编译 PyTorch 包，无需单独安装 CUDA Toolkit。没有兼容显卡时使用 CPU 模式。
- 本地可写目录。CUDA 安装和下载缓存建议预留约 20 GB，另为原始 TIFF、配准和分析结果留出空间。
- 首次安装需联网。Cellpose-SAM 权重约 1.23 GB，连同依赖下载和安装自检，耗时取决于网速和机器配置。

### 1. 下载源码

**下载 ZIP（无需 Git）**。在 [v0.2.0 Releases](https://github.com/yjlu2/TwoPhotonStudio/releases/tag/v0.2.0) 下载 **TwoPhotonStudio-0.2.0-source.zip**，完整解压。下面以 `D:\TwoPhotonStudio-0.2.0` 为例，换盘时把命令中的路径换成实际位置。该目录下应直接看到 `install.py`、`Launch.cmd`、`app` 和 `requirements`。

**或者用 Git 下载**。已安装 Git 的用户可在 **Anaconda Prompt** 或 **Miniforge Prompt** 运行：

```bat
git clone --branch v0.2.0 https://github.com/yjlu2/TwoPhotonStudio.git D:\TwoPhotonStudio-0.2.0
```

### 2. 在 Conda Prompt 安装

打开开始菜单中的 **Anaconda Prompt** 或 **Miniforge Prompt**，输入以下命令。安装器会自行创建专用环境，可以直接在 `(base)` 提示符运行。

```bat
conda --version
cd /d "D:\TwoPhotonStudio-0.2.0"
python install.py --device cuda
```

没有 NVIDIA 显卡或希望使用 CPU 时，最后一行换成：

```bat
python install.py --device cpu
```

等屏幕显示 **INSTALLATION COMPLETE**。安装器会安装当前本地源码并配置两个独立环境：

| 环境 | 内容 |
| --- | --- |
| `.local\envs\gui` | Python 3.10、Suite2p 0.10.3、PyQt5、TIFF/MAT 读写和绘图 |
| `.local\envs\models` | Python 3.11、Suite2p 1.0.0.1、PyTorch 2.7、Cellpose-SAM 4.0.8、PROFILE 和 SUPPORT |

源码包内含 PROFILE 和 SUPPORT 的默认权重。Cellpose-SAM 的官方权重由安装器下载并核对 SHA256。CUDA 版默认使用 GPU 进行 Suite2p 配准和荧光提取。Suite2p 功能性 ROI 检测、基线和 OASIS 仍使用 CPU。

### 3. 启动

双击解压目录下的 **Launch.cmd**。也可以在 Conda Prompt 中像启动 Suite2p 一样激活环境并运行：

```bat
conda activate "D:\TwoPhotonStudio-0.2.0\.local\envs\gui"
twophoton-studio
```

### 4. 验证安装

在源码目录运行：

```bat
python install.py --check
```

自检会测试 GUI、Suite2p 和三个模型。CUDA 模式还会执行实际 GPU 运算。报告位于 `.local\doctor-report.json`，安装日志位于 `.local\install.log`。

### 进阶安装选项

| 需求 | 在原安装命令末尾追加 |
| --- | --- |
| 把两个 Conda 环境放到另一块盘 | `--env-root "E:\TwoPhotonEnvs"` |
| 复用已下载的官方 Cellpose-SAM 权重 | `--cellpose-weights "E:\Models\cpsam"`，文件须与 `models.json` 的 SHA256 相同 |
| 指定本机已安装的 MATLAB | `--matlab "D:\MATLAB\R2025b\bin\matlab.exe"` |

使用 `--env-root` 时，激活命令中的路径换为对应目录里的 `gui`。安装器下载的权重、日志和配置仍保存在源码目录的 `.local` 下。MATLAB 配准和可编辑 `.fig` 导出调用本机 MATLAB。也可以安装后在软件的 **Settings → Models and environments → MATLAB executable** 指定路径。

### 从旧版升级

- **ZIP 安装**：把新版源码解压到一个新目录，在新目录运行上述安装命令。已有的 `cpsam` 可通过 `--cellpose-weights` 复用。
- **Git 安装**：先确认工作目录内的修改已保存，在原源码目录运行以下命令，然后重跑原来的安装命令。之前指定过 `--env-root` 或 `--matlab` 的用户继续带上原参数。

```bat
git fetch --tags
git switch --detach v0.2.0
```

旧分析可以用 **Open session** 打开原来的 `session.npy`，也可将它拖入软件。打开时需要能访问会话引用的原始 TIFF 和分析中间文件。迁移软件到另一块盘时，在目标路径重新安装 Conda 环境。

<a id="troubleshooting"></a>

### 安装遇到问题

| 提示 | 排查方法 |
| --- | --- |
| 找不到 Conda 或 `install.py` | 使用 Conda Prompt，检查 `conda --version`，用 `dir install.py` 确认在解压后的源码根目录。 |
| 下载超时 | 确认能访问 conda-forge、PyPI、PyTorch 和 Hugging Face，恢复网络后重跑原安装命令。已创建的环境和校验通过的权重会复用。 |
| `CUDA unavailable` / `no kernel image` | 检查 NVIDIA 驱动和显卡兼容性。可改用 `python install.py --device cpu`。 |
| `WinError 112` / 磁盘空间不足 | 确保源码所在盘有下载缓存空间，必要时通过 `--env-root` 把环境放到空间更大的盘。 |
| `Refusing to modify an unmanaged environment` | 选择一个新环境目录，或使用默认的 `.local\envs`。 |
| 旧版 Suite2p 提示 `cellpose did not import` | 这是 GUI 环境里的可选模块提示。实际 Cellpose-SAM 在 models 环境运行，以安装自检的模型结果为准。 |

## 第一次分析

在 **Settings** 设置实验帧率和 tau（默认 **23.2 Hz / 1 s**）。导入同一 FOV 的一个或多个单平面、单通道 TIFF，依次运行 **Register / Denoise → Detect / Merge ROIs → Compute traces**。手动加选后先按 **Finish Add** 回到选择模式。新增 ROI 或改动提取设置后运行 **Compute traces**。仅删除 ROI 时，其余曲线及原有 neuropil 掩膜可以继续使用。可导出 **Fall.mat**，也可导入同步 MAT 来查看刺激区间和生成 trial 热图。

有多个 FOV 时，打开 **Tools → Batch workflow → Batch analysis…**，每个 FOV 建一个 dataset group。也可以先用 **Start recording** 跑一次代表性数据，将成功的配准、检测、提取和导出步骤存为 JSON，再为多组数据重放。批处理会保存 `session.npy`、`Fall.mat`、逐组日志和汇总报告。每组自动识别结果仍需复核，刺激同步 MAT 按组单独导入。[批处理操作说明](app/Batch_workflow_help.txt)

TwoPhoton Studio 采用 [GPL-3.0](LICENSE)。[依赖及版本](docs/DEPENDENCIES.md) · [第三方许可证和引用](THIRD_PARTY_NOTICES.md) · [验证记录](VALIDATION.md)
