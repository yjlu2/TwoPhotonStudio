# TwoPhoton Studio

<img src="app/assets/twophoton-studio.png" width="96" alt="TwoPhoton Studio icon">

TwoPhoton Studio is a Windows application for two-photon calcium imaging. Version **0.2.0** preserves computed traces when ROIs are deleted, restores the completed registration settings when opening a session, and improves movie preview and ROI detection. The GUI is in English.

[中文安装教程](README_zh.md) · [Release notes](docs/releases/v0.2.0.md) · [Dependencies](docs/DEPENDENCIES.md)

## Local installation

### System requirements

- Windows 10 or 11, 64-bit.
- [Miniforge](https://github.com/conda-forge/miniforge#miniforge3), Miniconda, or Anaconda. Install one of these before continuing.
- For GPU processing, an NVIDIA GPU and a driver that supports the bundled CUDA 12.8 PyTorch build. The installer uses prebuilt PyTorch wheels and needs no separate CUDA Toolkit. A CPU install is also available.
- A writable local drive. Budget about 20 GB for a CUDA installation and its download caches, plus separate space for your imaging data and results.
- Internet access for the first installation. Cellpose-SAM alone downloads about 1.23 GB. Installation time depends on network speed and model checks.

### 1. Get the source

Download **TwoPhotonStudio-0.2.0-source.zip** from the [v0.2.0 release page](https://github.com/yjlu2/TwoPhotonStudio/releases/tag/v0.2.0). Extract the full archive and place the extracted folder at `D:\TwoPhotonStudio-0.2.0`, or substitute your own local path in the commands below. `install.py`, `Launch.cmd` and `app` should be directly inside that folder.

If Git is installed, you can get the same version in a **Miniforge Prompt** or **Anaconda Prompt**:

```bat
git clone --branch v0.2.0 https://github.com/yjlu2/TwoPhotonStudio.git D:\TwoPhotonStudio-0.2.0
```

### 2. Install with Conda

Open **Miniforge Prompt** or **Anaconda Prompt**. Run:

```bat
conda --version
cd /d "D:\TwoPhotonStudio-0.2.0"
python install.py --device cuda
```

For a machine without a compatible NVIDIA GPU, replace the final command with:

```bat
python install.py --device cpu
```

Wait for **INSTALLATION COMPLETE**. The installer creates two dedicated Conda prefixes and installs the checked-out source in editable mode. You can run it from the Conda base prompt without installing packages into base or creating the two prefixes yourself.

| Environment | Main components |
| --- | --- |
| `.local\envs\gui` | Python 3.10, Suite2p 0.10.3, PyQt5, TIFF/MAT I/O and plotting |
| `.local\envs\models` | Python 3.11, Suite2p 1.0.0.1, PyTorch 2.7, Cellpose-SAM 4.0.8, PROFILE and SUPPORT |

The source comes with PROFILE and SUPPORT checkpoints. The installer downloads and verifies the official Cellpose-SAM checkpoint. GPU mode accelerates Suite2p registration and extraction. Functional sparse detection, baseline correction, and OASIS run on the CPU.

### 3. Launch and verify

Double-click **Launch.cmd**, or run these commands in the Conda prompt:

```bat
conda activate "D:\TwoPhotonStudio-0.2.0\.local\envs\gui"
twophoton-studio
```

To repeat the installation checks from the source folder:

```bat
python install.py --check
```

The check starts the GUI offscreen and runs small Suite2p and model tests, including a CUDA operation in GPU mode. The report is in `.local\doctor-report.json`. For troubleshooting, see `.local\install.log` and the [Chinese installation guide](README_zh.md#troubleshooting).

### Custom installation paths

- Put both Conda prefixes on a different drive by adding `--env-root "E:\TwoPhotonEnvs"` to your install command. The GUI prefix is then `E:\TwoPhotonEnvs\gui`. Models downloaded by the installer, logs and settings remain under `.local` in the source folder.
- Use `--cellpose-weights "E:\Models\cpsam"` if you already have the exact official checkpoint listed in `models.json`.
- Editable MATLAB `.fig` exports and MATLAB DFT registration use your installed MATLAB. If it is in a custom location, add `--matlab "D:\MATLAB\R2025b\bin\matlab.exe"` to the install command or set **MATLAB executable** in the GUI settings.

### Upgrade from an earlier version

For a ZIP installation, extract 0.2.0 to a new folder and follow the install steps above. For a Git checkout with a clean working tree, run the following in the existing checkout and rerun your previous installation command. Include your previous `--env-root` and `--matlab` options if you used them.

```bat
git fetch --tags
git switch --detach v0.2.0
```

Conda environments are tied to their installation paths. To move the software to another drive, extract or clone there and run the installer there.

## First analysis

1. In **Settings**, set the frame rate and tau for your recording. Defaults are **23.2 Hz** and **1 s**.
2. Import one or more single-channel, single-plane TIFF stacks from the same FOV, then run **Register / Denoise**, **Detect / Merge ROIs**, and **Compute traces**.
3. Review the ROIs. Use **Finish Add** to exit Add mode. Run **Compute traces** after adding ROIs or changing extraction settings. Deleting ROIs preserves the remaining traces and their original neuropil masks.
4. Export **Fall.mat**. Import a sync MAT to display stimuli and calculate the trial response heatmap. Open a saved analysis by dragging its trusted `session.npy` into the window.

To process several FOVs, open **Tools → Batch workflow → Batch analysis…** and add one dataset group per FOV. You can run from the current settings or record the successful registration, detection, extraction and export steps of a representative dataset and replay the saved JSON. Batch results include a session, `Fall.mat`, a review flag and per-dataset logs. Review the automatically detected ROIs and import each dataset's stimulus sync separately. [Batch workflow guide](app/Batch_workflow_help.txt)

Open only trusted session NPY files and custom model checkpoints. Session files can contain serialized Python objects.

## License and citation

TwoPhoton Studio is released under [GPL-3.0](LICENSE). Cite the underlying methods you use. The [third-party notices](THIRD_PARTY_NOTICES.md) list their licenses and sources. [Validation record](VALIDATION.md)
