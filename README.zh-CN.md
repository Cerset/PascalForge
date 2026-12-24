# PascalForge

[English](README.md) | 简体中文

> [!WARNING]
> **实验性项目。** 目前实机运行测试仅覆盖 NVIDIA P104-100（已测模型：`unsloth/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`、`unsloth/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf` 与 `unsloth/Qwen3-0.6B-Q4_K_M.gguf`）。

**PascalForge v0.1** 是面向 NVIDIA Pascal（`sm_61`）的 [llama.cpp](https://github.com/ggml-org/llama.cpp) CUDA 优化补丁集——当前 **`v0.1.4`** 已全面适配并验证于最新上游 [`b13681`](https://github.com/ggml-org/llama.cpp/commit/1d113fe07aaf9ab8cd2348b386df10c6df711374)（无过滤 `CUDA0` 全套回归 **25,561 / 25,561 PASS**；`v0.1.0`–`v0.1.3` 基于 `b13171`），通过原生 `Q8_0` FlashAttention、CUDA Graphs 与 `Q4_0` 矩阵核优化大幅提升老显卡的预填充与解码速度。`v0.1.4` 包含默认启用的单循环 `B3` MMVQ 尾块修复、适配 `b13681` 新版紧凑 `Q4_0` MMQ 共享内存布局（双 P104-100 上 Gemma 4 26B `pp2048` 提升至 **1,349 t/s**、`tg128` 提升至 **61.3 t/s**），以及可选的高精度双项残差 DP4A FlashAttention 预填充模式（`GGML_CUDA_SM61_FA_HIGH_PRECISION=1`，默认仍保持最高速单级 INT8 路径）；完整验证见 [RELIABILITY.md](benchmarks/RELIABILITY.md)，版本历史见 [CHANGELOG.md](CHANGELOG.md)。

PascalForge 构建于 [Kenneth Perry 的 Pascal 优化工作](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations)之上。理论上适用于其他 `sm_61` 显卡，包括 GTX 1050 / 1050 Ti / 1060 / 1070 / 1080 / 1080 Ti、Titan X (Pascal)、Titan Xp、Tesla P4 / P40 及 P106-100。P100（`sm_60`）与 Jetson TX2（`sm_62`）不在 `sm_61` 主路径范围内（部分 MMVQ 参数表与 `sm_62` 共用）。

## 双 P104-100 历史 Gemma 基准成绩

下表中的 **PascalForge `v0.1`** 列测自**内部基准测试构建**（原始日志中记为 `v5`）。公开的 `v0.1.1` 补丁在此基础上补齐了偏移视图对齐与多架构门控，并在 42/42 组固定全词表 logits 快照上逐字节一致（`v0.1.2` 为同源码重打包）；现行 **`v0.1.3`** 进一步修复了 MMVQ 尾块边界并通过全部 23,562 项 `CUDA0` 回归，在对齐矩阵上实测耗时变化在 `-0.14%`～`+0.41%` 之间（详见 [RELIABILITY.md](benchmarks/RELIABILITY.md)）。

服务端运行 `Gemma 4 26B A4B IT QAT UD-Q4_K_XL`，`Q8_0` KV Cache、32K 上下文、双并发槽位，采用严格回文顺序交替跑满多轮。

| 指标 | 原版 `b13171` | `v3` | **PascalForge `v0.1`** | **`v0.1` vs 原版** | **`v0.1` vs `v3`** |
|---|---:|---:|---:|---:|---:|
| **4,039 tok 提示词预填充（`prompt_ms`）** | 5,848.5 ms | 5,817.0 ms | **3,643.1 ms** | **-37.7%** (-2.21 s) | **-37.4%** (-2.17 s) |
| **4,039 tok 解码速度** | 35.89 t/s | 39.88 t/s | **57.78 t/s** | **+61.0%** | **+44.9%** |
| **4,039 tok 完整响应耗时** | 6.715 s | 6.598 s | **4.183 s** | **-37.7%** (-2.53 s) | **-36.6%** (-2.42 s) |
| **SSE 首字延迟 TTFT（444 / 1,843 / 5,869 tok）** | 1.24 / 2.50 / 7.59 s | 1.22 / 2.49 / 7.56 s | **0.77 / 1.98 / 5.06 s** | **-38% / -21% / -33%** | **-37% / -21% / -33%** |
| **双槽并发总耗时（2 × 1,843 tok）** | 6,445.8 ms | 6,414.2 ms | **4,774.7 ms** | **-25.9%** | **-25.6%** |
| **全程最低空闲显存（GPU0 / GPU1）** | 373 / 830 MiB | 371 / 828 MiB | **454 / 912 MiB** | **+81 / +82 MiB 余量** | **+83 / +84 MiB 余量** |

独立的 KLD 质量对照使用相同量化权重，以关闭 FlashAttention + `F16` KV 的原版作为参考基准。Decode 两行各覆盖 1 个 chunk，Prefill 覆盖 3 个 chunk。

| 批大小 | 计分位置数 | 原版平均 KLD | `v3` | **PascalForge `v0.1`** | **`v0.1` 减原版** |
|---|---:|---:|---:|---:|---:|
| `M=1` | 1,023 | 0.06333 | 0.04666 | 0.04695 | −0.01638 |
| `M=2` | 1,023 | 0.04294 | 0.05135 | 0.05129 | +0.00834 |
| `M=256` | 3,069 | 0.10129 | 0.10129 | 0.10674 | +0.00545 |

在 `M=1` 下，平均 PPL 从 `235.47` 升至 `237.32`；在 `M=256` 下，99.9% 分位 KLD 从 `3.190` 升至 `4.232`，最大单点 KLD 从 `4.353` 升至 `10.945`。这些小样本不足以断言通用模型质量。完整数据与消融分析见[历史基准报告](benchmarks/BENCHMARK-REPORT.md)和 [`v0.1.3` 验证与消融报告](benchmarks/RELIABILITY.md)。

## 核心改动

全部改动严格限定在 `ggml/src/ggml-cuda/` 目录下（`b13681` 独立完整补丁共 17 个文件：14 个修改 + 3 个新增）：

1. **Pascal `sm_61` CUDA Graphs 解锁（`ggml-cuda.cu`）** — *适用于符合条件的 `sm_61` 计算图*
   - 当编译包含 `sm_61` SASS 时，为 Pascal GP10x（`sm_61`）解锁 CUDA Graph 重放，保留上游全部逐算子兼容性检查、MoE 同步回退与形状变化重建逻辑。
   - 在稳定计算图上可显著降低内核启动开销（历史版本对比中同时包含 MoE 分块改动；独立消融数据见 [RELIABILITY.md](benchmarks/RELIABILITY.md)）。
   - 运行时可设置 `GGML_CUDA_DISABLE_GRAPHS=1` 关闭。

2. **Pascal 原生 `Q8_0` FlashAttention（`fattn-tile-dp4a-sm61.cuh`、`fattn.cu`）** — *`D=256`（`GQA % 2 == 0`）与 `D=512`（`GQA % 8 == 0`），`Q8_0` KV Cache*
   - 将 `need_f16_K = false; need_f16_V = false;`——彻底消除上游 `flash_attn_tile` 每层将 `Q8_0` 反量化为 `F16` 的临时显存缓冲与显存往返带宽。历史离线峰值显存变化为 GPU0 `-90 MiB`、GPU1 `+4 MiB`。上述计时均为 `Q8_0` 路径之间的对比。
   - **非对齐偏移视图**：在 `sm_61` 上必要时自动走同流临时对齐中转（含回退路径）；正常 16 字节对齐输入零开销直通原路径。
   - **Prefill**：对 `Q` 做临时量化，采用 `D=256` lane-owns-row `__dp4a` 核函数与 `D=512` 双 warp D-split 35.1 KiB 共享内存核函数，并支持全 `-inf` mask 块加载前预跳过（较原版快 **2.15×–3.40×**，较 `v3` 快 **2.19×–3.29×**）。`v0.1.4+` 新增可选高精度模式 `GGML_CUDA_SM61_FA_HIGH_PRECISION=1`（固定比例双项残差 DP4A `d_lo = d_hi / 254`，`D=512` 采用 `2×8` D-split），单算子 RMS 误差降低约 250×，在稠密模型 Gemma 4 E4B 上以 `−0.3%`～`−1.6%` 预填充代价使实测 KLD 接近上游 `fattn-tile` 水平（26B 长上下文 `D=512` 下为 `−1.9%`～`−12.6%`）。
   - **Decode（`nq = 1, 2`）**：寄存器内保持**纯 FP32 `Q`** 并直读原生 `Q8_0` K/V，配合 `D=512` 四行 butterfly 归约（较原版快 **2.21×–4.27×**，实测形状下相对纯 FP32 参考误差 `rel_l2 <= 2e-6`）。

3. **`Q4_0` MMQ / MoE 与 MMVQ 优化（`mmq.cuh`、`mmq-vec-dot.cuh`、`mmq-config-pascal-dp4a.cuh`、`mmq.cu`、`mmvq.cu`）**
   - 在 `sm_61` MoE 上启用 `rows_innermost` 分块遍历，保护 2 MiB L2 热点专家激活值。
   - 向量化 `int4` `tile_y` / `y1_prefetch`（`J >= 16`）与零溢出两档 `Q4_0` DP4A 寄存器分块，在 `sm_61` 上将 `J = 8, 16, 24` 占用率提至 `3`；`sm_62` 编译目标保持上游 MMQ 启动边界。
   - `K` 维感知的 MoE 扩宽（`ne02 >= 32 && ne00 >= 1408`）+ 面向 Gemma 4 26B `Q4_0` 专家的 GPU 侧 8/16/24/32 有效列宽分组派发（可通过 `GGML_CUDA_DISABLE_SM61_MOE_TILES=1` 关闭）。
   - `MMVQ_PARAMETERS_PASCAL_DP4A`（同时涵盖 `sm_62`）下 `Q4_0` `rows_per_block = 8`（`ncols_dst = 1` 与 `mul_mat_vec_q_moe`）和 `4`（`ncols_dst = 2`）。`v0.1.3` 补齐了尾块真实行数边界保护，`v0.1.4` 进一步精简为单循环 `max_row` 尾行钳制（无 K-loop 复制）并保留对齐 `Q4_0` 的 `full_rows` 快速路径。

4. **`v3` Pascal 基线（`fattn-dp4a-sm61.cuh`、`lop3-sm61.cuh`、`mmq-few.cu`、`fusion.cu`、`mmq-load-tiles.cuh`、`quantize-unpack.cuh`、`vecdotq.cuh`）**
   - 随完整补丁一并提供，并补齐了多架构 fatbin 主机/设备一致性门控（`ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_DP4A` 与 `!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)`）。

---

## 补丁文件说明

根据你的源码基线任选**一组**补丁：

| 文件 | 适用基线 | 说明 |
|---|---|---|
| [`patches/pascalforge-b13681-v0.1.4.patch`](patches/pascalforge-b13681-v0.1.4.patch) | 纯净上游 `llama.cpp b13681`（`1d113fe0`） | 完整独立补丁（含 `v3` 基线、`B3` 单循环 MMVQ 钳制、`b13681` 紧凑 SRAM `Q4_0` MMQ 与双模式 `Q8_0` FA） |
| [`patches/upstream-pr-split/`](patches/upstream-pr-split/) | 纯净上游 `llama.cpp b13681`（`1d113fe0`） | 4 份相互独立、可自由叠合的补丁（`01` CUDA Graphs、`02` `Q4_0` MMVQ、`03` `Q4_0` MMQ/MoE、`04` 原生 `Q8_0` FA），零 `v3` 依赖 |

在 `PascalForge` 根目录运行 `sha256sum -c SHA256SUMS.txt` 可校验全部文件完整性。

---

## 快速开始

### 方式一：预编译开箱整合包（Windows & Linux x64，免编译、免装 3 GB CUDA Toolkit）

整合包已将官方 `llama.cpp b13681`（MIT 协议）与 PascalForge `sm_61` CUDA 后端合并打包，并内置 `setup-cuda-runtime` 脚本：如果电脑没装 CUDA 12.6–12.9 Toolkit，运行一次即可从 NVIDIA 官方 PyPI 源自动拉取并校验仅需的 3 个运行库（`cudart` / `cublas` / `cublasLt`，免装 Python），用完后完全按原版 `llama.cpp` 习惯运行，不做额外干预。

#### Windows x64（Pascal 显卡 + R580 分支或兼容驱动）

1. **下载解压**：从 [`v0.1.4` Release](https://github.com/Cerset/PascalForge/releases/tag/v0.1.4) 下载 `PascalForge-v0.1.4-b13681-win-x64-cuda12.6-sm61-full.zip`（54.0 MB）并解压。
2. **补齐 CUDA 12.6 运行库（已装 CUDA 12.6–12.9 Toolkit 可跳过）**：双击 `setup-cuda-runtime.bat`（或在 PowerShell 运行 `.\setup-cuda-runtime.ps1`，国内可加 `-CnMirror` 走清华镜像）。
3. **验证设备**（PowerShell）：

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
(Get-FileHash .\ggml-cuda.dll -Algorithm SHA256).Hash   # 应以 297DFD63 开头
.\llama-server.exe --list-devices                       # 确认出现你的 Pascal CUDA 设备
```

也可直接一行 PowerShell 自动安装：`irm https://raw.githubusercontent.com/Cerset/PascalForge/main/scripts/install.ps1 | iex`。

#### Linux x64（Ubuntu 22.04+ / glibc 2.35+，Pascal 显卡 + R580 分支或兼容驱动）

1. **下载解压**：从 [`v0.1.4` Release](https://github.com/Cerset/PascalForge/releases/tag/v0.1.4) 下载 `PascalForge-v0.1.4-b13681-linux-x64-cuda12.6-sm61-full.tar.gz` 并解压（`tar -xzf ...`）。
2. **补齐 CUDA 12.6 运行库（已装 CUDA 12.6–12.9 可跳过）**：运行 `./setup-cuda-runtime.sh`（国内可加 `--cn-mirror`）。
3. **验证设备**：

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
./llama-server --list-devices                           # 确认出现你的 Pascal CUDA 设备
```

也可直接一行命令自动安装：`curl -fsSL https://raw.githubusercontent.com/Cerset/PascalForge/main/scripts/install.sh | bash`。

看到 `CUDA0: NVIDIA ...` 即安装成功，随后按原版 `llama.cpp` 正常使用 `llama-server` / `llama-cli` / `llama-bench` 即可；跑 Gemma 2/3/4 时建议加上 `-fa on -ctk q8_0 -ctv q8_0` 启用原生 `Q8_0` FlashAttention。

> [!NOTE]
> - **已有官方 `llama.cpp b13681`？** Release 页同时提供精简插件包（`ggml-cuda.dll` 26.7 MB / `libggml-cuda.so`），直接放入已有 `b13681` 目录即可。
> - **勿配上游旧版 CUDA 12.4 `cudart`**；请使用系统 CUDA 12.6–12.9 或运行 `setup-cuda-runtime`。CUDA 12.0–12.4 或更旧 `glibc` 环境请走下方方式二。

### 方式二：一键脚本从源码编译（Windows / Linux，任意 CUDA 12.x）

**Windows（x64 Developer PowerShell for Visual Studio 2022）：**

```powershell
git clone --branch v0.1.4 https://github.com/Cerset/PascalForge.git
cd PascalForge
.\scripts\build.ps1
```

*如使用 CUDA 12.6 + MSVC 19.44 组合，可附加 `-AllowUnsupportedCompiler`；如需同时编译回归测试套件，附加 `-WithTests`；仅预检环境与补丁校验和可加 `-CheckOnly`。*

**Linux / Bash：**

```bash
git clone --branch v0.1.4 https://github.com/Cerset/PascalForge.git
cd PascalForge
./scripts/build.sh
```

*如需同时编译回归测试套件，附加 `--with-tests`；仅预检可加 `--check-only`。*

默认脚本会自动校验补丁 SHA-256、拉取 `llama.cpp b13681`、应用 `v0.1.4` 补丁并编译 `ggml-cuda`、`llama-server`、`llama-cli` 与 `llama-bench`（输出位于 `../llama.cpp/build/bin`）。

<details>
<summary>展开：环境依赖与手动分步编译命令（Windows PowerShell / Bash）</summary>

环境要求：Git、CMake 3.18+、C++17 编译器与 **CUDA 12.x**（实测版本为 CUDA `12.6.77`）。根据 [NVIDIA 兼容性指南](https://developer.nvidia.com/blog/whats-new-and-important-in-cuda-toolkit-13-0/)，R580 是最后一个支持 Pascal 的驱动分支，CUDA 13.0 起已移除 Pascal 离线编译支持（测试主机驱动为 `582.99`）。在 `b13681` 中 `GGML_CUDA_FA` 默认为 `ON`，且默认 `GGML_CUDA_FA_QUANTS` 已包含 `q8_0-q8_0`。

#### Windows（手动）

使用 **x64 Developer PowerShell for Visual Studio 2022**，确保 C++ Build Tools、Ninja、CMake 与 CUDA 均在 `PATH` 中（测试主机为 MSVC `19.44.35228` + CMake `3.31.6`）。请确认 `nvcc --version` 指向 CUDA 12.x 且包含路径中存在 `nvml.h`；若使用独立 NVML 开发包，请将其 `include` 目录加到 `$env:INCLUDE` 前部。

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
Get-Content SHA256SUMS.txt | ForEach-Object {
    $expected, $file = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256 -ErrorAction Stop).Hash -ne $expected) {
        throw "Checksum mismatch for $file"
    }
}
$pf = (Get-Location).Path
git clone https://github.com/ggml-org/llama.cpp.git ..\llama.cpp
if ($LASTEXITCODE) { throw 'Clone failed' }
Set-Location ..\llama.cpp
git checkout 1d113fe07aaf9ab8cd2348b386df10c6df711374
if ($LASTEXITCODE) { throw 'Checkout failed' }
$patch = "$pf\patches\pascalforge-b13681-v0.1.4.patch"
git apply --check $patch
if ($LASTEXITCODE) { throw 'Wrong base or conflicting changes' }
git apply $patch
if ($LASTEXITCODE) { throw 'Apply failed' }
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61-real `
    -DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_NO_VMM=ON `
    -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_FA=ON -DLLAMA_BUILD_TESTS=ON `
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_UI=OFF
if ($LASTEXITCODE) { throw 'Configure failed' }
cmake --build build --parallel 7 --target ggml-cuda llama-server llama-cli test-backend-ops llama-perplexity llama-bench
if ($LASTEXITCODE) { throw 'Build failed' }
```

优先使用 CUDA 工具链官方支持的宿主编译器版本。上述 CUDA 12.6 + MSVC 19.44 组合使用了以下额外配置参数以绕过版本校验（使用此类参数可能引入编译器兼容性风险）：

```powershell
'-DCMAKE_CUDA_FLAGS=--use-local-env -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -Xcompiler=/utf-8 -diag-suppress=177,221'
'-DCMAKE_CXX_FLAGS=/O2 /Ob2 /DNDEBUG /utf-8 /EHsc /D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH'
'-DCMAKE_C_FLAGS=/O2 /Ob2 /DNDEBUG /utf-8'
```

#### Bash（Linux / Git Bash 手动）

```bash
set -e
export CUDA_DEVICE_ORDER=PCI_BUS_ID
sha256sum -c SHA256SUMS.txt
git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp
patch="$PWD/patches/pascalforge-b13681-v0.1.4.patch"
cd ../llama.cpp
git checkout 1d113fe07aaf9ab8cd2348b386df10c6df711374
git apply --check "$patch"
git apply "$patch"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=61-real \
  -DGGML_CUDA=ON -DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_NO_VMM=ON \
  -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_FA=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF
cmake --build build --parallel 7 --target ggml-cuda llama-server llama-cli test-backend-ops llama-perplexity llama-bench
```

</details>

独立尾块测试与 `CUDA0` 全套回归的复现命令见 [验证说明](benchmarks/RELIABILITY.md)。

### 运行时开关

- `GGML_CUDA_SM61_FA_HIGH_PRECISION=1` — 开启 `sm_61` 原生 `Q8_0` FA 预填充的高精度双项残差 DP4A 模式（`v0.1.4+`）。按整数值判断（`atoi(env) != 0`），未设置或设为 `0` 时保持最高速单级 INT8 默认路径；在稠密 `D=256/512` 模型或对单算子精度敏感的场景下推荐开启。
- `GGML_CUDA_DISABLE_GRAPHS=1` — 关闭 CUDA Graphs 图重放（上游标准开关；按环境变量是否存在判断，设为 `0` 仍会禁用，移除变量并重启进程恢复默认）。
- `GGML_CUDA_DISABLE_SM61_MOE_TILES=1` — 关闭 `sm_61` 有效列宽分组 MoE 派发器，回退至 `v0.1.0` MMQ MoE 路径（按环境变量是否存在判断，移除变量并重启进程恢复默认）。
- `CUDA_DEVICE_ORDER=PCI_BUS_ID` — 多卡主机建议始终设置以固定卡序。

---

## 适用范围、已知限制与路线图

- 实际加速比取决于模型结构、量化类型、批大小与硬件配置；文中实测数据对应上述测试负载。
- **当前覆盖 `D=256 / 512`（`Q8_0` KV）**：`fattn-tile-dp4a-sm61.cuh` 目前实例化了 `D=256` 与 `D=512`（覆盖 Gemma 2/3/4 全系列）。为 Llama 3 / Qwen 2.5 & 3 / Mistral 补齐 `D=128` 留待后续版本。
- **MoE 宽度分组派发器（`mmq.cu`）**：当前保守白名单仅面向 `Q4_0`、128 选 8、`ubatch=256` 及 Gemma 4 26B 专家矩阵形状；泛化至任意 MoE 形状留待后续改进。
- **原生 `Q8_0` FA prefill 精度与开关**：[RELIABILITY.md](benchmarks/RELIABILITY.md) 的 11 段完整对照与 MoE 因果回放表明，Gemma 4 26B 上的单点 KLD 尖峰（`8.6–10.9`，上游 tile 与 `F16 KV` 同样分别出现 `8.76` 和 `7.66`）在留出 8 段上三者 Mean KLD 统计无显著差异，且在 `cb_eval` 观测路径下 MoE 路由级联贡献了主要差异（需保留观测插桩会拆解融合 `topk-moe` 的限制）；而在稠密模型 Gemma 4 E4B 上，开启 `GGML_CUDA_SM61_FA_HIGH_PRECISION=1` 可缩小单级 INT8 误差、使实测 KLD 接近上游 tile 水平（`t=+0.13`）且仅耗 `−0.3%`～`−1.6%` 预填充速度。`v0.1.4` 保留单级 INT8 为默认性能模式，并提供 `GGML_CUDA_SM61_FA_HIGH_PRECISION=1` 作为可选高精度模式。
- 实机测试环境为双 NVIDIA P104-100（`sm_61`、CUDA 12.6、Windows）。并发在线采样在不同轮次间可能产出不同文本。

## 致谢与贡献

**Cers** 为 `Cerset/PascalForge` 维护者，负责在双 P104-100 主机上主导开发方向与实机验证。

两位 AI 助手协助完成了补丁开发与验证：

- **Gemini 4 Neon** 负责 `v0.1.0` 原生 `Q8_0` FlashAttention 与矩阵内核开发、多版本回文对照基准测试及发布补丁整理。
- **GPT-6.3 Astra** 负责 `v0.1.1` CUDA Graphs 与 MoE 优化、长上下文与并发压测、偏移视图对齐修复及发布验证构建。

PascalForge 建立在 [Kenneth Perry 的 `v3` Pascal 优化](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations/tree/8d93cdca719dcb7637766148a8468ff03b262e5d)与 [ggml 作者群](https://github.com/ggml-org/llama.cpp)的 CUDA 后端之上；我们在将 `v3` 补丁适配至 `b13171` 之后再开发了 `v0.1.0`、`v0.1.1` 与 `v0.1.3`。

## 许可证与署名

本项目采用 [MIT License](LICENSE) 开源。关于 `ggml-org/llama.cpp` 与 `s1mply-parad0x1cal/llama-cpp-sm61-optimizations` 的完整署名见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
