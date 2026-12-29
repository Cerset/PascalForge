# PascalForge

[English](README.md) | 简体中文

面向 **NVIDIA Pascal（`sm_61`）** 显卡的 [llama.cpp](https://github.com/ggml-org/llama.cpp) CUDA 加速补丁与预编译包（支持 GTX 1050–1080 Ti、P104-100、P106-100、P4/P40、Titan Xp；不支持 P100 `sm_60` 或 RTX 卡）。

**`v0.2.0`** 基于 [llama.cpp b13707](https://github.com/ggml-org/llama.cpp/commit/6db905fd7330a1684474c418282effaf8f418a6a)。Windows x64 插件在三个官方 CPU 宿主上通过了加载、推理和基准测试，分别为稳定版 `v1.2.0`（`b13368`）、`b13707` 和 `b13727`。双 P104-100、CUDA 12.6 环境下，`CUDA0` 全量测试通过 **25,630/25,630**，`HP=1` 的 FlashAttention 测试通过 **4,805/4,805**。项目仍处于实验阶段。

---

## 实测能快多少？（Windows x64 · 双 P104-100 · CUDA 12.6）

> 相比未修改原版 `llama.cpp`，PascalForge 在双卡 P104-100 上可让 Gemma 4 26B 生成提速最高 **+61%**、4K 预填充快 **37.7%**，单卡小模型开启 Pascal CUDA Graphs 解码最高 **+39%**。在此基础上，**`v0.2.0`** 进一步把双卡张量并行预填充再拉高 **+22.4%**、K-quant/IQ4/Q8 解码提速 **1.15×–1.24×**。

### 整体对比：未修改官方 `llama.cpp`（历史 `b13171` 实测）

| 场景 | 官方原版 `llama.cpp` | **PascalForge** | 提升 |
|---|---:|---:|---:|
| **Gemma 4 26B 生成速度**（4K 上下文，双卡 `K8V8`）¹ | `35.89 t/s` | **`57.78 t/s`** | **+61.0%** |
| **Gemma 4 26B 4K 预填充耗时**（双卡 `K8V8`）¹ | `5,848 ms` | **`3,643 ms`** | **快 37.7%**（省 2.2s） |
| **Gemma 4 26B 6K 长上下文推理**（预填充 / 生成，离线）¹ | `802` / `35.5 t/s` | **`1,097` / `55.3 t/s`** | **+36.7% / +55.6%** |
| **`Qwen3-0.6B` 单卡生成**（开启 Pascal CUDA Graphs）² | `123.35 t/s` | **`171.64 t/s`** | **+39.2%** |
| **`Q8_0` FlashAttention 核心算子**（`D=256` 解码 / 预填充）¹ | `0.205` / `5.067 ms` | **`0.048` / `1.489 ms`** | **4.27× / 3.40×** |

### `v0.2.0` 新增增量增益（对照优化前 `b13707` 基线 `be3c4e0`）

| `v0.2.0` 新增优化 | 优化前 `be3c4e0` | **PascalForge `v0.2.0`** | 增益 |
|---|---:|---:|---:|
| **双卡张量并行 `-sm tensor` 预填充**（Gemma 4 26B `K8V4`，`0K` / `32K`）³ | `490.7` / `310.0 t/s` | **`600.4` / `352.2 t/s`** | **+22.4% / +13.6%** |
| **双卡直连 P2P AllReduce 带宽**（每卡另省 32 MiB 显存）³ | `0.77 GB/s`（主机中转） | **`1.15 GB/s`**（直连 P2P） | **1.49×** |
| **K-quant / IQ4 / Q8 大矩阵解码**（`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4`）³ | 单行 MMVQ | 多行 `rpb=4` | **1.15×–1.24×** |
| **Gemma 4 26B `F16` KV 长上下文解码**（`16K` / `32K`）⁴ | `50.45` / `43.95 t/s` | **`51.58` / `45.90 t/s`** | **+2.2% / +4.4%** |
| **视觉 `CONV_2D` · 扩展 `FA`（`D=64`/奇 GQA）· MoE**⁴ | 原路径 | `sm_61` 专用路径 | **最高 2.01× · 4.03× · 1.89×** |

> ¹ 历史 `b13171` 相对未修改原版 `llama.cpp` 的回文对照实测（未在 `b13707` 重跑，详见 [BENCHMARK-REPORT.md](benchmarks/BENCHMARK-REPORT.md)）。² 历史 `b13171` CUDA Graphs 开关消融（[RELIABILITY.md](benchmarks/RELIABILITY.md)）。³ 最终发布版 `v0.2.0` DLL（`e37b7fe`，`ed2c6e16…`）对照优化前 `be3c4e0`。⁴ 内部快照 `5cf5a7a` 对照 `be3c4e0`，仅代表该快照。

<details>
<summary>查看完整回归数据与 KV 缓存质量说明（KLD / PPL）</summary>

- **解码与小模型无回退核验（`e37b7fe` 对照 `be3c4e0`）**：
  - Gemma 4 26B QAT `-sm tensor` `K8V4` `tg128`（`0K` / `32K`）：`58.25 → 58.31 t/s`（`+0.10%`），`50.47 → 50.47 t/s`（`-0.01%`）
  - Gemma 4 26B QAT `-sm layer` `K8V4` `tg128`（`0K` / `32K` / `64K`）：`61.64 → 61.71`（`+0.11%`），`50.34 → 50.60`（`+0.50%`），`43.86 → 44.11 t/s`（`+0.57%`）
  - `Qwen3-0.6B`（`Q4_K_M`，`K8V8`，单卡，`pp512` / `pp2048` / `tg128`，`0K–16K`）：**9/9 全项正增益**（`+0.13% ~ +2.86%`）
  - `CONV_2D`（39 个形状，`5cf5a7a` 对照 `be3c4e0`）：`0.996×–2.007×`
- **KV 缓存质量**（Gemma 4 26B 三段 KLD，对照历史 `b13603` F16 参考 logits，`HP=0`，与 `be3c4e0` 汇总指标一致）：
  - `F16`：`PPL 58.921`，平均 KLD `0.1020`，Top-1 `88.24%`
  - **推荐默认 `K8V8`**：`PPL 60.734`，平均 KLD `0.1178`，Top-1 `87.26%`
  - 可选省显存 `K8V4`：`PPL 61.161`，平均 KLD `0.1964`，Top-1 `82.63%`
- 完整测试参数与结果见 [v0.2.0 变更记录](CHANGELOG.md#v020)。

</details>

---

## 快速开始（免编译、免装 3 GB CUDA Toolkit）

需要 NVIDIA R580 分支或兼容 Pascal 的驱动。若本机缺少 CUDA 12.6–12.9 运行库，脚本会首次自动从 NVIDIA 官方 PyPI 下载约 415 MB（Linux 约 376 MB，仅一次）并只提取必需的 3 个运行库（`cudart` / `cublas` / `cublasLt`，SHA-256 校验，免 Python）。

### 方式 A：为已有的 `llama.cpp` 安装插件

**Windows（PowerShell，先 `cd` 到你的 `llama.cpp` 目录）：**
```powershell
irm https://raw.githubusercontent.com/Cerset/PascalForge/v0.2.0/scripts/patch.ps1 | iex
```

**Linux x64**（Ubuntu 22.04+ / glibc 2.35+）。先确认 Release 附有对应的 Linux 压缩包，再进入 `llama.cpp` 目录运行。Linux CI 检查 `b13368` 和 `b13707` 的动态链接，尚未完成 Linux GPU 实测。
```bash
curl -fsSL https://raw.githubusercontent.com/Cerset/PascalForge/v0.2.0/scripts/patch.sh | bash
```

> 原地安装会备份已有插件。Windows 按预置哈希校验 v0.2.0 DLL，Linux 按压缩包内清单校验插件。若目录中有 `llama-server`，脚本会检查 `--list-devices`，未检测到 `CUDA0` 时尝试回滚。没有现成 `llama.cpp` 也能直接运行：空目录会原地安装完整 `b13707` 包，非空目录会自动新建 `PascalForge-v0.2.0-b13707` 子目录，不改动原有文件（若同名子目录已存在且非空则会直接中止提示）。`patch` 与 `setup-cuda-runtime` 均支持环境变量 `PASCALFORGE_CN_MIRROR=1`（清华 PyPI 镜像）与 `PASCALFORGE_PROXY=http://host:port`；Windows 下若 `curl.exe` 下载失败会自动回退到走系统代理的 `Invoke-WebRequest`。

### 方式 B：直接下载预编译完整整合包

在 [**v0.2.0 Release**](https://github.com/Cerset/PascalForge/releases/tag/v0.2.0) 中查找对应平台的完整包或插件包。
- **Windows x64**：`PascalForge-v0.2.0-b13707-win-x64-cuda12.6-sm61-full.zip`（63.5 MiB）— 缺 CUDA 12.6+ 双击 `setup-cuda-runtime.bat`
- **Linux x64**：`PascalForge-v0.2.0-b13707-linux-x64-cuda12.6-sm61-full.tar.gz` — 缺 CUDA 12.6+ 运行 `./setup-cuda-runtime.sh`

### 验证与推荐参数
运行 `.\llama-server.exe --list-devices`（Linux 为 `./llama-server --list-devices`）看到 `CUDA0: NVIDIA ...` 即生效，之后按原版 `llama.cpp` 正常使用：
- **推荐默认 KV 缓存**（Gemma 2/3/4、Qwen、Llama）：`-fa on -ctk q8_0 -ctv q8_0`（`K8V8`）
- **可选省显存 KV 缓存**：`-fa on -ctk q8_0 -ctv q4_0`（`K8V4` — 约省 25% KV 显存，质量权衡见上方折叠说明）

---

<!-- FUCK ANTHROPIC -->

## `v0.2.0` 核心升级（限定在 `ggml/src/ggml-cuda/` 与 `ggml/` CMake）

1. **双卡张量并行（`-sm tensor`）AllReduce 重构（`allreduce.cu`）**：原生 16 字节 `int4` 传输、4 MiB 分块、4 槽位环、WDDM `cudaEventQuery` 预刷新，以及自动检测直连 **P2P** 内核路径（持续 `1.15 GB/s` 对比主机中转 `0.77 GB/s`，每卡另省 32 MiB 显存；直连与 `GGML_CUDA_AR_NO_P2P=1` 双路径均通过 `126/126` 逐项两卡一致校验）。
2. **原生 `sm_61` FlashAttention 全面扩展（`fattn-tile-dp4a-sm61.cuh`）**：`K8V8` / `K8V4` / `K4V4` 覆盖 `D=64/128/256/512`，新增奇数 GQA（`3/5/7/...` — Qwen2.5、Phi-4）、`mask == nullptr` 与非整倍 `n_kv`、`D=256/512` 原生 `F16` KV 解码、`D=256 HP=1` 双块占用修复（`<= 23 KiB` SMEM），全部 `788` 个自定义内核 `0 spill`。
3. **K-quant / IQ4 / Q8 多行 `MMVQ` 与 7 量化 MoE `group_tiles`**：非融合大矩阵（`m >= 4096`）与 MoE `n <= 4` 启用 `rpb=4` 边界消除，并为 `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_NL`/`IQ4_XS` 开放 MoE 宽块分组。
4. **视觉 / 多模态与边界加固**：`conv2d.cu` 针对 `sm_61` 增加 FP32 `cublasSgemm`（`1×1` 点卷积与分阈值 `im2col`），BF16 cuBLAS 阈值由 `128` 降至 `8`，`mmvf` F32 行归约严格门控到 `sm_61`，`fastdiv` 收紧至 `INT32_MAX`，并在缺少 `sm_61` 机器码构建时输出一行启动提醒。

## 运行时开关

| 环境变量 | 说明 |
|---|---|
| `CUDA_DEVICE_ORDER=PCI_BUS_ID` | 多卡主机建议设置以固定卡序 |
| `GGML_CUDA_SM61_FA_HIGH_PRECISION=1` | 开启高精度双项残差 DP4A FA 预填充（默认 `0` 为最高速模式） |
| `GGML_CUDA_AR_NO_P2P=1` | 强制回退主机内存暂存 AllReduce（用于排查或禁用直连 P2P） |
| `GGML_CUDA_DISABLE_GRAPHS=1` / `GGML_CUDA_DISABLE_SM61_MOE_TILES=1` | 分别关闭 CUDA Graphs 或 MoE 宽块派发 |

<details>
<summary>从源码编译与补丁文件说明（Windows / Linux，CUDA 12.x）</summary>

依赖：Git、CMake 3.18+、C++17 编译器与 **CUDA 12.x**（CUDA 13+ 已移除 Pascal 离线编译）。注：洁净 NVCC 编译会在 `lop3-sm61.cuh:77` 对内联 PTX 的 `tmp` 报 `#550-D` 警告，其余全部改动/新增文件 0 警告。

```powershell
# Windows (x64 Developer PowerShell for VS 2022)
git clone --branch v0.2.0 https://github.com/Cerset/PascalForge.git
cd PascalForge
.\scripts\build.ps1                # CUDA 12.6 + MSVC 19.44 可加 -AllowUnsupportedCompiler
```

```bash
# Linux / Bash
git clone --branch v0.2.0 https://github.com/Cerset/PascalForge.git
cd PascalForge
./scripts/build.sh
```

- `v0.2.0` 完整独立补丁（基于 `b13707` `6db905fd7`）：[`patches/pascalforge-b13707-v0.2.0.patch`](patches/pascalforge-b13707-v0.2.0.patch)
- 历史 `b13681` 拆分 PR 补丁（`v0.1.4`）：[`patches/upstream-pr-split/`](patches/upstream-pr-split/)
- 仓库完整性校验：`sha256sum -c SHA256SUMS.txt`

</details>

---

## 致谢与许可

由 **Cerset** 维护（双 P104-100 实机测试），Gemini 4 Neon 与 GPT-6.3 Astra 协助开发与验证；构建于 [llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [Kenneth Perry `v3`](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations) 之上。采用 [MIT License](LICENSE) 开源，第三方署名见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
