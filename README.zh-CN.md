# PascalForge

[English](README.md) | 简体中文

面向 **NVIDIA Pascal（`sm_61`）** 老显卡的 [llama.cpp](https://github.com/ggml-org/llama.cpp) CUDA 加速补丁与预编译包（支持 GTX 1050–1080 Ti、P104-100、P106-100、P4/P40、Titan Xp；不支持 P100 `sm_60` 或 RTX 卡）。

当前 **`v0.1.4`** 基于 [`llama.cpp b13681`](https://github.com/ggml-org/llama.cpp/commit/1d113fe07aaf9ab8cd2348b386df10c6df711374)，**实测兼容稳定版 `v1.2.0 (b13368)` ~ `b13681`**，已通过无过滤 `CUDA0` **25,561 / 25,561** 全量算子回归（仅在双 P104-100 上完成实机验证，属实验性项目）。

---

## 快速开始（免编译、免装 3 GB CUDA Toolkit）

需要 NVIDIA R580 分支或兼容 Pascal 的显卡驱动。若本机没有 CUDA 12.6–12.9 运行库，脚本会自动从 NVIDIA 官方 PyPI 只拉取必需的 3 个运行库（`cudart` / `cublas` / `cublasLt`，SHA-256 校验，免 Python）。

### 方式 A：已有 `llama.cpp`？进目录粘贴一行直接打补丁

**Windows（PowerShell，先 `cd` 到你的 `llama.cpp` 目录）：**
```powershell
irm https://raw.githubusercontent.com/Cerset/PascalForge/main/scripts/patch.ps1 | iex
```

**Linux x64（Ubuntu 22.04+ / glibc 2.35+，先 `cd` 到你的 `llama.cpp` 目录）：**
```bash
curl -fsSL https://raw.githubusercontent.com/Cerset/PascalForge/main/scripts/patch.sh | bash
```

> 自动备份原 `ggml-cuda`、原地打补丁、处理旧版 CUDA 12.4 冲突并跑 `--list-devices` 验收；若旧版 ABI 不兼容会自动回滚。空目录运行则自动下整套整合包。国内拉运行库可前加 `$env:PASCALFORGE_CN_MIRROR='1'; `（Win）或 `PASCALFORGE_CN_MIRROR=1 `（Linux）走清华源。

### 方式 B：直接下载预编译完整整合包

前往 [**`v0.1.4` Release**](https://github.com/Cerset/PascalForge/releases/tag/v0.1.4) 下载解压即用（同页也提供精简插件包）：
- **Windows x64**：`PascalForge-v0.1.4-b13681-win-x64-cuda12.6-sm61-full.zip`（54 MB）— 缺 CUDA 12.6+ 双击 `setup-cuda-runtime.bat`
- **Linux x64**：`PascalForge-v0.1.4-b13681-linux-x64-cuda12.6-sm61-full.tar.gz`（52 MB）— 缺 CUDA 12.6+ 运行 `./setup-cuda-runtime.sh`

### 验证与使用
运行 `.\llama-server.exe --list-devices`（Linux 为 `./llama-server --list-devices`）看到 `CUDA0: NVIDIA ...` 即生效，之后**完全按原版 `llama.cpp` 正常使用**；跑 Gemma 2/3/4 建议附加 `-fa on -ctk q8_0 -ctv q8_0` 启用原生 `Q8_0` FlashAttention。

---

## 实测加速（双 P104-100 · Gemma 4 26B QAT Q4_K_XL · Q8_0 KV）

| 指标 | 原版上游 | **PascalForge** | 提升 |
|---|---:|---:|---:|
| **`b13681` `pp2048` / `tg128`（`d=0`）** | — | **1,349 t/s · 61.3 t/s** | — |
| **`b13681` 长上下文 `pp2048` / `tg128`（`d=16K`）** | — | **826 t/s · 52.1 t/s** | — |
| **4,039 tok 提示词预填充耗时**（历史 `b13171` 对照） | 5,848 ms | **3,643 ms** | **-37.7%** |
| **4,039 tok 解码速度**（历史 `b13171` 对照） | 35.89 t/s | **57.78 t/s** | **+61.0%** |
| **32K 双槽并发总耗时**（历史 `b13171` 对照） | 6,446 ms | **4,775 ms** | **-25.9%** |

完整基准、25,561 项算子回归与 KLD 精度分析见 [RELIABILITY.md](benchmarks/RELIABILITY.md)、[BENCHMARK-REPORT.md](benchmarks/BENCHMARK-REPORT.md) 与 [CHANGELOG.md](CHANGELOG.md)。

---

## 核心优化（全部限定在 `ggml/src/ggml-cuda/`）

1. **原生 `Q8_0` FlashAttention（`D=256/512`，覆盖 Gemma 2/3/4）**：直读 `Q8_0` KV 消除上游每层 `Q8_0 → F16` 临时缓冲与显存往返；Decode 保持精确 FP32 `Q`，Prefill 采用 DP4A（`v0.1.4` 新增可选高精度双项残差模式 `GGML_CUDA_SM61_FA_HIGH_PRECISION=1`，单算子 RMS 误差降约 250×）。
2. **解锁 Pascal `sm_61` CUDA Graphs**：保留上游全部兼容性检查，显著降低解码启动开销。
3. **`Q4_0` MMQ / MoE & MMVQ 深度调优**：适配 `b13681` 紧凑 `Q4_0` SRAM 布局（0 spill）、MoE 宽块分组派发，以及 `B3` 单循环 MMVQ 尾块越界修复。
4. **集成 `v3` Pascal 基线**：含 [Kenneth Perry `v3`](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations) 优化并补齐多架构安全门控。

## 运行时开关

| 环境变量 | 说明 |
|---|---|
| `CUDA_DEVICE_ORDER=PCI_BUS_ID` | 多卡主机建议设置以固定卡序 |
| `GGML_CUDA_SM61_FA_HIGH_PRECISION=1` | 开启高精度双项残差 `Q8_0` FA 预填充（稠密 `D=256/512` 模型推荐；默认 `0` 为最高速模式） |
| `GGML_CUDA_DISABLE_GRAPHS=1` / `GGML_CUDA_DISABLE_SM61_MOE_TILES=1` | 分别关闭 CUDA Graphs 或 MoE 宽块派发 |

<details>
<summary>从源码编译与补丁文件说明（Windows / Linux，任意 CUDA 12.x）</summary>

依赖：Git、CMake 3.18+、C++17 编译器与 **CUDA 12.x**（CUDA 13+ 已移除 Pascal 离线编译）。

```powershell
# Windows (x64 Developer PowerShell for VS 2022)
git clone --branch v0.1.4 https://github.com/Cerset/PascalForge.git
cd PascalForge
.\scripts\build.ps1                # CUDA 12.6 + MSVC 19.44 可加 -AllowUnsupportedCompiler
```

```bash
# Linux / Bash
git clone --branch v0.1.4 https://github.com/Cerset/PascalForge.git
cd PascalForge
./scripts/build.sh
```

- 完整独立补丁（基于 `b13681` `1d113fe0`）：[`patches/pascalforge-b13681-v0.1.4.patch`](patches/pascalforge-b13681-v0.1.4.patch)
- 4 份零 `v3` 依赖拆分补丁：[`patches/upstream-pr-split/`](patches/upstream-pr-split/)
- 仓库完整性校验：`sha256sum -c SHA256SUMS.txt`

</details>

---

## 致谢与许可

由 **Cers** 维护（双 P104-100 实机测试），Gemini 4 Neon 与 GPT-6.3 Astra 协助开发与验证；构建于 [llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [Kenneth Perry `v3`](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations) 之上。采用 [MIT License](LICENSE) 开源，第三方署名见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
