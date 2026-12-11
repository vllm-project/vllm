# 00 · 环境、版本矩阵与隔离方案

状态：**已实测确认（2026-12-12）**。

## 1. 实测环境

| 项目 | 实测值 / 命令 |
| --- | --- |
| OS | WSL2 Ubuntu 22.04，内核 `6.18.33.2-microsoft-standard-WSL2` |
| GPU | NVIDIA GeForce RTX 5060 Laptop，8151 MiB，驱动 616.56，空闲约 7899 MiB |
| CUDA Toolkit | PyTorch 自带 CUDA 13.2；运行时日志中 `/usr/local/cuda/bin/nvcc` 为 12.8 |
| Python（venv） | 3.12.16，`/home/jhb/vllm-opt/.venv` |
| Python（系统） | 3.10.12（仅用于快速检查，不用于本项目） |
| uv | 0.13.6 |
| pytest | 9.2.0（轻量 CPU 阶段唯一新增依赖） |
| vLLM 源码基线 | `4cc0dd4cb95e7cbe783e2532778520cfda95b914` |
| vLLM 已安装发行版 | `vllm 0.35.0+precompiled`（wheel 变体 cu132） |
| PyTorch / Triton | `2.14.0+cu132` / `3.8.0` |
| FlashInfer / Transformers | `0.7.6.post1` / `5.25.1` |
| Qwen3-0.6B | 完整本地模型：`/home/jhb/huggingface/Qwen3-0.6B` |
| 网络 | Hugging Face 下载不可达；改用本地完整模型目录 |

## 2. Git Worktree 隔离

```
/home/jhb/vllm-opt/
├── vllm-src/        [feature/jitserve-v1-integration]  ebaa329023  项目一
└── vllm-kv-cache/   [kv-cache-eviction]               4cc0dd4cb9  本项目
```

`git worktree list` 与 `git status --short` 已确认：本项目工作区干净、分支正确。
共享 `.git` 对象库但工作目录独立；项目一的修改不会污染项目二。

## 3. 固定版本矩阵与 cu132 的选择

| 组件 | 固定/目标值 | 阶段 |
| --- | --- | --- |
| vLLM | 0.35.0 / `4cc0dd4` | 全部 |
| PyTorch | 2.14.0 + cu132 | GPU 阶段 |
| FlashInfer | 0.7.6.post1 | GPU 阶段 |
| Triton | 3.8.0（实测） | GPU 阶段 |
| Wheel variant | `cu132` | GPU 阶段 |

**为什么不是 cu130**：该提交的 commit-scoped wheel 索引只有 cu132 变体；
`cu130/metadata.json` 返回 404，`cu132/metadata.json` 返回 200。
不要再使用 `VLLM_PRECOMPILED_WHEEL_VARIANT=cu130` 或 `--torch-backend=cu130`。

**nvcc 缺失不是阻碍**：首版只改 Python 逻辑，采用 Python-only precompiled build；
若后续改 `csrc/` 或 CUDA kernel，必须重建完整编译环境。

## 4. 分阶段安装策略

阶段 A（已完成，CPU）：只安装 pytest，策略/模拟器不导入 torch、FlashInfer 或 vLLM 编译扩展。
阶段 B（已完成，GPU）：设置 `VLLM_USE_PRECOMPILED=1`、
`VLLM_PRECOMPILED_WHEEL_COMMIT=4cc0dd4...`、`VLLM_PRECOMPILED_WHEEL_VARIANT=cu132`，
执行 `uv pip install --editable . --index-strategy unsafe-first-match
--extra-index-url https://download.pytorch.org/whl/cu132`。首次安装因
`sympy-1.14.0.data` 清理失败中止，重试后成功；日志分别保存在
`docs/gpu_install.log` 与 `docs/gpu_install_retry.log`。
`vllm download-kernels` 超过 15 分钟未结束，已停止；真实推理证明当前
precompiled build 无需补下载即可运行。

## 5. GPU 阶段验收命令（已执行）

```bash
source /home/jhb/vllm-opt/.venv/bin/activate
cd /home/jhb/vllm-opt/vllm-kv-cache
PYTHONPATH="$PWD" python - <<'PY'
import sys, torch, vllm, triton
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.eviction_policy import make_policy
print(sys.version)
print("vLLM:", vllm.__version__, vllm.__file__)
print("Torch:", torch.__version__, "CUDA:", torch.version.cuda,
      "available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("Triton:", triton.__version__)
print("BlockPool / make_policy: OK", BlockPool, make_policy)
PY
uv pip freeze > /home/jhb/vllm-opt/vllm-kv-cache/environment.freeze.txt
uv pip check
```

注意：该 precompiled build 的扩展模块名是
`vllm._C_stable_libtorch`（`_C_stable_libtorch.abi3.so`），不是 `vllm._C`；
不要把 `import vllm._C` 写入验收脚本。通过 `PYTHONPATH="$PWD"` 可确保导入
本项目 worktree 中已修改的 `block_pool.py`，而不是共享源码目录里的基线版本。

## 6. 官方安装参考

- https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/docs/getting_started/installation/gpu.cuda.inc.md
- https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/requirements/cuda.txt
- https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/pyproject.toml
- cu132 安装说明（同提交）：https://github.com/vllm-project/vllm-omni/blob/main/docs/getting_started/installation/gpu/cuda.inc.md
