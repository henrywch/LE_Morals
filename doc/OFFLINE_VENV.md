# 离线环境（断网 GPU 机）—— 可移植 wheelhouse 方案

> 目的：在**有代理的本机**预先把训练环境的全部依赖下成 wheel，落到共享盘
> `wheelhouse_fast/`；**断网 GPU 机**据此一键建 `.venv-fast`，**零联网、零编译**。
> 这是 [`Train_LoRA.md §0b`](Train_LoRA.md) 所述「若 GPU 机镜像不同导致共享 `.venv`
> 无法 activate」风险的**可移植兜底**：不复制解释器，只复制 wheel，在 GPU 机本地解释器上重建。

## 为什么不直接拷 `.venv`
`.venv` 内含写死的绝对路径与本机解释器/glibc 假设；GPU 机镜像稍有差异即可能 activate 失败。
wheelhouse 只是一堆 `*.whl`，在 GPU 机用其自带 `python3.12 -m venv` 重建，可移植性最好。

## 三件套（均在 `scripts/`）
| 脚本 | 在哪跑 | 作用 |
|---|---|---|
| `build_wheelhouse_fast.sh` | **本机（有代理）** | 由 `requirements-fast.lock` 下/造出 `wheelhouse_fast/`（纯 wheel） |
| `verify_wheelhouse_fast.sh` | **本机** | 临时 venv `--no-index` 干装一遍，证明 wheelhouse 完整、可离线安装 |
| `build_venv_fast.sh` | **GPU 机（断网）** | 由 `wheelhouse_fast/` 建 `.venv-fast` 并做 import 冒烟测试 |

`requirements-fast.lock` = 已验证可用的训练环境（`.venv`）的精确 `pip freeze` 闭包，**已提交**（可复现）。
`wheelhouse_fast/` 体量数 GB，**已 gitignore**。

## 用法
```bash
# ── 本机（有代理）──
bash scripts/build_wheelhouse_fast.sh      # -> wheelhouse_fast/ (纯 .whl)
bash scripts/verify_wheelhouse_fast.sh     # 干装验证：PASS 才发车

# ── GPU 机（断网，共享盘可见同路径）──
bash scripts/build_venv_fast.sh            # -> .venv-fast/（python3.12 重建）
source .venv-fast/bin/activate
bash train/lora_sft.sh                      # 离线默认：sdpa + DDP
```

## 关键约束（已核对）
- **平台/ABI**：wheel 为 `cp312` + `manylinux_2_28 x86_64`；GPU 机须有 **CPython 3.12** 且 **glibc ≥ 2.28**（集群镜像 2.39 ✓，与本机一致）。
- **torch 来源**：`torch==2.11.0+cu128` / `torchvision==0.26.0+cu128` 仅在 `download.pytorch.org/whl/cu128`，构建脚本已加该 index；其余走 PyPI 镜像。
- **sdist-only 包**（aliyun-python-sdk / oss2 等）：用 `pip wheel`（非 `pip download`）在本机**预先造成 wheel**，故 GPU 机不需编译；切勿加 `--only-binary=:all:`（会把这些 sdist 版本误判为「找不到」）。
- **完全离线安装**：GPU 机安装走 `pip install --no-index --find-links wheelhouse_fast`，不触网。

## 刻意不含 flash-attn / deepspeed（与 §0b 一致）
二者需在目标机按 CUDA/torch ABI **现编译**，断网机最难装，故**不入 wheelhouse**：
- flash-attn → `lora_sft.sh` 默认 `ATTN_IMPL=sdpa`（torch 内置注意力）。
- deepspeed → `lora_sft.sh` 默认 `DEEPSPEED=none`（纯 DDP；LoRA 下 base 单卡放得下，DDP 足够）。

二者**非训练必需**。若 GPU 机日后能编译，可在 `.venv-fast` 内自行 `pip install` 并改回
`ATTN_IMPL=flash_attn PACKING=true` / `DEEPSPEED=train/ds_zero2.json` 提速。

## 维护：环境变了怎么办
改动 `.venv` 后，重生成 lock 再重建 wheelhouse：
```bash
.venv/bin/pip freeze --exclude-editable > requirements-fast.lock
bash scripts/build_wheelhouse_fast.sh && bash scripts/verify_wheelhouse_fast.sh
```
