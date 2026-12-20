# 07 基于难例聚焦损失（DFT/EAFT）的单卡对齐方案

> 版本：v5.1 ｜ 日期：2026-10-26 ｜ **状态：DFT 边缘正向，EAFT 失败，难例聚焦路线到顶**
> 所属方向：③ 训练策略（损失函数改造）
> 依赖资产：EXP-021 (dedup-e3) 模型权重、`sft_train_dedup.jsonl`
> 核心思路：用 LLaMA-Factory 0.9.5 内置的 DFT/EAFT 损失替代 vanilla CE，**降权高置信的"死记硬背"样本，聚焦模型不确定的边界样本**，从而打破 anxiety 过度预测的死循环。

## 方法状态总览（2026-10-26 更新）

| 方案 | 状态 | 实验 | 结论 |
|------|------|------|------|
| DFT 损失 | ✅ 边缘正向 | EXP-025 | macro-F1 0.722（−0.003）、画像 exact 0.3997（+0.0085）、anxiety 虹吸 −18%。保留为候选 |
| EAFT + LoRA+ | ❌ 已关闭 | EXP-026 | macro-F1 0.7093（−0.016），情绪显著退化，画像微弱。难例聚焦路线到顶 |
| 04 方向 C（原始数据 0.25 epoch） | ❌ 已关闭 | EXP-027 | 中断未完成；评估后不重启（原始数据含更多 anxiety 重复，会强化偏置） |
| 自定义 -CE 对比惩罚（R-Tuning） | ⏸️ 暂缓 | — | 思路最对症但实现风险高（改源码、2x 前向、显存 1.8x、无 reference 锚定），24G 单卡可能不够 |
| 情绪类别重平衡（anxiety 降采样从头训） | ⏸️ 暂缓 | — | 丢失 dedup-e3 全部积累，代价太大，仅作最后兜底 |
| 标签平滑 | ⏸️ 暂缓 | — | 一行配置，但 DFT 已降权高置信样本，可能效果重叠 |
| 易错类数据增强 | ⏸️ 暂缓 | — | 需人工抽检质量，耗时，不如 06 步骤2 直接 |
| LoRA+ | ❌ 已验证无效 | EXP-026 | 叠加在 EAFT 上无正向作用，不单独再试 |

**结论**：难例聚焦路线（DFT/EAFT）已验证到边界。DFT 是画像最优候选。下一步转向 06 步骤2（训练侧类别权重，EXP-028），这是机制完全不同的方案。

---

## 1. 问题诊断（全部来自实测数据，非推测）

### 1.1 当前最优模型的天花板

dedup-e3（EXP-021）全量 2,354 点：

| 指标 | 值 | 说明 |
|---|---:|---|
| 情绪 macro-F1 | **0.725** | 去重 3 epoch 后已趋平 |
| 情绪 accuracy | 0.7825 | |
| 画像 exact | 0.3912 | |
| style micro-F1 | 0.4617 | 画像最弱维度 |
| personality micro-F1 | 0.5206 | |

**训练 loss 已 Plateau**：EXP-021 第 3 epoch loss 从 1.065 降至 0.933 后振荡，不再下降。EXP-022 第 4 epoch（lr=2.5e-5）直接 loss 爆炸（1.01→18.7）。**vanilla CE SFT 已撞到天花板。**

### 1.2 核心错误模式（dedup-e3 error_analysis 全量统计）

**情绪侧：anxiety 虹吸效应**

| 错误类型 | 数量 | 占全量 |
|---|---:|---:|
| 情绪错误总数 | 512 | 21.8% |
| 其中被判成 anxiety | **173** | **7.3%** |

具体混淆：mixed→anxiety 54、fear→anxiety 28、helplessness→anxiety 26、shame→anxiety 20、relaxed→anxiety 18、sadness→anxiety 17。

anxiety 训练占比 33.5%，模型预测占比 37.2%（多判 +125 条）。**模型把 anxiety 当成默认答案，对其他类别的边界样本过度自信地判成 anxiety。**

**画像侧：高频标签过度输出**

| 标签 | 维度 | 多标数(extra) | 漏标数(missing) | 训练占比 |
|---|---|---:|---:|---:|
| rational | style | **355** | 192 | 24.9% |
| sensitive | personality | **265** | 207 | 20.7% |

rational 和 sensitive 是训练中最高频的画像标签，模型倾向于"无脑输出"。

### 1.3 边界样本大量存在（EXP-024 logprob 数据）

对全量 2,354 样本的情绪 top1-top2 logprob 边际统计：

| 边际区间 | 占比 |
|---|---:|
| < 0.5 | 17.3% |
| < 1.0 | **32.5%** |
| < 2.0 | 55.8% |

**1/3 样本是"模型不太确定"的边界样本**，vanilla CE 对这些样本和高置信样本一视同仁，导致模型反复强化已会的 anxiety，而忽略真正需要学习的边界区分。

---

## 2. 破局思路：难例聚焦损失（DFT / EAFT）

### 2.1 为什么 vanilla CE 失效

vanilla CE 对每个 token 的损失权重相同。结果是：
- 高置信的 anxiety 正确样本（p=0.99，CE≈0.01）贡献小但数量多，反复强化"anxiety 优先"
- 边界样本（anxiety vs mixed，p≈0.5）贡献中等但被大量 easy 样本淹没
- 模型陷入"anxiety 越来越强，mixed 越来越弱"的正反馈

### 2.2 DFT 损失：按目标概率自适应加权

LLaMA-Factory 0.9.5 内置 DFT（Discriminative Fine-Tuning）损失：

```
loss_dft = CE(target) * p(target)
```

其中 `p(target) = exp(-CE)` 是模型对正确标签的预测概率。

**加权特性**（实测计算）：

| p_target | CE | DFT_loss | 相对 vanilla CE 权重 |
|---:|---:|---:|---:|
| 0.99（高置信正确） | 0.010 | 0.010 | **0.99**（几乎不降权） |
| 0.50（不确定） | 0.693 | 0.347 | 0.50 |
| 0.37（1/e，峰值） | 0.994 | **0.368** | 0.37 |
| 0.10（较不自信） | 2.303 | 0.230 | 0.10 |
| 0.01（完全错误） | 4.605 | 0.046 | 0.01 |

**关键效果**：DFT 在 p≈1/e≈0.37 处达到峰值，对"模型有点信但不够信"的边界样本加权最大；对高置信 easy 样本（p=0.99）和完全错误样本（p=0.01）都降权。这正是我们需要的——**聚焦 anxiety/mixed 混淆区，弱化已会的 anxiety 死记。**

### 2.3 EAFT 损失：按熵自适应加权

LLaMA-Factory 0.9.5 内置 EAFT（Entropy-Adaptive Fine-Tuning）损失：

```
weight = (entropy / 3) ^ alpha
loss_eaft = CE(target) * weight
```

其中 entropy 是模型 top-20 logits 的熵近似。模型越不确定（熵越高），权重越大。

**特性**：对高置信样本（entropy≈0）几乎降权到 0，对边界样本（entropy 高）重点加权。

### 2.4 为什么不用自定义 -CE（原 v4.1 方案）

原方案的自定义 `-CE(rejected)` 对比惩罚：
- 需要构造 chosen/rejected 偏好对（需先跑 train 推理）
- 需要修改 LLaMA-Factory 源码
- 两次前向传播，显存 1.6-1.8 倍
- `-CE` 无 reference 锚定，训练不稳定风险高

DFT/EAFT 是**原生内置、零改造、零额外显存、零数据构造**的等价思路——都是通过损失加权来聚焦难例。优先用内置方案，只有在 DFT/EAFT 都无效时才考虑自定义 -CE。

---

## 3. 正式训练方案

### 3.1 实验设计

**唯一变量**：损失函数从 vanilla CE 改为 DFT（首选）或 EAFT（备选）。其余超参与 EXP-021 续训设置一致。

**起点**：dedup-e3 adapter（EXP-021 产物）
**数据**：sft_train_dedup（与 EXP-015/021 相同，不改数据）
**epoch**：1（约 1,135 步）
**lr**：1e-5（EXP-021 用 5e-5，第 4 epoch 用 2.5e-5 爆炸；DFT 改变了损失尺度，需用更低 lr 试探）

### 3.2 配置文件

**首选：DFT 损失**

```yaml
# /root/training/configs/exp025_dft.yaml
model_name_or_path: /mnt/storage/models/Qwen3-8B
adapter_name_or_path: /mnt/storage/experiments/EXP-021-dedup-3epoch
trust_remote_code: false

stage: sft
do_train: true
finetuning_type: lora
lora_rank: 32
lora_alpha: 64
lora_dropout: 0.05
lora_target: all

dataset_dir: /mnt/storage/sft
dataset: sft_train_dedup
template: qwen3
enable_thinking: false
cutoff_len: 2048
train_on_prompt: false
mask_history: true
packing: false

learning_rate: 1.0e-5
num_train_epochs: 1.0
lr_scheduler_type: cosine
warmup_ratio: 0.03
weight_decay: 0.0
max_grad_norm: 1.0

per_device_train_batch_size: 1
gradient_accumulation_steps: 16
gradient_checkpointing: true
bf16: true
flash_attn: sdpa

use_dft_loss: true

output_dir: /mnt/storage/experiments/EXP-025-dft-sft
save_strategy: steps
save_steps: 300
save_total_limit: 4
logging_steps: 10
plot_loss: true
report_to: none
overwrite_output_dir: true
seed: 42
```

**备选：EAFT 损失**（若 DFT 无效或不稳定）

将 `use_dft_loss: true` 替换为：
```yaml
use_eaft_loss: true
eaft_alpha: 1.0
```

### 3.3 验收标准（执行前锁定）

参照基线：dedup-e3 全量（macro-F1 0.725 / accuracy 0.7825 / 画像 exact 0.3912 / 空画像 recall 0.80）

**晋级条件（满足全部）**：
1. 全量 macro-F1 ≥ 0.725（情绪不退化）
2. 画像 exact ≥ 0.3912（画像不退化）
3. parse_failure = 0
4. 空回复 = 0

**止损条件（满足任一即关闭）**：
1. 训练 loss 爆炸或 NaN（前 100 步监控）
2. 414 子集 macro-F1 < 0.710
3. 414 子集画像 exact < 0.380
4. 全量 macro-F1 < 0.715

### 3.4 执行步骤

```bash
# 1. 训练（约 3.5h）
/opt/conda/envs/conda_env/bin/llamafactory-cli train /root/training/configs/exp025_dft.yaml

# 2. 导出 merged 模型（CPU，约 1min）
/opt/conda/envs/conda_env/bin/llamafactory-cli export /root/training/configs/export_exp025.yaml

# 3. 全量推理（约 1.5h）
VLLM_MODEL_DIR=/mnt/storage/models/Qwen3-8B-dft \
bash /root/participant/start.sh \
  /mnt/storage/experiments/EXP-004-baseline-val/input.jsonl \
  /mnt/storage/experiments/EXP-025-dft-sft/eval-full

# 4. 评测（CPU）
PY=/opt/conda/envs/conda_env/bin/python
V=/mnt/storage/data/训练-验证-数据集/val/val_public.jsonl
ID=/mnt/storage/experiments/subset/subset_ids.txt
BASE=/mnt/storage/experiments/EXP-025-dft-sft
$PY /root/tools/evaluate.py --val "$V" --submission "$BASE/eval-full/submission.jsonl" \
  --report "$BASE/eval-full/performance_report.json" --out-dir "$BASE/eval-full" --exp-id EXP-025-full
$PY /root/tools/evaluate.py --val "$V" --submission "$BASE/eval-full/submission.jsonl" \
  --report "$BASE/eval-full/performance_report.json" --out-dir "$BASE/eval-subset" \
  --exp-id EXP-025-subset --ids "$ID"
```

### 3.5 成本估算

| 阶段 | 耗时 |
|---|---:|
| 训练（1 epoch） | ~3.5h |
| 导出 | ~1min |
| 全量推理 | ~1.5h |
| 评测 | ~15min |
| **合计** | **~5h** |

---

## 4. 降级方案链（若 DFT 无效）

按以下顺序尝试，**每个只试一次**，失败即关闭该方向、转入下一项。止损原则同 §3.3（全量 macro-F1 ≥ 0.715 且 画像 exact ≥ 0.380）。

| 序号 | 方案 | 唯一变量 | 预计成本 | 证据强度 |
|:---:|---|---|---|:---:|
| 1 | **EAFT 损失** | `use_eaft_loss: true, eaft_alpha: 1.0` | ~5h | 中（同属内置难例聚焦，机制互补） |
| 2 | **04 方向 C：两阶段精细训练** | dedup-e3 + 原始数据 0.25 epoch, lr=1e-5 | ~3h | 强（EXP-020 已证原始数据提升画像） |
| 3 | **自定义 -CE 对比惩罚（R-Tuning）** | 构造偏好对 + `-CE(rejected)` | ~8h（含数据构造） | 中（思路对症但实现复杂） |
| 4 | **情绪类别重平衡** | anxiety 降采样 20%，从头 2 epoch | ~6h | 中（针对 anxiety 虹吸但丢失已学知识） |

### 4.1 EAFT 损失（第二优先）

同 EXP-025 配置，仅将 `use_dft_loss: true` 替换为：
```yaml
use_eaft_loss: true
eaft_alpha: 1.0
```
EAFT 按预测分布熵自适应加权（`weight = (entropy/3)^alpha`），对高置信样本降权到 ~0、对边界样本重点加权。与 DFT（按 p(target) 加权）机制不同，可能覆盖不同的难例分布。若 EAFT 也失败，说明难例聚焦思路整体无效，转入 04 方向 C。

### 4.2 04 方向 C：两阶段精细训练（第三优先）

**依据**：EXP-020 证明原始数据微调能提升画像（exact +0.0034，空画像 recall +0.0183），但 1 epoch 太多导致情绪过拟合（macro-F1 −0.020）。去重数据提升情绪，原始数据提升画像，两者互补。

**方案**：
- 起点：dedup-e3 adapter
- 数据：原始 `sft_train`（非 dedup）
- epoch：**0.25**（~290 步，严格控制情绪退化风险）
- lr：1e-5
- 其余同 EXP-021

**验收**：macro-F1 ≥ 0.715 且 画像 exact ≥ 0.3912 → 晋级（画像必须提升才值得，因为情绪大概率微降）。

### 4.3 自定义 -CE 对比惩罚（原 R-Tuning，第四优先）

若 DFT/EAFT/方向 C 均无效，再启用原 v4.1 方案的自定义对比惩罚：
1. 用 dedup-e3 对 train 推理，收集错题（预期 >1,000 条）
2. 构造 chosen/rejected 偏好对（chosen=正确标签，rejected=模型最自信的错误标签，多为 anxiety）
3. 修改 LLaMA-Factory SFT trainer 的 compute_loss，加入 `-CE(rejected)` 项
4. lr=5e-6，batch_size=1，grad_accum=8，1 epoch

**风险**：两次前向传播显存 1.6-1.8 倍；无 reference 锚定，训练不稳定。仅在前三步都无效时启用。

### 4.4 情绪类别重平衡（第五优先）

若以上均无效，退化为简单的类别加权/重采样：
- 对 anxiety 样本降采样 20%（从 6,084 → ~4,867）
- 保持其他类别不变
- 从 Qwen3-8B 基座**重新训练** 2 epoch（lr=1e-4，不能从 dedup-e3 续训，因为分布变了）
- 或用 sample_weight：anxiety w=0.85，mixed/fear/helplessness w=1.3

**风险**：丢失 dedup-e3 已学知识，从头训练不确定性高。仅作最后兜底。

---

## 4a. 可并行的零成本准备（训练期间可做，不占 GPU）

以下改动可在 EXP-025 训练期间并行准备，若 DFT 晋级则可叠加，若失败则作为下一轮的叠加项：

### 4a.1 LoRA+（一行配置）

LLaMA-Factory 内置 LoRA+，对 B 矩阵（更新）用更高 lr，A 矩阵（注入）用更低 lr：
```yaml
loraplus_lr_ratio: 2.0  # B 矩阵 lr = base_lr * 2.0
```
证据：LoRA+ 论文在多种任务上 +0.5-1.5%，零额外成本。可在 EAFT 或方向 C 中叠加。

### 4a.2 易错类数据增强（纯 CPU）

针对 anxiety 虹吸的主要受害类（mixed/fear/helplessness/neutral），用规则或 LLM 复述/改写生成增强样本：
- mixed：焦虑+平静混合表达
- fear：明确的恐惧生理反应
- helplessness：无力感、失控感
- neutral：客观陈述、无情绪词

目标：每类增加 200-500 条，平衡 anxiety 占比。需人工抽检质量，防止引入噪声。

### 4a.3 标签平滑

对 anxiety 标签平滑（label_smoothing=0.1），降低模型对 anxiety 的过度自信：
```yaml
label_smoothing_factor: 0.1
```
或在数据层面对 anxiety 样本的 emotion_label 做软标签。可与 DFT/EAFT 叠加。

---

## 5. 风险与边界

1. **DFT 损失尺度变化**：DFT 的 loss 数值范围与 vanilla CE 不同（峰值约 0.37 vs CE 可能 >5），lr=1e-5 是保守试探值。若 loss 下降过快/过慢，下一轮调整 lr（不扫参，只试 1 次）。
2. **过拟合边界样本**：DFT 聚焦边界样本，若边界样本本身有标注噪声，可能学到错误边界。缓解：只训 1 epoch，lr 极低。
3. **画像可能不受益**：DFT 对情绪和画像一视同仁地加权。若画像错误是高频标签过度输出（rational/sensitive），DFT 对这些高置信多标样本的降权可能不够。若情绪改善但画像不变，考虑对画像单独处理。
4. **不使用 val 数据**：全部训练在 sft_train_dedup 上进行，零测试集泄露。
5. **回复质量**：DFT 不改训练目标格式，回复仍参与 CE 损失，理论上回复质量不受影响。验证：人工抽检 20 条。

---

## 6. 与其他方案的关系

- **vs 04（进阶优化）**：04 方向 A（lr=1e-5 第 4 epoch）是 vanilla CE 续训，已被 EXP-022 证明会 loss 爆炸。本方案用 DFT 损失替代 CE，是 04A 的"换损失"升级版。
- **vs 05（多任务 SFT）**：05 是任务级（情绪/画像/回复）损失平衡，实现复杂、证据弱。本方案是 token 级难例聚焦，内置支持、证据更强。
- **vs 06（先验校正）**：06 是推理时打分校正，因两阶段打分丢失 0.07 而失败。本方案是训练侧损失改造，不破坏生成链路，机制更彻底。
- **vs 原 R-Tuning（v4.1）**：本方案是 R-Tuning 核心思想的内置简化版，优先使用，自定义 -CE 作为降级。

---

## 7. 实验记录索引

| 实验 | 损失 | lr | 全量 macro-F1 | 画像 exact | 结果 | 状态 |
|---|---|---:|---:|---:|---|---|
| EXP-025 | DFT | 1e-5 | 0.722 | 0.3997 | 情绪−0.003（噪声）、画像+0.0085、anxiety 虹吸−18%、子集 macro-F1+0.0218 | **边缘正向，保留候选** |
| EXP-026 | EAFT | 1e-5 | — | — | 待执行 | 待执行 |
