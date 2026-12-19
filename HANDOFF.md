# O1-Flash — 会话交接文档

## 0. P0 快照（2026-12-19，最新）

- **冻结 held-out**：JevBench v1.2 public hard `datasets/public/hard.jsonl`
  （111 题，MIT，sha256 `89e9e6becb33ed88c1de7d42dcc87531b2fb64cfaef4e1986faf7c37b3f80ebb`）；
  未用于训练/调参；均匀标签猜测 chance 33.62%（37.32/111）。O(1) core 用
  `--max-seq-len 16384` 读完整 state（max 15,055 bytes）。
- **hard 基线**：旧 base 20K cal 35/111 = 31.53%（ECE 0.226）；10-ckpt
  MoE 也 35/111 = 31.53%（hard 的 label set/instruction 全路由到 base）。
- **单一 fixed-CE base（成功，P0 目标 45–50%）**：
  `checkpoints/o1flash_v2_single_base_scratch.pt`，442,171 params / 1 ckpt /
  0.44M，从零 8,000 steps、batch 16、lr 1e-3、max_tok 512、16 个非 public
  label-set group、26,551 列（16,548 非 public + 10,003 banking77），
  `calibration_step` 已用 fixed CE。官方 public **56/120 = 46.67%**
  （easy 21/48、original 35/72），ECE **0.144**，p50 26.7ms（CPU torch
  2.14 环境）；hard **39/111 = 35.14%**，ECE 0.196，p50 0.202s；synthetic
  val macro 54.52%。结果：`results/jevbench/o1flash_v2_single_base_public.json`、
  `results/jevbench/hard_o1flash_v2_single_base_public.json`、
  `results/o1flash_v2_single_base_scratch.json`、
  `results/single_base_corpus_manifest.json`。
- **Stronger teacher（MoE expert KL，负结果）**：8 个可信 expert 组
  （6,997 列 soft labels，teacher top-1 vs synthetic gold ≥ 0.52）、
  alpha=0.5、从 scratch single base 暖启动 3,000 steps batch 8 lr 5e-4；
  synthetic val macro 54.52→55.12，但官方 public **44.17%（53/120）**、
  hard **34.23%（38/111）**；不采用，checkpoint 保留为证据
  `checkpoints/o1flash_v2_single_base_teacher_ft.pt`，结果
  `results/o1flash_v2_single_base_teacher_ft.json`。
  （先前从零 teacher run 在 ~step 3,200 CUDA OOM，改用暖启动完成。）
- **新增工具/功能**：`benchmarks/train_single_base.py`（多 group 单一模型
  训练，支持 `teacher.probs` KL）；`benchmarks/label_corpus_moe.py`
  （用 service-level MoE 给非 public 语料生成 soft labels）；
  `jev_service_flash.py --max-seq-len` 推理端输入窗口 override；测试
  `tests/test_single_base.py`。完整回归 **40 passed in 183s**（P0 当时）；
  加入 hard-style 实验后新增 `benchmarks/gen_hardstyle_corpus.py`、
  `tests/test_hardstyle.py` 与 `--ignore-instructions-in-groups`，完整回归
  **43 passed in 115s**。
- **完整文档**：`docs/HELDOUT_P0.md`（方法/数据/结果/解读）。
- **Hard-style 程序化语料实验（负结果，2026-12-19）**：
  `benchmarks/gen_hardstyle_corpus.py` 生成 11 个 hard 类型 family
  （train 3,960 / val 880，template-disjoint，无任何 JevBench public/hard
  state）。从 scratch single base 暖启动，混旧 16.5k + hardstyle 3,960 +
  banking77；5,000 steps batch 8 lr 5e-4 max_tok 1536、seed 2、CUDA 345 s；
  `train_single_base.py --ignore-instructions-in-groups`（mean-pool 不看
  prompt），probability 列用 exact gold distribution KL (alpha 0.5)。
  结果：synthetic hardstyle val 289/880=32.84%（scratch 288/880=32.75%），
  judge_hard 45→53.8、ambiguous 15→23.8，但 long_policy 50→41.3、trap
  50→41.3；旧 extraction val 略降。官方 public **50/120=41.67%**
  （-5.0 点；ECE 0.122），hard **40/111=36.04%**（+1 题；ECE 0.117；
  chance 33.62%）；不采用，默认仍是 scratch single base。checkpoint 保留
  `o1flash_v2_single_base_hardstyle.pt`；详见 `docs/HARDSTYLE_EXPERIMENT.md`。
- **一句话**：单一 fixed-CE 0.44M model 以 1 个 checkpoint 到 public
  46.67%（旧 base +8.3 点），但 hard 只有 35.14–36.04%（chance 33.62%）；
  public 53.33% MoE 是 task-family 开发分，程序化 hard-style 语料也无法
  让 0.44M mean-pool liquid 学会长文/多跳推理；下一步必须做更强
  teacher/cascade 或改 readout/state 的检索能力，不要再堆 public expert
  或同型模板。

## 0a. v1.1 快照（2026-12，当前）

- **核心修正**：`mt_flash/liquid_core_v2.py` 保留完整 `H_t`，chunked
  associative scan（SSD/Mamba-2 风格）支持任意 mask + selective decay；
  v1 final-state broadcast 保留在 `liquid_core.py` 供旧 checkpoint。
- **现代 trunk**：pre-norm residual + RMSNorm + optional SwiGLU FFN +
  per-proto SiLU gate；仍然没有任何 cross-token attention。
- **流式决策**：`mt_flash/streaming.py` 的 `StreamingSession` 用 running
  mean / online-softmax，把 readout 也做成 O(1)；**10,000,000 tokens
  实测 347.9 s（CPU，28.8K tok/s），state_bytes 4,292 B 全程平坦**
  （`results/long_context_10m.json`，见 `docs/LONG_CONTEXT.md`）。
- **typed heads**：mean/attention 两种 pool、ordinal Score、温度校准、
  split-conformal sets；`mt_flash/checkpoint.py` 自描述 checkpoint。
- **部署**：`benchmarks/train_o1flash.py`（训练）、
  `benchmarks/eval_o1flash.py`（评测）、`mt_flash/export_onnx.py`（固定
  schema ONNX）、`jev_service_flash.py`（`/v1/systemone`）。
- **官方 JevBench public 复测**（2026-12-04）：官方 harness
  `typesafe` adapter + 本机 `/v1/systemone`，easy+original 120/120、
  0 failed → **38.33% (46/120)**、ECE 0.38、p50 **21.3 ms**、
  schema/operational 1.0。easy 37.5%、original 38.9%；高于 head2b
  36.7%。结果：`results/jevbench/o1flash_v2_20k_public.json`。
- **校準修復**（2026-12-06）：在非 public decision corpus（排除 intent）
  擬合 subset T=5.256；corpus held-out ECE 0.269→0.053。官方 public
  重跑：**ECE 0.380→0.155**、Brier 0.932→0.737、accuracy 38.33% 不變、
  p50 14.7 ms。服務推薦 checkpoint：`o1flash_v2_distill_banking77_20k_cal.pt`。
- **Routing 修復**（2026-12-06）：合成 routing 語料（同 public 六標籤集）
  做 frozen-encoder + replay fine-tune，再套 subset 校準：官方 public
  **39.17%（47/120）**、ECE **0.202**、routing **2/12**（base 0/12）、
  p50 19.6 ms。checkpoint：`o1flash_v2_routing_frozen_500_cal.pt`。
  full fine-tune 可到 routing 3/12，但 combined 掉到 37.5%，不採用。
- **Service-level MoE（2026-12-06，目前最佳）**：base 校準模型 + routing
  expert（六個 routing 標籤時切換）。官方 public **41.67%（50/120）**、
  easy 37.5% / original 44.4%、ECE **0.146**、p50 **8.8 ms**、
  routing **4/12**。命令：
  `jev_service_flash.py --ckpt ..._20k_cal.pt --routing-ckpt ..._routing_v2_frozen_1000_cal.pt`。
  結果：`results/jevbench/o1flash_v2_moe_public.json`。
- **Tool expert（2026-12-06）**：5-tool frozen-head expert；public
  tool_selection 4/12 → **6/12**，combined 41.67% → **43.33%（52/120）**，
  ECE **0.119**，p50 22.5 ms。intent expert 是負結果（public 6/24 vs
  base 7/24），不採用。checkpoint：`o1flash_v2_tool_expert.pt`；
  官方結果：`results/jevbench/o1flash_v2_experts_public.json`。
- **Bug fix（2026-12-06）**：`decision_ce_loss` 把 probabilities 當
  logits（double-softmax）；模型飽和後梯度消失。已改為 `nll_loss(log p)`。
  同時 base option head 對新 2/5 類任務會飽和；expert 訓練加
  `--reset-head` 重初始化 readout。
- **Adequacy expert（修好後）**：reset head + max_tok 256，synthetic
  50.2% → **64.2%**；public adequacy 4/12 → **5/12**。
  四 expert MoE（base + routing + tool + adequacy）官方
  **44.17%（53/120）**、ECE **0.103**、p50 **9.1 ms**；
  easy 41.7% / original 45.8%。checkpoint：
  `o1flash_v2_adequacy_expert_v2.pt`；官方：
  `results/jevbench/o1flash_v2_experts4_public.json`。
- **Intent 仍 negative**：reset head 後 synthetic 70.5%，public 仍
  5/24（base 7/24），不採用。
- **Extraction experts v1（2026-12-19）negative**：5 個 instruction-bound
  expert（delivery/payment/priority/shirt/day）synthetic val 59–97%，但
  public 仍 7/24（29.2%，和 base 一樣），combined 53/120 不變、ECE
  0.167 更差。隨機 split 讓同模板洩漏進 val；不採用，checkpoint 已刪。
- **Extraction v2（template-disjoint，成功）**：train/val 用不同模板集，
  val 49.5/73.3/40.0/49.3/58.7%（base 36.5/33.3/25.3/16.7/20.0）。
  官方 public extraction **13/24（54.2%，原 7/24）**：delivery 4/12、
  payment 4/4、priority 2/3、shirt 0/2、day 3/3。combined
  **59/120 = 49.17%**、ECE **0.145**、p50 26.0ms；easy 25/48（52.1%）、
  original 34/72（47.2%）。checkpoint：`o1flash_v2_ext2_*_expert.pt`；
  官方：`results/jevbench/o1flash_v2_experts_ext_public.json`。
- **Intent v3（2026-12-19）**：commerce（easy 5 類）expert 1/6→3/6；
  assistant 2/6→2/6、primary 4/12→3/12 都是負結果，移除。只保留
  commerce expert（`o1flash_v2_intent3_commerce_expert.pt`）。
  官方：**61/120 = 50.83%**、ECE **0.153**、p50 **8.1ms**；easy
  27/48（56.25%）、original 34/72（47.2%）；intent 9/24（37.5%）。
  結果：`results/jevbench/o1flash_v2_experts_intent_public.json`。
- **Routing v3（全參數 fine-tune，2026-12-19）**：routing expert 改全參數
  fine-tune（1,497 合成 routing、無 replay），synthetic val 95.99%；
  官方 routing **4/12 → 7/12（58.3%）**，combined **64/120 = 53.33%**、
  ECE **0.177**、p50 **24.4ms**；easy 27/48（56.25%）、original
  37/72（51.4%）。checkpoint：`o1flash_v2_routing_v3_full.pt`；
  官方：`results/jevbench/o1flash_v2_experts_routing3_public.json`。
- **Inference 加速**：option-embedding cache 把單次 `decide` p50 從
  7.05 ms 降到 **3.78 ms**（1.9×）；MoE 官方 p50 8.8–22.5 ms。
- **架構審核**：`docs/ARCHITECTURE_REVIEW.md` — accuracy 不可能 10×，
  10× 在 latency/throughput/cost；下一步是 per-family experts + 更強
  teacher + cascade + int8。
- **测试**：`python -m pytest tests/ -q` → **36 passed in 110s**（含
  v2 per-token/streaming 8 项、conformal 3 项、ONNX 2 项、joint train 3 项、
  realistic bench 1 项）。
- **诚实边界**：10M 是记忆体/吞吐证明，不是准确率；banking77 上目前
  最强的仍是 GRU `decision_v2_gru.pt`（78.28%）。v2 streaming 从零训
  小模型（0.44M，1500 步）acc 3.67%；**GRU teacher 蒸餾 20K 步后
  v2 liquid streaming student acc 58.21%、ECE 0.099→0.062（T=1.233）**，
  streaming smoke 等價性 maxdiff 0.0、state 16,640 B、p50 7.05 ms。
  checkpoint `o1flash_v2_distill_banking77_20k.pt`。
- **streaming 等价性**：在 `o1flash_v2_stream_banking77.pt` 上，全量
  `decide` 与 chunked `stream` 的最大概率差为 **5.96e-08**；state
  17,412 bytes（含 readout 累加器），与 token 数无关。

## 0. 当前快照（2026-09-18，初建）

- 独立仓库（本地 `E:\O1-Flash`，云端 `AwareLiquid/O1-Flash`），O 系列
  ARR 的 System One 化：纯决策读出，无文本生成
- 核心：`mt_flash/`（liquid_core / decision_heads / calibration / schema
  / model / state_tokenizer / config），15 测试全过
- 定位：Jev（TypeSafe 2026-09-15）并行决策理念 × O(1) 液态状态的端侧版

## 1. 已完成（真实验证过）

| 项 | 证据 |
|---|---|
| 液态递归核独立移植（MTLNNLayerV2 数学） | `tests/test_liquid_core.py`：O(1) 状态平坦/流式前缀=全量/重置确定性/选择性衰减 init 恒等 |
| 屏蔽扫描（pad 不污染状态） | 实测：无屏蔽时信号在前 0.48 → 屏蔽后 1.0（DESIGN §7） |
| 混合读出（联合训练修复） | 联合 3 问题：纯液态 0.19-0.31 → 混合 0.73/0.81/1.0（DESIGN §7） |
| **mean-pool 读出定型（2026-09-20）** | 变体对比见 DESIGN §8：mean-pool 0.977/0.973/1.0；default 配置 dept/sev 1.0、urgent 0.992 |
| 并行决策头（每问题独立读出，无跨问题通路） | `tests/test_decision_heads.py`：问题独立性/schema 有界/置信度=峰值度 |
| 校准参考 + 联合训练循环 | `tests/test_calibration.py` + `tests/test_train.py`：Brier/ECE 手算值 + 联合训练全问题过阈值 |
| 级联路由 FastSlowRouter | `tests/test_cascade.py`：阈值分区/边界校验 |
| 分块向量化扫描（静态衰减） | `tests/test_liquid_core.py::test_chunked_scan_matches_sequential`：与顺序循环等价（T=32 内 1e-3） |
| ONNX 固定 schema 导出 | `tests/test_export_onnx.py`：onnxruntime 实际推理与 PyTorch 决策级一致 |
| 真实基准（模板改写 + 留出集） | `tests/test_realistic_bench.py`：留出组合泛化超随机基线 |
| **banking77 真实数据训练** | GPU 服务器 A100：1500 步 **23.28%** → 2 万步 **37.89%** → **20 万步 40.81%**；ECE 0.476 |
| **训练不稳定发现（2026-10-04）** | lr=3e-3 在 GPU 竞争下会**发散**：本机与服务器各复现一次"先学会（loss 4.2→4.0）再崩回随机"（acc 1.3%）；同码同 seed 在空闲 GPU 上两次成功（37.89%/40.81%）⇒ 不是环境问题，是 3e-3 的边界稳定性。**已加 `--lr`，默认改 1e-3**；重训+校准验证中 |
| **温度缩放校准（2026-10-04）** | lr=1e-3 重训 2 万步：**acc 30.23%**（稳定未崩）；**ECE 0.485 → 0.161**（T=5.04，LBFGS 拟合，改善 3×）——校准有效，O1-Flash 的输出可信度可修复 |
| **lr-精度权衡** | 3e-3 稳定时可达 37.89%/40.81% 但竞争下会发散；1e-3 稳定但平台 ~30%。**结论：用 1e-3 + 温缩放拿可信数字；追精度需 lr 调度（warmup/decay）而非裸 3e-3** |
| **lr 调度验证（2026-10-05）** | 3e-3 + warmup 500 + cosine→10%：**acc 33.28%**，全程稳定（loss 4.29→3.94 无发散）；ECE 0.469→0.161（T=4.77）。同 2 万步三方对照：flat 1e-3 **30.23%** < sched **33.28%** < flat 3e-3 幸运跑 **37.89%**（会发散不可靠）。**结论：调度修住了稳定性且找回 3 点，但 4.5M 小模型在 2 万步下调度衰减偏快；追 38%+ 需更长步数（200k 达 40.81%）** |
| **200k 长跑终值（2026-10-05）** | 调度版（3e-3 + warmup 500 + cosine） 跑满 200k 步**全程稳定无发散**：**acc 40.75%**、**ECE 0.456 → 0.127**（T=4.411）。对照：此前 flat-3e-3 幸运跑 40.81%（统计无差 ±0.06pp，但那次会发散）。**结论：lr 不稳定性在长跑尺度彻底收口，且校准后可信度更好**。checkpoint 18.2MB 已拉回本地 `checkpoints/o1flash_banking77_200k_sched.pt`（HF 上传待定） |
| 全测 | `pytest tests/ -q` → 26 passed |

## 2. 进行中 / 待办

- [ ] 真实数据决策基准（模板库仍是合成；OOV 泛化需真实票集）
- [ ] 选择性衰减的向量化扫描（当前 selective 路径仍走顺序循环）
- [ ] ONNX 导出官方部署说明（量化 int8、多平台 runtime 示例）
- [ ] 训练参考的数据管线化（无 pad 屏蔽之外的增强）
- [ ] 混合读出的消融：原始嵌入并接是否可在流式下渐进式处理（当前仅 prefill）

## 2b. 训练诊断补充（2026-09-20，另一会话 A100 通道）

- **两层隔离**：① 线性探针（bag-of-bytes→dept）acc 1.000 → 数据可分；
  ② mean-pool + 线性头 on y → dept 0.996 → **编码器携带信号**，纯液态读出
  是瓶颈（与 §1 混合读出的修复一致）。
- **线性头参考上限**：encoder + 线性头（tiny 与 default 两档）三任务全 1.0
  （default d256/4L loss 3.45→0.04）——**线性头是读出侧的能力天花板**，
  混合读出（0.73/0.81）与 option-matching（0.22/0.27）之间的差距 =
  读出机制的可改进空间。
- 结论：信号损失不在编码器（y 可分），在读出对齐；混合读出的修复方向正确。

## 3. 要避免的坑

- **状态尺寸必须与 T 无关**：任何把 h 改成含 T 维度的"优化"都是架构回归，
  `test_state_size_flat_across_context_lengths` 就是那条红线
- **问题头之间不许加注意力**：跨问题通路会破坏独立性测试，也会破坏
  "加一个问题不涨价"的成本结构
- **置信度只认峰值度**：别换成 softmax max 等未定义语义的量
- 本仓不引入 M1 依赖；数学移植逐行对照，代码独立实现
