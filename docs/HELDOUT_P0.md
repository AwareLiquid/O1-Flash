# P0：凍結 held-out、重訓單一 base（2026-12-19）

> 結論先講：**把 service-level MoE 的 10 個 checkpoint 收成單一 0.44M
> liquid checkpoint，改用修好的 CE 重訓後，官方 public 從 38.33% →
> 46.67%（+8.3 點），達成 P0 的 45–50% 目標。** 但凍結的 public hard
> held-out 只有 35.14%（39/111），只比均勻猜測 33.62% 高 1.5 點；
> 舊 base 與 MoE 在 hard 都只有 31.53%（35/111），且路由全部落到 base。
> 這證明 **public 53.33% 是 task-family 系統的開發分成績，不是通用 hard
> 推理能力**。MoE 蒸餾（stronger teacher）這一次是負結果。

## 1. 協定

- **凍結 held-out**：JevBench v1.2 public hard tier
  `datasets/public/hard.jsonl`（MIT），111 題，SHA256
  `89e9e6becb33ed88c1de7d42dcc87531b2fb64cfaef4e1986faf7c37b3f80ebb`。
  - 分佈：long_policy 19、multi_hop 18、judge_hard 17、temporal_numeric
    15、probability 10、trap 8、ambiguous 7、tradeoff 6、adversarial 6、
    routing_hard 5；choice 67、noul 38、score 6。
  - state 長度 350–15,055 bytes（中位 1,583），35 題 state 是 JSON
    object；因此在 O(1) recurrent core 上以 `--max-seq-len 16384`
    讀完整 state 評估（不截斷）。
  - **沒有把 hard 的任何一題放進訓練或超參選擇**；只在這裡各評估一次。
  - 均勻標籤猜測的期望正確率是 **33.62%（37.32/111）**（每題 1/|labels|）。
  - 注意：hard.jsonl 是公開的 hard 半部；真正的 109 題 sealed private
    held-out 仍不可得。
- Public easy+original 120 題不再用來反覆調參。下面所有 public 分數都是
  模型定案後用官方 `jevbench` harness 跑一次得到的。
- 訓練語料全部是既有非 public 語料（合成模板 + banking77 train）；
  合成模板和 public 的 task-family 格式/instruction 對齊，這是本倉既有
  做法，必須明確披露：**public 不是對整體開發流程乾淨的 held-out；
  它是 development split。** hard 相對這次重訓是乾淨的（零 hard 題進
  訓練）。

## 2. 舊模型在 hard 的基線

同一服務、同一個 `--max-seq-len 16384`，官方 harness：

| 模型 | 架構 | hard acc | ECE | hard p50 |
|---|---|---:|---:|---:|
| base 20K cal（單一） | 0.44M liquid | 35/111 = **31.53%** | 0.226 | 0.153 s |
| 10-checkpoint MoE | base + experts | 35/111 = **31.53%** | 0.226 | 0.145 s |

MoE 和 base 的 hard 分數、ECE、甚至每題答案都完全相同：hard 的
label set / instruction 不命中任何 expert 的路由鍵，全部落到 base。
表示 hard 正好落在 task-family expert 的覆蓋範圍之外。

By question type（base）：choice 14/67、noul 20/38、score 1/6。
31.53% 低於均勻猜測 33.62%。

## 3. 單一 base 重訓（fixed CE）

實作：`benchmarks/train_single_base.py`。

- 單一 checkpoint，**442,171 params**，`d_model=96`、2 層 v2 liquid core、
  `bidirectional=False`、`use_ffn=False`、`hybrid_readout=True`、
  `max_seq_len=512`；無 attention、無 KV cache、O(1) state（1.79 MB）。
- Loss：`calibration_step` = Brier + `decision_ce_loss`；後者已在
  `mt_flash/calibration.py` 修成 `F.nll_loss(log(probs.clamp_min(1e-9)))`，
  不再把 probs 當 logits 做 double-softmax。
- 訓練資料：**26,551 列 / 16 個 label-set group**：
  - 16,548 列來自 13 份非 public JSONL（routing 1,497、tool 2,000、
    adequacy 2,400、extraction-v2 五組 2,500、intent-v3 三組 1,374、
    通用決策 replay 4,777、intent family 2,000）；
  - 10,003 列 banking77 train（77-option group）。
  - 明細、row count、SHA256：`results/single_base_corpus_manifest.json`。
  - 通用 replay 由 `gen_decision_corpus.py` 產生後，只保留相同
    label set ≥ 50 列的 group（4,777/9,000；否則每列不同選項集會變成
    4,239 個 singleton group）。
- 超參：8,000 steps、batch 16、lr 1e-3（warmup 300 + cosine→10%）、
  seed 0、CUDA；group sampling weight ∝ sqrt(n_train)；GPU 315.6 s。
- 驗證：每 group 留 8% + extraction/intent 的 template-disjoint val +
  banking77 test 512 列，共 25 個 val group；macro acc **54.52%**
  （含 banking77 val 8.8% 的低分）。沒有用 val 做 early stopping 或選
  checkpoint；也沒有用 public/hard。

### 官方結果（單一 checkpoint）

| 指標 | 舊 base 20K cal | **單一 base（fixed CE）** | MoE 10 ckpt |
|---|---:|---:|---:|
| public combined | 38.33% (46/120) | **46.67% (56/120)** | **53.33% (64/120)** |
| easy / original | 37.5% / 38.9% | 43.75% (21/48) / 48.61% (35/72) | 56.25% / 51.4% |
| public ECE | 0.155 | **0.144** | 0.177 |
| public p50 | 14.7–21.3 ms | 26.7 ms* | 24.4 ms |
| **hard held-out** | 31.53% (35/111) | **35.14% (39/111)** | 31.53% (35/111) |
| hard ECE | 0.226 | **0.196** | 0.226 |
| hard p50 | 0.153 s | 0.202 s | 0.145 s |

\* 新模型的服務量測在 CPU-only torch 2.14 環境（E:\O2\.venv，因當時
Windows pagefile 壓力）；與舊結果的 torch 2.11 環境不是嚴格同機同版本，
latency 只作參考。accuracy/ECE 由官方 scorer 計算。

Public per-family（correct/n）：

| family | 舊 base | **單一 base** | MoE |
|---|---:|---:|---:|
| policy | 9/12 | 9/12 | 9/12 |
| ordinal | 8/12 | 7/12 | 8/12 |
| fact | 7/12 | 5/12 | 7/12 |
| adequacy | 4/12 | **7/12** | 5/12 |
| extraction | 7/24 | 10/24 | 13/24 |
| intent | 7/24 | 8/24 | 9/24 |
| routing | 0/12 | 4/12 | 7/12 |
| tool_selection | 4/12 | 6/12 | 6/12 |
| **total** | **46/120** | **56/120** | **64/120** |

Hard per-family（單一 base vs 舊 base）：long_policy 7/19 vs 6/19、
judge_hard 10/17 vs 10/17、routing_hard 2/5 vs 2/5、temporal_numeric
4/15 vs 2/15、multi_hop 4/18 vs 3/18、probability 4/10 vs 3/10、
trap 4/8 vs 4/8、ambiguous 2/7 vs 1/7、adversarial 1/6 vs 2/6、
tradeoff 1/6 vs 2/6。

## 4. Stronger teacher：MoE expert 蒸餾（負結果）

- 教師：既有 10-checkpoint MoE 中，在我們非 public 訓練語料上
  **top-1 與 synthetic gold 一致率 ≥ 0.52 的專用 expert**（排除 base
  teacher 與 tool expert 0.471）。共 8 組、6,997 列取得 soft labels：
  commerce、payment、routing、priority、day、shirt、adequacy、delivery。
  Label script：`benchmarks/label_corpus_moe.py`。
- 學生：從 fixed-CE 單一 base 暖啟動，3,000 steps、batch 8、lr 5e-4、
  `teacher_alpha=0.5`（KL + gold CE）、seed 1、CUDA 118.6 s。
  （先前從零的 teacher run 在約 step 3,200 遇到 CUDA OOM，改走暖啟動；
  未產生可用 checkpoint。）
- 結果：synthetic val macro **55.12% vs 54.52%**（+0.6），但
  template-disjoint 子群互有勝負：payment 59.3→60.0、priority
  52.0→53.3、shirt 50.0→51.3、day 32.0→40.0、commerce 66.5→70.5，
  但 delivery 44.5→40.0、assistant 67.5→63.5、primary 30.0→35.0。
- 官方：public **44.17%（53/120）**（-2.5 點；ECE 0.155；policy
  9/12→5/12），hard **34.23%（38/111）**（-0.9 點；ECE 0.163）。
- 判定：**負結果，不採用**。這次嘗試同時多了 3,000 步與 KL，不能把
  退化全歸因於 KL；但無論原因是 teacher 分佈還是額外訓練漂移，它都
  沒有改善 held-out。checkpoint 保留作證據：
  `checkpoints/o1flash_v2_single_base_teacher_ft.pt`。

## 5. 解讀與決策

1. **Fixed CE + 多 family 單一模型是有效的**：38.33% → 46.67%（+8.3
   點），單一 0.44M checkpoint 就能到 MoE 的 87.5% 相對分數，而且
   adequacy 7/12 超過 MoE 的 5/12。舊 base 的 38.33% 不是單一液態模型
   的天花板；loss bug + 只蒸 banking77 是更大的限制。
2. **MoE 仍是 public 最佳系統（53.33%）**：routing expert 的 +3 題與
   extraction 的 +3 題仍是 MoE 的優勢；單一 base 的 routing 4/12、
   extraction 10/24 還有差距。
3. **但 hard 才是警鐘**：所有模型都在 31.5–35.1%，均勻猜測 33.6%；
   MoE 的 53.33% 完全沒有遷移到未見過的 task family / 長文多跳推理。
   下一步若真要提升 intelligence，需要 (a) 以 hard 類型（長文、多跳、
   數值/時間、policy 推理）做非 public 的訓練資料與更強 teacher，或
   (b) 2B/7B teacher + fast-slow cascade。繼續在 public easy/original
   加 family expert 的 ROI 已經很低，且會讓分數更不可比。
4. **Single base 的定位**：`checkpoints/o1flash_v2_single_base_scratch.pt`
   是乾淨的單一模型 reference；需要多 checkpoint 系統時才用 10-ckpt
   MoE。

## 6. 重現 artifacts

- Checkpoints：
  - `checkpoints/o1flash_v2_single_base_scratch.pt`（最佳單一 base）
  - `checkpoints/o1flash_v2_single_base_teacher_ft.pt`（negative）
- 訓練/蒸餾結果：
  - `results/o1flash_v2_single_base_scratch.json`
  - `results/o1flash_v2_single_base_teacher_ft.json`
  - `results/single_base_corpus_manifest.json`
- 官方 JevBench 結果：
  - public：`results/jevbench/o1flash_v2_single_base_public.json`
  - hard：`results/jevbench/hard_o1flash_v2_single_base_public.json`
  - hard baseline：`results/jevbench/hard_o1flash_v2_base20k_public.json`、
    `results/jevbench/hard_o1flash_v2_moe_public.json`
  - teacher negative：`results/jevbench/o1flash_v2_single_base_teacher_public.json`、
    `results/jevbench/hard_o1flash_v2_single_base_teacher_public.json`
- 服務：
  `python jev_service_flash.py --ckpt checkpoints/o1flash_v2_single_base_scratch.pt --max-seq-len 16384`
  （`--max-seq-len` 是推論端輸入視窗 override；不改變 checkpoint 權重，
   recurrent core 仍是 O(1) state。）
- 訓練/評測指令（核心）：
  - 語料生成：`benchmarks/gen_routing_corpus.py`、
    `gen_family_corpora.py tool|intent`、`gen_adequacy_corpus.py`、
    `gen_extraction_corpus_v2.py`、`gen_intent_corpus_v3.py`、
    `gen_decision_corpus.py`（產出後過濾 label-set group ≥ 50 列）。
  - 訓練：`python -m benchmarks.train_single_base --corpus ... --include-banking77 --steps 8000 --batch 16 --lr 1e-3 --max-tok 512 --seed 0 --out checkpoints/o1flash_v2_single_base_scratch.pt`
  - 教師標籤：`python -m benchmarks.label_corpus_moe --corpus ... --out teacher_labeled.jsonl`
  - 官方評測用官方 `jevbench.cli run / summarize` + 本機
    `/v1/systemone`（Windows 只在 harness `budget.py` 加 fcntl shim）。
