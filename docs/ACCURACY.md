# 準確率線：v2 液態核到底有沒有用？

> 這份文件只談 accuracy / calibration，不談 10M 記憶體。10M 的證據在
> `docs/LONG_CONTEXT.md`。這裡的目標是回答一個問題：**修正 per-token
> scan 之後，液態核的表徵能力有沒有提升？還是 GRU 仍然完勝？**

## 目前已知（2026-12）

| 模型 | 資料/預算 | banking77 acc | 備註 |
|---|---|---:|---|
| GRU `decision_v2_gru.pt` | 6K steps, 1.75M | **78.28%** | 最強 banking77；不是液態 |
| v1 liquid typed heads | 200K steps, 4.53M | 40.75% | 舊 final-state broadcast |
| v2 liquid streaming typed | 1.5K steps, 0.44M | 3.67% | 從零訓，尚未學會 |
| v2 liquid + GRU distillation | 5K steps, 0.44M | 23.67% | 第一版蒸餾 |
| **v2 liquid + GRU distillation** | **20K steps, 0.44M** | **58.21%** | **目前最好的 v2 streaming checkpoint** |
| v2 synthetic 3Q | 600 steps, tiny | 100% (3 tasks) | 模板 demo，不是開放語義 |

## 受控 A/B（進行中）

目的：把「per-token 修正」從 typed head / 模型大小 / 步數中隔離出來。

固定條件：

- 同一批 banking77 byte tokens，T≤64；
- 同一個 mean-pool + linear 77-way head；
- 同一個 d_model=96、2 layers、d_proto=16、no FFN；
- 同一個 batch=16、lr=1e-3、warmup 300、cosine；
- 三個 encoder：
  - **v1**：`LiquidStateEncoder`（final-state broadcast）；
  - **v2**：`LiquidStateEncoderV2`（per-token scan）；
  - **GRU**：byte embedding + GRU(d=96) + mean-pool。

執行：

```bash
python -m benchmarks.v2_ab --steps 1000 --d-model 96 --n-layers 2 \
    --models v1,v2,gru --out results/v2_ab_1000.json
```

結果（500 steps，2026-12）：

| encoder | params | acc | ECE raw→cal | 訓練時間 |
|---|---:|---:|---|---:|
| v1 liquid（final-state） | 0.22M | 3.67% | 0.480→0.033 | 50 s |
| **v2 liquid（per-token）** | **0.14M** | **5.49%** | **0.247→0.086** | 100 s |
| GRU d=160 | 0.21M | **11.36%** | 0.265→0.086 | 14 s |

**早期判讀**：v2 用更少參數贏 v1（5.49% vs 3.67%），per-token 修正
方向正確；但 500 steps 仍是極早期，GRU 在同預算下仍是 2× 準、7× 快。
20K 蒸餾把 v2 推到 58.21%，說明「v2 表徵 + teacher soft label」可以把
差距大幅縮小，但尚未追平 GRU 的 78.28%。

## 20K streaming 長訓（進行中）

```bash
python -m benchmarks.train_o1flash --steps 20000 --batch 16 --lr 1e-3 \
    --warmup 500 --d-model 96 --n-layers 2 --max-tok 64 --pool mean \
    --no-ffn --no-bidirectional \
    --out checkpoints/o1flash_v2_stream_banking77_20k.pt
```

這是 v2 **typed heads** 的長訓；它和上面的 linear-head A/B 是兩條線：

- A/B 回答「encoder 表徵有沒有變好」；
- 20K 回答「typed option-matching head 在 v2 上能不能收斂」。

## 蒸餾路線（進行中）

從零訓 77 類 option-matching 在 0.44M/4K steps 仍停在 chance 附近
（loss ~4.36）。更有效的做法是用已訓練的 **GRU teacher（banking77
78.28%、train-side 93.27%）** 做 soft-label distillation：

```bash
python -m benchmarks.train_distill --steps 5000 --alpha 0.5 \
    --d-model 96 --n-layers 2 \
    --out checkpoints/o1flash_v2_distill_banking77.pt
```

loss = Brier + CE（hard label）+ α · KL(student || teacher)。student 是
v2 per-token liquid + typed option head，仍是 streaming 架構。

**蒸餾結果（2026-12）**：

| steps | student acc | ECE raw → calibrated | 備註 |
|---:|---:|---|---|
| 5K | 23.67% | 0.053 → 0.039（T=1.069） | checkpoint `o1flash_v2_distill_banking77.pt` |
| 5K（alpha=1.0, teacher_T=2.0） | **16.01%** | 0.234 → 0.052（T=1.749） | 更軟的 teacher + 更大 KL 反而更差 |
| **20K** | **58.21%** | **0.099 → 0.062（T=1.233）** | checkpoint `o1flash_v2_distill_banking77_20k.pt` |

**超參結論**：在這個 student/teacher 組合上，`alpha=0.5, teacher_T=1.0`
比 `alpha=1.0, teacher_T=2.0` 好；更軟的 teacher 沒有帶來好處，可能是
0.44M student 容量不足，先學 hard label 更有效。

## Per-row option-set 訓練（進行中）

服務端通常只給一小組候選標籤（JevBench 就是 per-row option set）；
用 77 類全量訓練的模型在 2-option 子集上會過度自信。`train_optionsets.py`
對每一列抽樣 `k∈[2,8]` 個選項（含正確答案），用同一 teacher 的
subset 分佈做蒸餾：

```bash
python -m benchmarks.train_optionsets --steps 5000 --alpha 0.5 \
    --k-min 2 --k-max 8 --out checkpoints/o1flash_v2_optionsets_banking77_5k.pt
```

評估同時看：

- `acc_full77`：完整 77 類（舊口徑）；
- `acc_subset4`：每列隨機 4 個選項（服務口徑）。

**結果（5K，0.44M）**：

| 模型 | full-77 acc | 4-option acc | 備註 |
|---|---:|---:|---|
| 全 77 類蒸餾 20K | **58.21%** | **89.42%** | 4-option ECE **0.028** |
| 全 77 類蒸餾 5K | 23.67% | 74.62% | |
| per-row option-set 5K | 6.75% | 56.29% | **negative：專訓 subset 反而更差** |

**結論**：不要為了服務端 subset 重新訓練一個 option-set 專門模型；
全 77 類 20K 模型在 4-option 上已經有 **89.42% / ECE 0.028**，
2-option 有 **95.24% / ECE 0.059**。服務端對 subset 用 **T=1.0
（raw softmax）** 比套 full-77 的 T=1.233 更好；`jev_service_flash.py`
已按這個規則處理。

20K 版的最終驗證：

| 項目 | 數值 |
|---|---|
| student | v2 liquid 0.44M（d96/2L，streaming） |
| teacher train-side acc | 93.27% |
| banking77 test acc | **58.21%** |
| streaming 等價性（smoke） | 全量 vs chunked **maxdiff 0.0** |
| state / 延遲 | 16,640 B；p50 7.05 ms CPU |
| 範例 | "I lost my card" → `lost_or_stolen_card` 0.952 |

這條線的結論：**per-token v2 液態核 + GRU teacher 蒸餾** 可以在 0.44M
參數、20K steps 拿到 58.21%，仍遠低於 teacher 的 78.28%，但已大幅超過
舊 v1 liquid 的 40.8%（4.53M/200K）——而且 student 是可 streaming 的。

## 判讀規則

1. 若 v2 > v1（同 head、同步數）→ per-token 修正有效，下一步是加大模型/步數。
2. 若 v2 ≈ v1 且都遠低於 GRU → 液態 scan 在靜態意圖分類上仍是瓶頸；
   決策服務應保留 GRU/小型注意力作為 encoder，液態核作為 streaming 記憶
   的獨立能力。
3. 若 v2 > v1 但仍低於 GRU → 混合路線：GRU 內容通路 + 液態 O(1) 狀態，
   但之前 v1 的 hybrid A/B 是負結果；需用 v2 重測。
4. 若 typed 20K 仍停在 chance → option-matching head 是第二個瓶頸；
   先修 head（linear / attention / curriculum），再談 core。

## 誠實邊界

- 1K/2K steps 的 banking77 絕對值很低（chance 1.3%）；這不是產品分數，
  是架構比較。
- GRU 78.28% 是 6K steps / 1.75M；和 0.44M/1.5K 的 v2 不可直接比。
- 真正的產品比較需要同參數、同步數、同 head；本文件就是為此而設。
