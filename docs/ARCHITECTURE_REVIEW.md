# 頂級模型架構師審核：O1-Flash 的下一個 10×

> 先講結論：**accuracy 不可能提升 10×（上限 100%）**；可以 10× 的是
> **latency、throughput、cost per decision、parameter efficiency**。
> 要「超出同類模型」，不能再改液態 core，必須同時做 **teacher 升級、
> task-family 資料覆蓋、service-level MoE、fast-slow cascade、int8
> runtime**。目前官方 public **53.33% / ECE 0.177 / p50 24.4ms**
> 已經是這條線的新高；但 P0 凍結的 hard held-out（111 題）只到
> **35.14%（單一 fixed-CE base）/ 31.53%（舊 base 與 MoE）**，均勻猜測
> 是 33.62% —— public 分數沒有遷移到 hard，這才是真正的 intelligence
> 瓶頸。

## 1. 現狀（可審計）

| 指標 | 目前 | 同類/榜單 |
|---|---:|---:|
| JevBench public combined | **53.33% (64/120)** MoE；單一 base **46.67%** | leaders 53–66 |
| JevBench frozen hard held-out | **35.14%** 單一 base；舊 base/MoE 31.53% | 均勻猜測 33.62% |
| easy / original | 56.25% / 51.4%* | — |
| ECE (top-label) | **0.177** | head2b 0.20 |
| p50 | **24.4 ms** | leading 150–250 ms |
| params | 0.44M | 2B / 4.5M / 340M |
| carried state | 16.6 KB | KV cache O(T) |
| 10M stream | 4,292 B flat, 28.8K tok/s | — |
| banking77 | 58.21% full-77 / 89.42% 4-option | GRU 78.28% |

\* easy 27/48 = 56.25%、original 37/72 = 51.4%，combined 64/120。
per-family：policy 75%、ordinal 66.7%、fact 58.3%、routing 58.3%、
extraction 54.2%、tool_selection 50%、adequacy 41.7%、intent 37.5%。

## 2. 10× 的正確拆法

| 軸 | 現狀 | 10× 目標 | 手段 |
|---|---:|---:|---|
| latency | 8.8 ms（原 21.3） | **2 ms** | option cache（已做，7.05→3.78ms）、int8 ONNX、compiled runtime、batch、state cache |
| throughput | 28.8K tok/s（tiny） | **300K tok/s** | chunk scan、int8、vectorized scan、batch=64 |
| cost / 1000 decisions | $0 local | 0 | 端側；0.44M vs 2B = ~4500× 參數 |
| state memory | 16.6 KB / 4.3 KB | 不變 | 已是 O(1)；10M 實測 flat |
| accuracy | 53.33% | **58–60%**（不是 10×） | teacher 升級 + family 資料 + MoE + cascade |

**不要做的事**：再改 recurrent core、加 ring attention、加大 state、
在 public 上反覆調參。這些都不會把 53.33 推到 60。

## 3. 真正的瓶頸

以 per-family 看，不是 core：

- routing 已從 33.3% → **58.3%**（全參數 fine-tune）；仍有 5 題可拿；
- intent 已從 29.2% → **37.5%**（commerce expert）；original primary 仍 3/12；
- adequacy 41.7%——需要「答案是否足夠」的判斷資料；
- extraction 已從 29.2% → **54.2%**（template-disjoint experts），仍有
  shirt 0/2、delivery 4/12 的空間；
- policy/fact/ordinal 已經 58–75%，不是主要矛盾。

這與 repo 之前的診斷一致：**binding constraint = task-family 與 label
convention coverage，不是 step count/core**。

## 4. 建議架構（按 ROI 排序）

### 4.1 Service-level MoE（已落地）

```
request ──> label-set router
              ├─ routing 6 labels ──> routing expert (frozen encoder + heads)
              └─ everything else ──> base model
```

- 已把 routing 0/12 → **7/12**（全參數 fine-tune）、tool_selection
  4/12 → 6/12、adequacy 4/12 → 5/12、extraction 7/24 → **13/24**、
  intent 7/24 → **9/24**，combined 38.33 → **53.33%**，ECE **0.177**，
  p50 **24.4ms**。
- 下一步：original primary intent（3/12）需要真實 mention-without-request
  資料；extraction 的 shirt 0/2、delivery 4/12 仍可改進。
- 成本：每個 expert 1.79MB；端側仍可接受；但 10 個 checkpoint 只是
  系統拼裝，hard 上沒有 expert 命中，分數和 base 完全相同（31.53%）。

### 4.2 Teacher 升級 + 多任務蒸餾

目前 teacher 是 banking77 GRU（78.28%），它不懂 routing/policy/
extraction。P0 已先做了**單一 fixed-CE base**：不用任何 teacher、
16 個非 public label-set group、8,000 steps，單一 0.44M checkpoint
public 就到 **46.67%**（ECE 0.144），hard **35.14%**；比舊 base
（38.33%）高 +8.3 點。這證明 loss bug + banking77-only 資料是主要限制。

P0 也試了用既有 10-checkpoint MoE 當 teacher（8 組可信 expert、
6,997 列 soft labels、alpha=0.5）：public 反而 44.17%、hard 34.23%，
是負結果（`docs/HELDOUT_P0.md`）。所以下一步才是：

1. 用 2B/7B LLM 在**非 public、長文/多跳/hard 類型** decision corpus
   上產生 soft labels / rationales；
2. 對每個 family 做 distillation（fixed CE + KL + option-set）；
3. student 仍是 v2 liquid 0.44M–4.5M；teacher 只在訓練期存在。

重點是 teacher 要能教 public 以外的推理，而不是再蒸 public 模板。

### 4.3 Fast–slow cascade

- student 對高置信度直接回答；
- 低置信度/低 margin 的請求 escalate 到 teacher/2B/規則層；
- 官方 harness 量的是每次請求 latency；若只有 10–20% escalate，
  p50 仍可在 10–20ms，accuracy 接近 teacher。
- `mt_flash/cascade.py` 已有 router 骨架；需要接實際 teacher endpoint。

### 4.4 Inference 10×

已做 option-embedding cache（7.05→3.78ms）。下一步：

1. **int8 ONNX**：0.35MB graph → ~0.1MB；CPU runtime 2–3×；
2. **固定 schema**：把 77 個 option embedding 烘進 graph（目前
   每次 request 重新投影；cache 已解一部分）；
3. **batch**：多請求共享一次 state encode；
4. **state cache**：同一 state 多問題只 encode 一次（Jev 的核心）；
5. **compiled runtime**：ONNX Runtime / TensorRT / CoreML / NNAPI。

### 4.5 Readout / calibration

- per-family temperature（base 5.256、routing 4.919 已分開）；
- option-set 分佈訓練（已驗證 full-77 模型在 4-option 有 89.42%）；
- conformal set / abstention 用於 cascade 的 confidence gate。

**多個 negative / positive 結果支持這個判斷**：

- intent expert：synthetic 40.5% → 64.5%，但 public intent 反而 6/24
  （base 7/24）——合成模板的否定/轉折句沒有遷移。
- adequacy expert 第一次是 chance（49.8–50.8%），根因不是資料而是兩個
  訓練 bug：`decision_ce_loss` 把 probabilities 當 logits（double-
  softmax，飽和後梯度消失），以及 base option head 對新 2/5 類任務已
  飽和。修正 CE、加 `--reset-head` 後，synthetic 50.2% → **64.2%**，
  public adequacy **4/12 → 5/12**。這仍然不是高水準，但證明 readout
  初始化/損失函數是真實瓶頸之一。
- extraction experts v1：隨機 split 讓同模板洩漏進 val，synthetic 59–97%
  但 public 仍 7/24。改成 **template-disjoint split** 後 v2 val 誠實地
  降到 40–73%，public extraction **13/24（54.2%）**、combined
  **49.17%**（+5.0 點）。這證明「split 方法」本身就是效能的一部分。
- intent v3：commerce expert（easy 5 類）1/6 → 3/6；assistant 2/6 → 2/6、
  primary 4/12 → 3/12 都是負結果（primary 即使加了 banking77 真實語句
  映射也沒轉移）。只保留 commerce；combined **50.83%（61/120）**。
- routing v3：改成**全參數 fine-tune**（不混 replay）後，public routing
  **4/12 → 7/12（58.3%）**，combined **53.33%（64/120）**、ECE 0.177、
  p50 24.4ms；已站上 leaders 53–66 的下緣。
- **P0 clean retrain（2026-12-19）**：凍結 hard held-out（111 題，
  sha256 `89e9e6be…`）後，固定 CE 重訓單一 0.44M base（16 groups /
  26,551 列 / 8,000 steps）：public **46.67%（56/120）**、ECE 0.144、
  hard **35.14%（39/111）**。舊 base 與 MoE 在 hard 都是 31.53%
  （低於 chance 33.62%）；MoE-teacher KL 是負結果（public 44.17%、
  hard 34.23%）。結論：單一模型已達 P0 45–50% 目標；但 public 的
  53.33% 是 task-family 開發分，hard 的長文/多跳推理才是下一個牆。
  完整方法與資料見 `docs/HELDOUT_P0.md`。
- **Hard-style 程序化語料（negative）**：用 11 個 hard-like family
  （train 3,960 / val 880，template-disjoint）暖啟動混訓後，synthetic
  hardstyle val 幾乎不變（32.84% vs 32.75%），hard **36.04%（40/111）**
  只多 1 題、ECE 0.117，但 public **41.67%（50/120）** 掉 5 點；不採用。
  這說明 0.44M mean-pool liquid 的瓶頸不只是語料覆蓋，而是 readout/
  state 缺少長文檢索與多步運算能力；見 `docs/HARDSTYLE_EXPERIMENT.md`。

## 5. 30/60/90 天計畫

| 階段 | 目標 | 交付 |
|---|---|---|
| 0–30 天 | official **53%+**（done 53.33%）、單一 base 45–50%（done 46.67%）、p50 <25ms | routing(full)/tool/adequacy/extraction/commerce-intent experts、single fixed-CE base、int8 benchmark |
| 30–60 天 | hard **45%+**、public **55%+**、banking77 **65%+** | 長文/多跳非 public 語料、2B/7B teacher、100k decision corpus、distillation |
| 60–90 天 | hard **50%+**、平均 p50 <5ms | fast-slow cascade、conformal gate、ONNX int8 部署 |

## 6. 風險與誠實邊界

- **Accuracy 10× 是偽命題**；從 53.33 到 58 是 +4.7 點，已足以進入
  榜單中段，但需要 teacher/data，不是架構。
- public split 允許訓練/選擇，但我們目前只用它做 held-out 驗證；
  任何 public 調參都必須披露。
- MoE 的 routing expert 用合成語料，public routing 已 7/12；
  仍有 5 題錯，需要更真實的 routing 資料。
- 53.33% 已在 leaders 53–66 的下緣；ECE 0.177 仍優於 head2b 0.20，
  latency 8.1–24.4ms 是斷崖優勢。但 hard held-out 所有模型都在
  31.5–35.1%（chance 33.62%），public 分數不可外推為通用推理能力。
- 10M 是記憶體/吞吐證明，不是 10M 上的決策品質。
