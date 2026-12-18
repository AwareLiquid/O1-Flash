# 頂級模型架構師審核：O1-Flash 的下一個 10×

> 先講結論：**accuracy 不可能提升 10×（上限 100%）**；可以 10× 的是
> **latency、throughput、cost per decision、parameter efficiency**。
> 要「超出同類模型」，不能再改液態 core，必須同時做 **teacher 升級、
> task-family 資料覆蓋、service-level MoE、fast-slow cascade、int8
> runtime**。目前官方 public **44.17% / ECE 0.103 / p50 9.1ms**
> 已經是這條線的新高。

## 1. 現狀（可審計）

| 指標 | 目前 | 同類/榜單 |
|---|---:|---:|
| JevBench public combined | **44.17% (53/120)** | leaders 53–66 |
| easy / original | 41.7% / 45.8%* | — |
| ECE (top-label) | **0.103** | head2b 0.20 |
| p50 | **9.1 ms** | leading 150–250 ms |
| params | 0.44M | 2B / 4.5M / 340M |
| carried state | 16.6 KB | KV cache O(T) |
| 10M stream | 4,292 B flat, 28.8K tok/s | — |
| banking77 | 58.21% full-77 / 89.42% 4-option | GRU 78.28% |

\* original 45.8% = 33/72（base 28 + routing 4 + adequacy 1）；easy
20/48 = 41.7%（tool +2）；combined 53/120。per-family：policy 75%、
ordinal 66.7%、fact 58.3%、routing 33.3%、adequacy 33.3%、
extraction 29.2%、intent 29.2%、tool_selection 33.3%。

## 2. 10× 的正確拆法

| 軸 | 現狀 | 10× 目標 | 手段 |
|---|---:|---:|---|
| latency | 8.8 ms（原 21.3） | **2 ms** | option cache（已做，7.05→3.78ms）、int8 ONNX、compiled runtime、batch、state cache |
| throughput | 28.8K tok/s（tiny） | **300K tok/s** | chunk scan、int8、vectorized scan、batch=64 |
| cost / 1000 decisions | $0 local | 0 | 端側；0.44M vs 2B = ~4500× 參數 |
| state memory | 16.6 KB / 4.3 KB | 不變 | 已是 O(1)；10M 實測 flat |
| accuracy | 41.67% | **50–55%**（不是 10×） | teacher 升級 + family 資料 + MoE + cascade |

**不要做的事**：再改 recurrent core、加 ring attention、加大 state、
在 public 上反覆調參。這些都不會把 41.67 推到 55。

## 3. 真正的瓶頸

以 per-family 看，不是 core：

- routing 33.3%（4/12）——需要專門 expert/資料；
- intent 29.2%——banking77 77 類與 JevBench intent 標籤/措辭不同；
- extraction 29.2%——字段抽取需要更精確的 token-level 內容通路；
- adequacy 33.3%——需要「答案是否足夠」的判斷資料；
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

- 已把 routing 0/12 → 4/12、tool_selection 4/12 → 6/12、
  adequacy 4/12 → 5/12，combined 38.33 → **44.17%**，ECE **0.103**，
  p50 **9.1ms**。
- 下一步：為 intent / extraction / adequacy 各加一個 expert（或
  一個 multi-head family router），每次只載入/執行一個 expert。
  intent expert 的第一次嘗試是負結果（public 6/24 vs base 7/24），
  需要更好的 mention-without-request 資料。
- 成本：每個 expert 1.79MB；端側仍可接受。

### 4.2 Teacher 升級 + 多任務蒸餾

目前 teacher 是 banking77 GRU（78.28%），它不懂 routing/policy/
extraction。這是 student 的 upper bound。要做：

1. 用 2B/7B LLM 在**decision corpus**上產生 soft labels / rationales；
2. 對每個 family 做 distillation（hard CE + KL + option-set）；
3. student 仍是 v2 liquid 0.44M–4.5M；teacher 只在訓練期存在。

這是 accuracy 從 41.67 → 50+ 最可靠的路徑。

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

**兩個 negative 結果支持這個判斷**：

- intent expert：synthetic 40.5% → 64.5%，但 public intent 反而 6/24
  （base 7/24）——合成模板的否定/轉折句沒有遷移。
- adequacy expert 第一次是 chance（49.8–50.8%），根因不是資料而是兩個
  訓練 bug：`decision_ce_loss` 把 probabilities 當 logits（double-
  softmax，飽和後梯度消失），以及 base option head 對新 2/5 類任務已
  飽和。修正 CE、加 `--reset-head` 後，synthetic 50.2% → **64.2%**，
  public adequacy **4/12 → 5/12**。這仍然不是高水準，但證明 readout
  初始化/損失函數是真實瓶頸之一。
- extraction experts：5 個 instruction-bound expert 的 synthetic val 是
  59–97%，但 public 只有 7/24（和 base 相同，ECE 更差）。原因是隨機
  split 讓同模板同時進 train/val，synthetic val 高估泛化。這說明下一步
  要用**模板不相交 split + 真實 paraphrase 語料**，而不是再加 expert。

## 5. 30/60/90 天計畫

| 階段 | 目標 | 交付 |
|---|---|---|
| 0–30 天 | official **45%+**、ECE <0.15、p50 <10ms | routing expert（done）、intent/extraction expert、int8 benchmark |
| 30–60 天 | official **50%+**、banking77 **65%+** | 2B/7B teacher、100k decision corpus、per-family distillation |
| 60–90 天 | official **55%+**、平均 p50 <5ms | fast-slow cascade、conformal gate、ONNX int8 部署 |

## 6. 風險與誠實邊界

- **Accuracy 10× 是偽命題**；從 41.67 到 55 是 +13.3 點，已足以進入
  榜單中段，但需要 teacher/data，不是架構。
- public split 允許訓練/選擇，但我們目前只用它做 held-out 驗證；
  任何 public 調參都必須披露。
- MoE 的 routing expert 只用合成語料，public routing 仍只 4/12；
  需要更真實的 routing 資料。
- 41.67% 仍遠低於 leaders 53–66；ECE 0.146 已經有競爭力，latency
  8.8ms 是斷崖優勢。
- 10M 是記憶體/吞吐證明，不是 10M 上的決策品質。
