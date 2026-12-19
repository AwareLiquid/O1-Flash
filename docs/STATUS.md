# 模型完整度盘点（2026-12）

> 這份文件回答兩個問題：O1-Flash 現在到底「完整」到什麼程度？和 M1、
> M2-2B、O1 舊原型相比，缺的是什麼？

| 項目 | O1-Flash v1.1（本倉） | M1（125M 語言核心） | M2-2B | O1 舊原型 |
|---|---|---|---|---|
| 定位 | 端側 System One 決策模型 | 混合/ARR 語言模型核心 | 2.06B byte-level 語言模型 | 已封存的早期原型 |
| 序列混合 | 純液態 recurrence，無 attention | M 系列混合；O 系列 ARR | Transformer-style 語言模型 | toy 級 MT-LNN |
| O(1) 狀態 | ✅ `h_last (B,P,S,d)` | ✅ O 系列 0.381 MB flat | ❌ KV cache O(T) | ✅ 概念驗證 |
| O(1) 讀出 | ✅ streaming mean / online-softmax | 語言模型 head，非決策 | 語言模型 head | ❌ |
| 逐 token 掃描 | ✅ chunked associative scan | ✅ pscan/chunkwise | N/A | ✅ pscan |
| 決策 schema | ✅ Choice / Score / Probability | ❌ 文字生成 | ❌ 文字生成 | ❌ |
| 校準 | ✅ Brier+CE、溫度縮放、conformal | 語言模型 perplexity | 語言模型 perplexity | ❌ |
| 可載入 checkpoint | ✅ v1 legacy + v2 self-describing | ✅ HF | ✅ HF `AwareLiquid/M2-2B` | 舊 toy |
| ONNX | ✅ 固定 schema export | ✅ 5MB wake-word | 未見 | ❌ |
| 服務 | ✅ `/v1/systemone` | RAG / 推理服務 | SFT 服務 | ❌ |
| 長上下文 | ✅ 10M streaming（記憶體平坦） | ✅ O 系列 1M sweep | 8K curriculum | ❌ |
| 決策準確率 | 🟢 v2 MoE 官方 public **53.33%**（64/120）；單一 fixed-CE base public **46.67%**（56/120，ECE 0.144）；凍結 hard held-out：單一 base **35.14%**（39/111）、舊 base/MoE 31.53%，均勻猜測 33.62%；banking77 58.21% full-77 / 89.42% 4-option | N/A | JevBench 2B+head 36.7% | N/A |
| 測試 | ✅ 43 passed / 115s | 多 seed 基準 | 語言模型評測 | 舊 toy |
| 主要缺口 | hard 長文/多跳推理只在 chance 附近；public 是 task-family 開發分，尚未遷移到 hard；routing 仍有 5 題錯 | 不是決策模型 | 不是決策模型、KV O(T) | 已封存 |

## 一句話結論

- **O1-Flash 的架構與部署路徑已經完整**：液態 core、逐 token scan、
  streaming readout、typed heads、校準、conformal、checkpoint、ONNX、
  服務、測試、10M 記憶體基準都在本倉。
- **O1-Flash 的 accuracy 仍是 open problem**：banking77 上目前最強的是
  GRU `decision_v2_gru.pt`（78.28%），不是液態核；v2 streaming 小模型
  reference 只有 3.67%（1.5K steps、0.44M），這是起點不是成績。液態 v2
  的完整重訓與 JevBench 官方復測是下一條線。
- **M1 是語言模型核心，2B 是 2.06B 語言模型**：兩者都不是決策模型；
  把它們的「模型完整度」直接和 O1-Flash 比會混在一起。可比的是：
  O1-Flash 的 O(1) 狀態/流式能力來自 M1 O 系列；2B 的語言表徵可以作為
  凍結 core + 決策頭（JevBench head2b 36.7%）的 teacher/backbone。
- **O1 舊原型已封存**：它只提供概念驗證，不提供產品級 checkpoint。

## v1.1 可重現證據（2026-12）

| 項目 | 數字 |
|---|---|
| 全量回歸 | **43 passed in 115s** |
| streaming 等價性（`o1flash_v2_stream_banking77.pt`） | 全量 vs chunked `maxdiff = 5.96e-8` |
| streaming state（batch 1） | 16,640 B（含 readout 累加器），與 token 數無關 |
| 單項延遲（CPU，p50） | 10.2 ms |
| ONNX 大小 / parity | 0.35 MB graph + 0.93 MB data；`maxdiff = 2.0e-8`，argmax 全同 |
| 3-question synthetic checkpoint | dept/sev/urgent 1.000 / 1.000 / 1.000；ECE 0.012 / 0.006 / 0.004 |
| banking77 v2 stream（from scratch） | 0.44M，1.5K steps，acc 3.67%，ECE 0.216→0.017 |
| **banking77 v2 distill（20K）** | **0.44M，acc 58.21%，ECE 0.099→0.062，p50 7.05 ms，state 16,640 B** |
| **10M streaming** | **10,000,000 tokens / 347.9 s / 28.8K tok/s CPU；state_bytes 4,292 B flat** |
| **官方 JevBench public（v2 20K）** | **38.33% (46/120)**：easy 37.5%、original 38.9%；ECE 0.38；p50 21.3 ms；schema/operational 1.0 |
| **官方 JevBench public（v2 20K cal）** | **38.33%（不變）；ECE 0.155**（非 public corpus 擬合 T=5.256）；p50 14.7 ms |
| **官方 JevBench public（routing-frozen cal）** | **39.17%（47/120）；ECE 0.202；routing 2/12**；p50 19.6 ms |
| **官方 JevBench public（MoE base+routing）** | **41.67%（50/120）；ECE 0.146；routing 4/12**；p50 8.8 ms |
| **官方 JevBench public（MoE + tool expert）** | **43.33%（52/120）；ECE 0.119；tool 6/12、routing 4/12**；p50 22.5 ms |
| **官方 JevBench public（MoE + tool + adequacy）** | **44.17%（53/120）；ECE 0.103；tool 6/12、routing 4/12、adequacy 5/12**；p50 9.1 ms |
| **官方 JevBench public（MoE + 5 extraction experts）** | **49.17%（59/120）；ECE 0.145；extraction 13/24、tool 6/12、routing 4/12、adequacy 5/12**；p50 26.0 ms |
| **官方 JevBench public（MoE + extraction + commerce intent）** | **50.83%（61/120）；ECE 0.153；intent 9/24、extraction 13/24**；p50 8.1 ms |
| **官方 JevBench public（MoE + routing v3 full）** | **53.33%（64/120）；ECE 0.177；routing 7/12、extraction 13/24、intent 9/24**；p50 24.4 ms |
| **P0：凍結 hard held-out（111 題）** | 均勻猜測 33.62%；舊 base 20K cal **31.53%（35/111）**、MoE 也 **31.53%**（全路由到 base）、單一 fixed-CE base **35.14%（39/111）**、MoE-teacher KL 34.23% |
| **P0：單一 fixed-CE base 重訓（1 ckpt, 0.44M）** | public **46.67%（56/120；easy 21/48、original 35/72）**、ECE 0.144；synthetic val macro 54.52%；hard 35.14%；8,000 steps / 16 groups / 26,551 列非 public；詳見 `docs/HELDOUT_P0.md` |
| **Hard-style 程序化語料實驗（負結果）** | 11 families、train 3,960 / val 880（template-disjoint）；hard **36.04%（40/111，+1 題）**、ECE 0.117，但 public 掉到 **41.67%（50/120）**；不採用，詳見 `docs/HARDSTYLE_EXPERIMENT.md` |
