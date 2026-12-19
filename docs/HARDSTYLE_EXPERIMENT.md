# Hard-style 程序化語料實驗（2026-12-19，負結果/邊際）

> 問題：P0 的凍結 hard held-out 只有 35.14%（均勻猜測 33.62%）。
> 如果我們自己產生**非 public 的 hard 類型程序化語料**（長 policy 鏈、
> tradeoff、ambiguous、trap、multi-hop、temporal/numeric、adversarial、
> routing_hard、judge_hard、probability、ordinal impact），
> 單一 0.44M liquid 模型能不能在 frozen hard 上進步？
>
> 答案：**hard 只多 1 題（39→40/111，+0.9 點，仍在 chance 附近），
> public 反而掉 5 點（46.67→41.67%），synthetic hard-style val 幾乎沒變
> （32.84% vs 32.75%）。不採用。**

## 1. 語料

- 生成器：`benchmarks/gen_hardstyle_corpus.py`。
- 11 個 procedural family，全部程式計算 gold，無任何 JevBench public/hard
  state 被複製；train/val 用不同措辭模板且用不同 random seed。
  - `long_policy`：報銷、access、warranty 三種多條件規則 + 生效日
    amendment + 例外。
  - `tradeoff`：四條 precedence 規則的 incident action（4 labels）。
  - `ambiguous`：required fields / conflict / excluded / waiver →
    approve / deny / escalate / insufficient_information（4 labels）。
  - `trap`：badge access 與 subscription renewal 的 event log，
    executed vs email/draft/verbal（noul yes/no）。
  - `multi_hop`：alias → vendor → category/tier → amount/region
    escalation → approver role（4 labels）。
  - `temporal_numeric`：7 天 roster 的 break / streak / weekend approval
    違規計數（labels 0..3）。
  - `probability`：40 筆 comparable log + 調整規則，附 `teacher.probs`
    = 精確 gold distribution（4 outcomes）。
  - `adversarial`：policy + verified facts + 未驗證的 injection 文字（noul）。
  - `routing_hard`：四隊 ordered routing playbook + 重疊 keyword 的 ticket。
  - `ordinal_impact`：4 級 incident impact rubric（score-like 0..3）。
  - `judge_hard`：request/response 的細微格式/計算/單位錯誤（noul）。
- 大小：train 3,960（11 × 360，標籤平衡）、val 880（11 × 80）。
  狀態 bytes 中位約 100–890，最長 1,113；比 public hard（350–15,055）
  短，但已足以測 template-disjoint 的程序規則學習。
- 明細與 SHA256：`results/hardstyle_corpus_manifest.json`。

## 2. 訓練設定

- 起點：P0 的 `o1flash_v2_single_base_scratch.pt`（warm-start）。
- 混合語料：舊非 public 16,548 列 + hardstyle 3,960 列 + banking77
  10,003 列 = **30,511 列 / 27 個 train group**。
- `train_single_base.py` 新增 `--ignore-instructions-in-groups`：mean-pool
  readout 不看 question prompt；同 label set + criteria 的列可以合併，
  允許每列有不同自然語言 question（這批 hard-style 語料就是如此）。
- `teacher_alpha=0.5` 只作用在有 `teacher.probs` 的 probability 列
  （即 exact gold distribution 的 KL，不是另一個模型）；其他列沒有
  teacher，只算 gold CE。
- 5,000 steps、batch 8、lr 5e-4（warmup 200 + cosine）、max_tok 1536、
  seed 2、CUDA 345.0 s。batch 16 在長序列上會 CUDA OOM（v2 trajectory
  `(B,T,P,S,d)` 的 backward 峰值），所以用 batch 8。
- **沒有用 public/hard 調參或選 checkpoint**；hard 只在訓練完成後評估一次。

## 3. 結果

### Synthetic template-disjoint val（hardstyle_val, n=880）

| family | scratch | hardstyle model |
|---|---:|---:|
| judge_hard | 45.0% | **53.8%** |
| ambiguous | 15.0% | **23.8%** |
| routing_hard | 26.3% | **27.5%** |
| long_policy | 50.0% | 41.3% |
| trap | 50.0% | 41.3% |
| adversarial | 50.0% | 50.0% |
| probability | 25.0% | 25.0% |
| ordinal_impact | 25.0% | 25.0% |
| temporal_numeric | 25.0% | 25.0% |
| tradeoff | 25.0% | 25.0% |
| multi_hop | 23.8% | 23.8% |
| **overall** | 32.75% (288/880) | **32.84% (289/880)** |

舊 template-disjoint val（extraction/intent）也輕微退步：delivery
44.5→40.5%、payment 59.3→54.0%、priority 52.0→48.7%、shirt
50.0→46.7%；commerce 66.5→68.5%、primary 30→35%、day 32→33.3%、
assistant 67.5→66.0%。

### 官方 JevBench（同一個 checkpoint，各跑一次）

| 指標 | P0 單一 base（scratch） | hardstyle single base | 變化 |
|---|---:|---:|---:|
| public combined | **46.67% (56/120)** | 41.67% (50/120) | **-5.0 pt** |
| easy / original | 43.75% (21/48) / 48.6% (35/72) | 47.9% (23/48) / 37.5% (27/72) | mixed |
| public ECE | 0.144 | **0.122** | -0.022 |
| **frozen hard held-out** | **35.14% (39/111)** | **36.04% (40/111)** | **+1 題** |
| hard ECE | 0.196 | **0.117** | -0.079 |
| hard p50 | 0.202 s | 0.138 s | — |

Public per-family（hardstyle model vs scratch）：adequacy 7/12（同）、
extraction 10/24（同）、fact 7/12（+2）、intent 7/24（-1）、ordinal
5/12（-2）、policy 4/12（-5）、routing 4/12（同）、tool 6/12（同）。

Hard per-family（hardstyle vs scratch）：judge_hard 9/17（-1）、
long_policy 7/19（同）、temporal_numeric 6/15（+2）、ambiguous 3/7（+1）、
probability 4/10（同）、multi_hop 4/18（同）、trap 4/8（同）、
adversarial 1/6（同）、tradeoff 0/6（-1）、routing_hard 2/5（同）。
整體 +1 題完全在 111 題的雜訊範圍內，且 36.04% 只比 chance 高 2.4 點。

## 4. 解讀

1. **不是資料覆蓋不足這麼簡單**：我們照 hard 的 10 個 family 做了
   11 個程序化 family，train/val template-disjoint，模型只在
   judge_hard/ambiguous/routing_hard 有一點 val 提升；long_policy/trap
   反而下降，其他推理 family 仍在 4-way chance（25%）附近。
2. **0.44M mean-pool liquid 的 readout 是 bag-of-tokens 級別**：
   它沒有顺序敏感的檢索/多步運算；長文件中的多條件、日期算術、
   threshold/exception 無法靠更多同型模板學會。這和 P0 的觀察一致。
3. **ECE 變好但 accuracy 只在 chance**：probability 列的 distribution KL
   讓信心更保守，因此 hard ECE 0.196→0.117；但這不是推理能力。
4. **不採用**：`o1flash_v2_single_base_hardstyle.pt` 只作為負結果證據；
   預設單一模型仍是 `o1flash_v2_single_base_scratch.pt`（public 46.67、
   hard 35.14）。
5. **下一步真正需要的是**：
   - 更强的 teacher（2B/7B，在長文 hard-style 上蒸餾 soft labels/reasoning），
     或 fast-slow cascade；或
   - 若堅持純液態 0.44M，需改 readout/state 的長上下文檢索能力
     （例如 learned sparse retrieval / multi-pass state），而不是再加
     public-style synthetic family。

## 5. Artifacts

- Checkpoint：`checkpoints/o1flash_v2_single_base_hardstyle.pt`（negative）
- Generator：`benchmarks/gen_hardstyle_corpus.py`、`tests/test_hardstyle.py`
- Val/training 結果：`results/o1flash_v2_single_base_hardstyle.json`
- 語料 manifest：`results/hardstyle_corpus_manifest.json`
- 官方結果：
  `results/jevbench/o1flash_v2_single_base_hardstyle_public.json`、
  `results/jevbench/hard_o1flash_v2_single_base_hardstyle_public.json`
  （含對應 manifest）
