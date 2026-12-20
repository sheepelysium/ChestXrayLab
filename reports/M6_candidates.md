# M6 正式模型清單

以 660cc09 的既有實驗為準。使用者確認 A、B、C，正式執行仍須通過工程及演練門檻。非醫療用途。見[實驗計畫](M6_plan.md)。

只納入 A、B、C 三個影像模型及獨立 View Position 基線。B 是 val 主候選，A 是通用預訓練對照，C 讓來源和尺寸能分開討論。**B、C 的 RAD-DINO 預訓練看過全部 NIH 影像（含 val 與 test）**。DINOv2 與 NIH 是否重疊未知。不能視為外部驗證。

全部數字來自 val 8,783 張。14 類等權，AUPRC 採 average precision，旁列平均陽性比例。val 與 test 的 AUPRC 不可直接比較。末欄是每輪總秒數減訓練秒數的中位數，包含驗證及其他開銷。

|代號|模型與輸入邊長|成功任務|最佳輪／總輪|Macro AUROC|Macro AUPRC|平均盛行率|每輪非訓練時間|
|---|---|---|---:|---:|---:|---:|---:|
| A | DINOv2 LoRA 224 | `m4_lora` | 8/11 | 0.83549 | 0.21068 | 4.4778% | 9.9 s |
| B | RAD-DINO LoRA 518 | `m5_rad_lora_518_single` | 1/4 | 0.86994 | 0.26606 | 4.4778% | 104.3 s |
| C | RAD-DINO LoRA 224 | `m5_rad_lora_224_single` | 2/5 | 0.85695 | 0.24760 | 4.4778% | 33.7 s |
| P | DINOv2 加權 Linear Probe 224 | `weighted_probe` | 14/15 | 0.76223 | 0.12621 | 4.4778% | 8.9 s |
| F | DINOv2 Full v2 224 | `m4_full_lr_1e_minus5` | 6/9 | 0.82932 | 0.20489 | 4.4778% | 8.9 s |

P、F 僅列為歷史參照，本次不納入，微調策略比較限於 val。未加權 M2、初版 Full 用於開發歷程，336 限 val，中斷的 B 不作備援。不得看過結果才加選。

## 還原與核對

- DINOv2 使用 `facebook/dinov2-base@f9e44c814b77203eaa57a6bdbbd535f21ede1415`。RAD-DINO 使用 `microsoft/rad-dino@110cbc18d5133582e320b43d53bf5c44e410c936`。本機兩份快照的權重與設定均存在。
- 使用各任務原始設定、正規化與無增強 val transform。從 512 灰階快取複製 RGB，全圖縮放至指定尺寸。518 不會增加原圖細節。依原策略建立骨幹與分類頭，LoRA 還原原有 query、value 投影及 rank 8、alpha 16。best.pt 只保存可訓練部分，須逐鍵核對形狀與完整性。
- 下列 SHA-256 依序對應 `reports/runs/<任務>/history.json` 及 `checkpoints/<任務>/` 內兩檔。已核對每份 val 機率為 8,783 × 14、有限且介於 0 與 1，亦核對類別順序及 14 個有限閾值。尚未還原模型或重播 val。
- 閾值從 JSON 的 `best_thresholds.threshold` 全精度讀取，不重算或抄表。欄序為 Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion, Emphysema, Fibrosis, Hernia, Infiltration, Mass, Nodule, Pleural_Thickening, Pneumonia, Pneumothorax。

### A · `m4_lora`

- history.json `27c79480e274b03557bf2185d9bc944921b62be92118f8fefe5d1d665f287bac`
- best.pt `2469327361a47fd50ac089690d55ce78ade94e78e1b1f64e618e05c44c43b8b7`
- val_probs.npy `538ef1bbc29519d0a9cd6c43bd7b06be92b4995710899e6430766ca244c6a54b`
- 氣胸閾值 `0.4774627983570099`

### B · `m5_rad_lora_518_single`

- history.json `d11482f0a5ad92a9b66ceb3cefb50e75d096f5747b58ae868eddabb6b971a17e`
- best.pt `d7af31a63b36a87c4d2f02abe8ad1d088d5588f832e032162eb9b62b5b48c784`
- val_probs.npy `f2ab66ff3471893385c272da19bce6bb3eb9fb80d89fb20251354e4c7cdb66f2`
- 氣胸閾值 `0.6435533165931702`

### C · `m5_rad_lora_224_single`

- history.json `c05b1a497fc5195f45ee938b46ee1bf62e788a268386cc309225114eec83ffbe`
- best.pt `7cc9469fae41a257bfcc9264b78adb3e324126096521e581146827d5d05311ce`
- val_probs.npy `eedfe6bf95fc5489c5b137e44a703e7b6f31e8f2a4185ba52348f3b94e845a18`
- 氣胸閾值 `0.5961980819702148`

### P · `weighted_probe`

- history.json `dd273b979863f99ecb0ac480df42948d782a8d8afdbce558ace3a65f80b5037c`
- best.pt `1534c7b7ee6c51887108e694ee502898f9c73338553e6030862b0df08f0b8d83`
- val_probs.npy `72a39586f3fe5e66c4b12e1699f9d23ffc1edc3c3f379e7b18fa8391a58f99b2`
- 氣胸閾值 `0.4303867518901825`

### F · `m4_full_lr_1e_minus5`

- history.json `021c89581ac6fdf2ce36237f6c64c23677c3d19b430e5b50a1e47317191b5de5`
- best.pt `d9abdd8c4e91b5e9b4e1b1784af48f52367b6609ec8797c1468863ccdd1dc2fb`
- val_probs.npy `848137e259e5688d4d07ce5cdf2f01a7e8538e1282fdfda43d7d0a006651414c`
- 氣胸閾值 `0.31174105405807495`
