# ChestXrayLab

**一個胸部 X 光分類模型，在有胸管和無胸管的氣胸影像上，表現相差多少？**

這個專案用 NIH ChestX-ray14 的 112,120 張影像研究 14 類多標籤分類。實驗先比較微調成本與預訓練來源，再用病人分群、胸管標註和醫師標註框，檢查整體分數可能掩蓋的問題。**僅供研究，非醫療用途。**

[正式實驗報告](reports/M6_summary.md) · [逐類指標與信賴區間](reports/M6_original.md) · [工程驗收](reports/M6_engineering.md) · [重現步驟](#接續與回歸)

## 整體表現與胸管分群

官方測試集有 **25,596 張影像、2,797 位病人**。在驗證集事先選定的 RAD-DINO LoRA 518（B）取得最高 macro AUROC **0.83373**，95% 區間為 0.82697–0.83934。同一模型在有胸管的氣胸陽性影像中漏掉 11／1,021 張，在無胸管群漏掉 180／739 張。

![官方測試集的模型比較。B 組平均 AUROC 為 0.83373，有管減無管的氣胸召回率差達 23.28 個百分點。](docs/portfolio/model-audit.svg)

- **分群落差**　B 的召回率從有管群的 98.92% 降至無管群的 75.64%，差 23.28 個百分點，95% 區間為 18.54–28.49。兩群皆只有陽性，無法估計 AUROC。905 張未標註影像另列。
- **熱圖定位**　B 的氣胸分類 AUROC 為 0.89482，但只有 32／98 個氣胸熱圖峰值落入醫師框。分群與定位結果提示捷徑學習風險，仍無法證明模型直接依賴胸管。
- **外推限制**　RAD-DINO 預訓練看過全部 NIH 影像（含 val 與 test）。DINOv2 的重疊未知。[重疊稽核](reports/M5_overlap.md)說明為何這些結果不能當作獨立外部驗證。

## 模型與評估架構

```mermaid
flowchart TB
    I["512 px 灰階快取"] --> X["複製為三通道、縮放與正規化"]
    X --> M["ViT-B/14 骨幹與 LoRA"]
    M --> H["CLS 特徵與 14 類線性分類頭"]
    H --> P["Sigmoid 機率與影像鍵封存"]
    M -. "末層注意力前的特徵" .-> G["Grad-CAM"]
    H -. "類別 logit 梯度" .-> G
    G --> L["峰值與醫師標註框比對"]
    P --> E["逐類指標與病人配對重抽"]
    P --> S["PA／AP 與胸管分群"]
    D["拍攝方式與胸管標註"] --> S
    V["驗證集固定閾值"] --> S
    V --> E
    classDef core fill:#103246,stroke:#103246,color:#ffffff
    classDef audit fill:#e4f3ef,stroke:#00766d,color:#103246
    class M,H,P core
    class E,S,L audit
```

影像分類器只接收像素。病人編號用於切分和重抽，檔名用於對齊。獨立的拍攝方式基線只用訓練集各群的陽性率，整體 macro AUROC 為 0.56736。有框影像共用分類前向運算產生熱圖，每個版本只對官方測試集推論一次。

[模型](src/chestxraylab/models.py) · [LoRA](src/chestxraylab/lora.py) · [訓練](src/chestxraylab/train.py) · [Grad-CAM](src/chestxraylab/cam.py) · [正式評估入口](scripts/13_m6.py)

## 為什麼選 LoRA？

初版全量微調的驗證集 macro AUROC 只有 0.67376，低於線性探測的 0.76223。保留原結果後，另做一次[單變因實驗](reports/M4_full_v2.md)，只把骨幹學習率從 10⁻⁴ 降到 10⁻⁵，分數回升至 0.82932。LoRA 的 0.83549 僅領先 0.00617，但只需更新 305,678 個參數，約為全量微調 86,591,246 個參數的 **0.35%**。

![驗證集逐輪 macro AUROC。降低骨幹學習率後，全量微調的最佳結果接近 LoRA。](docs/portfolio/validation.svg)

圓點表示各組最佳輪次，曲線在早停或達到輪次上限時結束。這是同一個 224 px DINOv2 設定下的驗證集比較。學習率調整屬於事後分析，不能推論 LoRA 在所有設定下都領先。

## 實驗與工程紀錄

| 階段 | 主要決策與證據 |
|---|---|
| [M1 資料稽核](reports/M1_summary.md) | 核對 30,805 位病人的切分、像素重複與快取完整性，固定切分雜湊。 |
| [M2 線性探測](reports/M2_summary.md) | 凍結骨幹，建立混合精度、早停、最佳權重與驗證機率封存。[逐類分析](reports/M2_analysis.md) |
| [M3 類別不平衡](reports/M3_summary.md) | 加權 BCE 使驗證集 macro AUROC 增加 0.00284。主要指標與平均精確率的變動方向不同。 |
| [M4 微調比較](reports/M4_summary.md) | 對照可訓練參數、顯存峰值與每輪時間。336 px 僅用於驗證集分析。 |
| [M5 預訓練來源](reports/M5_summary.md) | 用同尺寸比較來源、用同骨幹比較輸入尺寸。[正式機中斷與復原](reports/M5_incidents.md) |
| [M6 正式評估](reports/M6_summary.md) | 依[事前清單](reports/M6_manifest.md)排除 12 張後，B 的 macro AUROC 為 0.83372。[清理後完整結果](reports/M6_clean.md) |

**B、C 的 RAD-DINO 預訓練看過全部 NIH 影像（含 val 與 test）。** 表內 M6 的 B 為 RAD-DINO 518。

### 統計與驗收

- [驗證集閾值](src/chestxraylab/evaluation.py)逐類取敏感度至少 0.80 的最高觀察閾值，同分算陽性。所有分群沿用原閾值。AUPRC 採 average precision，解讀時須對照盛行率，val 與 test 的 AUPRC 不可直接比較。
- [病人 bootstrap](src/chestxraylab/bootstrap.py)固定種子 42，重抽 2,000 次。模型間逐輪配對相減，再取 95% 百分位區間。重抽中若某類只有單一標籤，該類和該輪完整 macro 無效，報告列出有效輪數。
- [熱力圖計分](src/chestxraylab/localization.py)將原生網格峰值格心映回 1024 × 1024，每張影像每類計一次。B 在 880 張有框影像中命中 461／984 個影像與類別組合。
- [AI-Flow](reports/AI-Flow.md)分開產測、實作和獨立審查。結案時有 14 張工程票、4,802 項鎖定驗收及 143 項專案測試。T06 在 181 項測試全過後，審查仍發現浮點閾值造成的誤判。[修正紀錄](reports/M6_engineering.md) · [流程改善交接](reports/AI-Flow-handoff.md)

## 資料

- 資料集：NIH ChestX-ray14，下載頁 https://nihcc.app.box.com/v/ChestXray-NIHCC
- 提供者：NIH Clinical Center。使用不受限，但需註明下載來源、致謝 NIH Clinical Center 並引用論文
- 引用：Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* IEEE CVPR 2017.
- 胸管標註：NEATX（https://zenodo.org/records/14944064），CC BY-NC-SA，標註者不是醫師，只用於分群報告

原始資料不進版控。

## 接續與回歸

在已有資料的機器沿用 M1，不需重新切分或重建快取。PowerShell 在專案根目錄執行以下唯讀盤點與測試。

```powershell
$env:PYTHONIOENCODING = "utf-8"
uv sync --locked
uv run --locked python scripts/handoff.py --check
uv run --locked python scripts/jobs.py status linear_probe
uv run --locked python scripts/jobs.py status weighted_probe
```

T07 改動共用訓練程式，舊 linear_probe 會顯示輸入變動，依 [M2 原版本與四份雜湊](reports/M3_baseline.md#基準追溯) 核實。保留原任務狀態與有效成果。

只有準備首次訓練且沒有既有成果時才執行 `uv run --locked python scripts/jobs.py check linear_probe`，須通過主機與 CUDA 測試。授權、長任務及失敗處理見 [AI-Flow 操作](docs/AI-Flow.md)。M6 已完成正式評估，不得重跑。

## 在另一台機器重建資料

影像、中繼資料、胸管標註與模型權重都不進版控，換機器要重新取得。切分不用重做：`data/splits/split_v1.csv` 跟著 repo 走，讀取時會驗證 SHA-256。

1. `git clone` 後執行 `uv sync`
2. 從 [NIH 官方下載頁](https://nihcc.app.box.com/v/ChestXray-NIHCC)手動下載下列檔案，放進 `data/raw/meta/`：
   `Data_Entry_2017_v2020.csv`、`train_val_list.txt`、`test_list.txt`、`BBox_List_2017.csv`
   （`README_CHESTXRAY.pdf`、`FAQ_CHESTXRAY.pdf`、`LOG_CHESTXRAY.pdf` 是說明文件，可一併下載備查）
3. 從 [NEATX 的 Zenodo 頁面](https://zenodo.org/records/14944064)下載 `NIH-CX14_TubeAnnotations_NonExperts_aggregated.csv`，放進 `data/external/`
4. `bash scripts/download_images.sh 0 1` 下載影像（可續傳；想並行就開 4 個終端分別跑 `0 4`、`1 4`、`2 4`、`3 4`）
5. 只在缺少影像的新環境，依原始 M1 報告核對原始檔與 512 px 快取。已有完整資料的環境跳過重建。切分永遠沿用版控檔案。
6. 核對 [RAD-DINO 公開清單](reports/M5_overlap.md)，執行上述回歸。

磁碟需求：壓縮檔約 45 GB，解壓後約 45 GB。壓縮檔在 MD5 相符且解壓完成後可以刪除。

## 限制

- **預訓練重疊**，RAD-DINO 預訓練看過全部 NIH 影像（含 val 與 test）。[清單核對](reports/M5_overlap.md) 不能排除 DINOv2 也有重疊
- **樣本限制**，224 px 可能丟失小病灶細節。Hernia 在 val 只有 14 張陽性。NEATX 只有氣胸陽性，分群 AUROC 無法估計
- **非醫療用途**：結果不可用於診斷、分診或任何臨床決策
- **單一機構**：資料全部來自 NIH Clinical Center
- **標籤有雜訊**：標籤是用 NLP 從放射科報告抽取的，官方估計正確率高於 90%，不是醫師逐張標註
- **官方 test 與訓練集組成不同**：test 的異常比例與床邊拍攝（AP）比例都明顯較高，val 與 test 的分數不能直接比
- **資料內有重複影像**：NIH 於 2026-10-09 公告有像素完全相同的影像掛在不同病人名下，部分橫跨官方 train 與 test
