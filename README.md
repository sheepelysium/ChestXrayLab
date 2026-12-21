# ChestXrayLab

在 NIH ChestX-ray14 上比較 14 類多標籤影像分類的微調策略與預訓練來源，並驗證 AI-Flow 工程流程。**非醫療用途**，不可用於診斷或臨床決策。

## [M6 最終結果](reports/M6_summary.md)

官方 test 共 25,596 張、2,797 人。RAD-DINO LoRA 518（B）取得 **macro AUROC 0.83373**，95% 病人 bootstrap 區間為 0.82697–0.83934。相同 224 尺寸下，RAD-DINO（C）為 0.82538，DINOv2（A）為 0.80738。排除事前指定的 12 張後排名維持不變。

**最需要留意的分群差距**出現在氣胸陽性影像。B 的有胸管召回率為 98.92%，無胸管為 75.64%，差 23.28 個百分點。這提示可能存在捷徑學習，無法單憑分群認定因果。**RAD-DINO 預訓練看過全部 NIH 影像（含 val 與 test）**，結果不能當成獨立外部驗證。

[M1 已交付](reports/M1_summary.md)。[M2 正式實驗](reports/M2_summary.md) 凍結 DINOv2 骨幹，只訓練線性分類頭。第 14 輪在 8,783 張驗證影像上取得最佳 macro AUROC **0.759394**。

## 架構

鎖定切分與中繼資料依影像、病人對齊 → 512 px 灰階快取 → 三色版、訓練增強與正規化 → ViT-B/14 的 CLS 特徵 → 14 個 logits。只有影像送入分類器。訓練使用 BCEWithLogitsLoss，評估時逐類 sigmoid。M2 凍結骨幹，按 val macro AUROC 早停，最佳分類頭與當輪驗證機率留在本機。每輪 loss、時間、GPU 峰值與曲線輸出至 `reports/runs/linear_probe/`。

## 評估與驗收

- [逐類與 macro 指標](src/chestxraylab/evaluation.py) 以 average precision 表示 AUPRC，並列盛行率。val 與 test 的 AUPRC 不可直接比較。驗證集逐類選擇能達到 0.80 sensitivity 的最高觀察閾值，同分全納入，記下實際 sensitivity 和 specificity。呼叫端只傳入 val 選閾值。
- [病人 bootstrap](src/chestxraylab/bootstrap.py) 固定種子 42，採 2,000 次有放回整群抽樣，保留同病人的所有影像。比較版本時先核對影像與欄位同序，再以同一組樣本計算差異的 95% 百分位區間。每類報有效輪數，如重抽某欄僅單一標籤，該欄與該輪 macro 無效。
- [M6 輔助名單](reports/M6_manifest.md) 已事前定案，官方 25,596 張為主，另取同一次推論的 25,584 張作輔助分析。胸管分群只涵蓋氣胸陽性，以固定 val 閾值的 recall 和病人配對重抽的差異區間報告。詳見[官方統計](reports/M6_original.md)與[清理後統計](reports/M6_clean.md)。
- [熱力圖計分](src/chestxraylab/localization.py) 接收已對齊完整原圖的各類熱力圖和 1024 × 1024 座標框。每張影像每類只計一次，最亮網格中心落入任一同類框即命中。左上邊界包含、右下邊界排除，完全越界仍保留分母。B 在 880 張有框影像中命中 461／984 個影像與類別組合。

## 工程進度

M6 已完成 [A、B、C 三個模型](reports/M6_candidates.md) 和獨立拍攝方式基線。[實驗計畫](reports/M6_plan.md) 固定比較方向，正式機依 [M6 任務說明](docs/AI-Flow.md#m6-單次評估) 完成 val 核對，再對每個版本執行一次正式推論。T06、T12、T13、T14 的分群統計、Grad-CAM、配對分析及權重還原均通過獨立 Review。詳見 [M6 工程紀錄](reports/M6_engineering.md)。

[T04](tickets/T04.md)、[T05](tickets/T05.md)、[T08](tickets/T08.md) 已驗收。M2 已結案，[T01](tickets/T01.md) 報告產生器已通過[獨立審查](verdicts/T01.json)。詳見[正式報告](reports/M2_summary.md)與[逐類分析、環境及限制](reports/M2_analysis.md)。[T02 加權 BCE](tickets/T02.md)、[T03 微調策略](tickets/T03.md)、[T07 共用訓練](tickets/T07.md) 已驗收。[M3 比較報告](reports/M3_summary.md) 沿用 M2 基準，另訓練一次加權線性分類頭。[M4 已結案](reports/M4_summary.md)。224 px 主實驗的 LoRA 驗證集 macro AUROC 為 0.83549，336 px 敏感度分析為 0.84594。高解析度組僅用於 val。另見 [Full 學習率對照](reports/M4_full_v2.md) 與[工程驗收](reports/里程碑成果-M4-core.md)。[M5 已結案](reports/M5_summary.md)。LoRA 的 val macro AUROC 在 DINOv2 224 px、RAD-DINO 224 px、RAD-DINO 518 px 分別為 0.83549、0.85695、0.86994。**RAD-DINO 預訓練看過全部 NIH 影像（含 val 與 test）**，DINOv2 的 NIH 重疊未知。詳見[預訓練清單](reports/M5_overlap.md)與[任務中斷及復原](reports/M5_incidents.md)。詳見[驗收紀錄](reports/AI-Flow.md)及 [AI-Flow 改善交接報告](reports/AI-Flow-handoff.md)。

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
