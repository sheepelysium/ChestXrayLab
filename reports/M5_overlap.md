# M5 前置核對 · 預訓練資料與輸入

非醫療用途。本頁是實驗前的資料來源查核，後續結果見 [M5 結案](M5_summary.md)。**RAD-DINO 預訓練看過全部 NIH 影像（含 val 與 test）**。

## 清單核對

2026-12-19 取自 Microsoft [RAD-DINO 模型卡](https://huggingface.co/microsoft/rad-dino)所列的 [training_images.csv](https://huggingface.co/microsoft/rad-dino/blob/110cbc18d5133582e320b43d53bf5c44e410c936/training_images.csv)。檔案為 94,929,974 bytes，SHA-256 為 `baab4b9b33f036deb38298b46095de32e39fbc86ffb7c153f1e160c6ce2db007`，與來源的 X-Linked-ETag 相同。清單只放在已忽略的 `data/external/rad-dino-training_images.csv`。

重現時先驗證清單摘要及 [split_v1.sha256](../data/splits/split_v1.sha256)。以 UTF-8 CSV 讀取 `rel_image_path`，只取路徑以 `NIH_CXR8/` 開頭的列，取最後一段含副檔名的檔名。得到 112,120 列、112,120 個獨立檔名，切分表外 0 張。各組用 `image_id` 集合取交集，鎖定 test 名單與官方 `test_list.txt` 的對稱差為 0。未讀取 test 影像或預測值。

| 鎖定組別 | 影像數 | RAD-DINO 交集 | 預訓練限制 |
|---|---:|---:|---|
| train | 77,706 | 77,706 | 預訓練看過全部 NIH 影像（含 val 與 test） |
| val | 8,783 | 8,783 | 預訓練看過全部 NIH 影像（含 val 與 test） |
| 官方 test | 25,596 | 25,596 | 預訓練看過全部 NIH 影像（含 val 與 test） |
| excluded | 35 | 35 | 預訓練看過全部 NIH 影像（含 val 與 test） |

自監督預訓練的影像曝光會影響比較的獨立性，清單無法證明模型用過分類標籤。模型卡說明公開權重和論文實驗版本不同，不引用論文數字作為本專案實測值。[DINOv2 論文 §3](https://arxiv.org/html/2304.07193v2) 記載 LVD-142M，無法從該文排除 NIH 重疊，記為未知。

## 原生輸入

- [DINOv2 設定](https://huggingface.co/facebook/dinov2-base/blob/main/preprocessor_config.json) 把短邊縮放到 256，中央裁切 224 × 224。RGB 平均值為 (0.485, 0.456, 0.406)，標準差為 (0.229, 0.224, 0.225)。
- [RAD-DINO 設定](https://huggingface.co/microsoft/rad-dino/blob/main/preprocessor_config.json) 的短邊、裁切邊長都是 518，三色版各用平均值 0.5307、標準差 0.2583。
- M2 的驗證影像直接縮放至 224，視野與原生中央裁切不同。M5 實驗前記下實際處理方式、權重版本及資料來源，條件相同才重用結果。若受 16 GB 限制改用共同解析度，列出兩側差異與影響。解析度、前處理和資料重疊皆會干擾來源比較。
