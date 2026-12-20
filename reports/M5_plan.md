# M5 實驗計畫｜DINOv2 與 RAD-DINO 的 LoRA 比較

本計畫為執行前定案。依 [DEV_SPEC §5.2、§5.5、§6、§7](../DEV_SPEC.md)、[M4 結案](M4_summary.md) 與[預訓練清單核對](M5_overlap.md) 制定。非醫療用途。

**RAD-DINO 預訓練看過全部 NIH 影像（含 val 與 test）**。DINOv2 的 NIH 重疊未知。目標是比較公開權重在指定微調流程下的驗證表現與成本。即使 RAD-DINO 勝出，也無法把差異完全歸因於胸部 X 光預訓練。

## 1. 先固定要回答的問題

主比較採兩組各自的原生輸入邊長與正規化、相同的專案全圖驗證流程。使用 14 類等權 macro AUROC，以 RAD-DINO 減 DINOv2 為差值。採雙向比較，不預設哪個版本較好。已於訓練前獲准依序執行 B 與 C 各一次。

| 角色 | 模型與輸入 | 執行方式 | 預訓練限制 |
|---|---|---|---|
| 主比較基準 A | facebook/dinov2-base，224 px | 沿用 m4_lora 第 8 輪，val macro AUROC 0.835486 | NIH 重疊未知 |
| 主比較 B | microsoft/rad-dino，518 px | 擬新增 m5_rad_lora_518，主差值 B − A | 預訓練看過全部 NIH 影像（含 val 與 test） |
| 同尺寸對照 C | microsoft/rad-dino，224 px | 擬新增 m5_rad_lora_224，報 C − A 及 B − C | 預訓練看過全部 NIH 影像（含 val 與 test） |

- C − A 控制輸入邊長與視野，仍包含正規化、語料與 NIH 曝光差異。B − C 描述 RAD-DINO 在兩種解析度下的差距。沒有 C 時，不能量化解析度在主差值中占多少。
- M4 的 DINOv2 336 px 對 224 px 提升 0.01046，支持檢查解析度，不能把這個數字直接從 B − A 扣掉。336 px 僅作 M4 敏感度證據，不上 test。BiomedCLIP 不在本輪範圍。
- B 若在預檢無法容納，先縮小實體微批與驗證批量，保留有效 batch 256。確有硬體或時間限制時，依 §5.5 在看結果前記錄原因並核准改用共同 224 px，C − A 成為降級比較，不能再稱已完成 518 原生組。相較 518，224 每邊少 294 px，會偏離 RAD-DINO 的預設輸入。若正式訓練途中失敗，保留現場，不自動重啟或換設定。

## 2. 輸入、版本與限制

- [DINOv2 處理器](https://huggingface.co/facebook/dinov2-base/blob/f9e44c814b77203eaa57a6bdbbd535f21ede1415/preprocessor_config.json) 短邊縮至 256 再中央裁切 224，mean (0.485, 0.456, 0.406)，std (0.229, 0.224, 0.225)。[RAD-DINO 處理器](https://huggingface.co/microsoft/rad-dino/blob/main/preprocessor_config.json) 短邊和中央裁切均為 518，三通道 mean 0.5307，std 0.2583。兩者各自從固定版本設定載入，先驗證再使用。
- 主比較的「原生」限定於邊長與正規化。沿用 M4 的 [build_transform](../src/chestxraylab/transforms.py)，灰階複製三通道，train 使用相同隨機裁切比例、旋轉與亮度對比增強，val 全圖縮放。這樣可保持視野與 A 一致。不得宣稱完整重現原廠處理器。若決定採原廠裁切和插值，A 的逐輪驗證及選模條件不符，需另訂比較，不能直接沿用該分數。512 px 快取放大至 518 無法還原原圖細節。
- 本機已核對公開清單 SHA-256 與切分摘要，詳見[來源證據](M5_overlap.md)。Microsoft 的清單覆蓋 train 77,706、val 8,783、官方 test 25,596、排除 35 張。影像曝光無法證明使用分類標籤。每份含 RAD-DINO 的表格、圖說及結果檔均加註「預訓練看過全部 NIH 影像（含 val 與 test）」。
- [公開權重](https://huggingface.co/microsoft/rad-dino) 與[RAD-DINO 論文](https://arxiv.org/html/2401.10815v1) 的訓練版本不同。論文以 518 px 評估 RAD-DINO，該文 DINOv2 對照為 ViT-G/14，與本案 ViT-B/14 不同。[DINOv2 論文](https://arxiv.org/html/2304.07193v2) 有多種評估尺寸，224 是本案選定的處理器輸出尺寸，不是模型唯一支援的解析度。本機 Hugging Face 快取尚無 RAD-DINO，需另行授權取得權重。先固定模型 revision、模型與處理器設定及權重 SHA-256，核對清單所屬版本。清單 revision 不能直接當作已取得的權重版本。

## 3. 共同實驗條件

只使用已鎖定的 train、val，病人交集為空。以 M4 既有設定為基準，影像模型僅接收影像，14 類標籤只作訓練和評估。各組從本身預訓練骨幹獨立初始化，禁止載入另一組已微調的分類頭。

- ViT-B/14、CLS 向量、線性分類頭。凍結基礎權重，12 層 q_proj、v_proj 共 24 處掛載 LoRA，rank 8、alpha 16，預期可訓練參數 305,678，需以實際模型驗證。
- 固定 seed 42、AdamW、學習率 0.001、weight decay 0、無 warmup、餘弦退火、AMP、加權 BCE。各類正類權重只用 train 陰性數除以陽性數，不裁切。沿用 M4 有效 batch 256，每輪 304 批，末批 138 張依實際段長加權。每個有效批至多更新一次。
- 最多 15 輪，按未捨入 val macro AUROC 選最高，平手留最早，連續 3 輪未改善早停。記錄每輪 loss、AUROC、學習率、GPU 配置峰值 GiB、訓練與整輪秒數、實體批量及總任務時間。不重跑挑種子。
- 以 dc620e0 時的 A 作歷史對照，已核對 jobs.py status m4_lora 通過。任務簽章 `11fafc6201aeca3ea75b87b5416eb3d206d79adf3fb3a42470f1404f90b046b2`，原始預測 SHA-256 `538ef1bbc29519d0a9cd6c43bd7b06be92b4995710899e6430766ca244c6a54b`。修改共用程式前保存並複核原始四份產物。程式變動時不得改寫舊狀態。

## 4. 工程順序與資源估計

1. 先補齊資源預檢。現有 T09 只切訓練前向與反向，[evaluate](../src/chestxraylab/train.py) 仍整批上 GPU。518 px 的一批 256 張 float32 RGB 影像約 786 MiB，8 個 worker 各預取 2 批時，單一 loader 光影像約 12.3 GiB，尚未含中間張量及其他程序。檢查主記憶體、鎖頁記憶體和顯存。不能僅靠調低訓練微批。建議 B 先用訓練微批 8、驗證批 16、預取 1 預檢，必要時縮小，不改有效更新量。A、C 優先沿用 M4 設定。
2. 擬議 T11 依賴 T07、T09，處理獨立驗證批量及預取限制。以合成模型驗證非整除尾批的 loss、預測順序、指標、無梯度與預設相容性。T07 已有來源切換，T03 已有 LoRA，不重寫。正式入口另核對 [模型結構](https://huggingface.co/microsoft/rad-dino/blob/main/config.json)、CLS 輸出、權重來源、正規化、LoRA 掛載及警語。現有 M4 verify_result 會要求相同正規化，不能直接套用，也不得放寬 M4 的驗收。
3. AI-Flow 開批須另獲模型、鎖定與提交授權。沿用 GPT 配置、獨立 Review、既有回歸及失敗保護。工程通過後由正式機以 jobs.py 逐組 check，再依當次指定授權串行啟動及監控。離線載入，獨立目錄，禁止覆寫、直接執行訓練入口或自動重啟。
4. M4 平均含驗證每輪 224 px 為 170 秒、336 px 為 406 秒。僅以面積外推，518 px 約 965 秒／輪，跑 9、12、15 輪約 2.4、3.2、4.0 小時。這是排程參考，非上限。影像 patch 數從 576 增至 1,369，注意力、微批及資料傳輸可能使實際耗時更長。以第一輪和穩定輪更新估算。C 依 224 實測每輪約 2.8 分鐘，9 至 15 輪約 26 至 43 分鐘。兩項合計按 9 至 15 輪粗估約 2.8 至 4.7 小時。均不含下載、驗收和配對分析。

## 5. 驗收與報告

- 檢查最佳輪 checkpoint、val_probs.npy、history.json、曲線均可讀且一致。按 image_id 升冪、相同 14 類與病人次序核對後，重算指標、最佳輪和閾值。每組機率應為有限的 8,783 × 14 矩陣。任何設定、切分或產物異常需停止受影響比較。
- T04 回報逐類與 macro AUROC、AUPRC（average precision），每類旁列盛行率，註明「val 與 test 的 AUPRC 不可直接比較」。只在 val 取 sensitivity 至少 0.80 的最高觀察閾值，保留同分，逐類報閾值、實際 sensitivity 和 specificity。Hernia 僅 14 張陽性，屬不穩定估計。
- T05 依病人進行 2,000 次有放回配對 bootstrap，seed 42，保留同病人全部影像，報 95% 百分位區間與有效次數。主要差值區間跨零時結論為方向未定，不宣稱等效。逐類比較列為探索。單一種子、同一 val 選模與評估不能代表跨機構泛化。
- 預計交付 reports/M5_summary.md、逐類比較、曲線、版本與重現步驟、耗時與限制，另記 AI-Flow 票數、重試、人工介入與可取得的 Token。缺值記無資料。M5 完成以工程與資料核對通過、比較可信且限制完整為準，不以某模型勝出為門檻。
- M6 前不跑官方 test。候選版本及 test 資格另由使用者確認。正式成績不能引用此處 val 分數替代。

## A 組原始成果 SHA-256

- reports/runs/m4_lora/history.json `27c79480e274b03557bf2185d9bc944921b62be92118f8fefe5d1d665f287bac`
- reports/runs/m4_lora/curves.png `7d5e2a3207e0bc4c02517250885114d7fa0cc61ab19ee078043cf891975f15d2`
- checkpoints/m4_lora/best.pt `2469327361a47fd50ac089690d55ce78ade94e78e1b1f64e618e05c44c43b8b7`
- checkpoints/m4_lora/val_probs.npy `538ef1bbc29519d0a9cd6c43bd7b06be92b4995710899e6430766ca244c6a54b`
