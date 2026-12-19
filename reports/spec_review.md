# M2 至 M6 工程規格審查

2026-12-19，基準 `af975f1`。非醫療用途。只採用既有盤點報告、程式、環境與公開清單，未推論或評分官方 test。

## M1 交接與 M2 前置

- [M1 總結](M1_summary.md) 與兩份切分證據相對 `8bcf6a9` 無變動。CSV 的 SHA-256 與鎖檔相同。保留 train 77,706 張、val 8,783 張、官方 test 25,596 張、排除 35 張。沒有重建切分、影像或快取。
- 接管時只有 T01，依賴正式機的 `linear_probe`。尚無本機任務紀錄、曲線、權重、驗收標籤或已完成票。原始 `train_step` 的 8 個測試全部因未實作失敗，舊 handoff 卻回報一般回歸通過。移除此失敗豁免並保留 CPU、CUDA 與訓練前測試。
- 現有迴圈含凍結骨幹、AdamW、cosine、早停與儲存最佳分類頭。需讓程式拒絕非正式主機、覆寫既有結果與不完整切分對齊。最佳權重供推論用，缺少 optimizer、scheduler 和 RNG 狀態，不能宣稱可續訓。AMP 溢位時若跳過參數更新，排程也應暫停，見 [PyTorch AMP](https://docs.pytorch.org/docs/main/notes/amp_examples.html)。
- 規格指定 Python 3.11，現存環境為 3.12.11，符合套件宣告的 3.11–3.12 範圍。應分開記錄測試和正式訓練環境。RTX 5080 在兩台機器都有，不能用硬體推斷主機身分。

## M3 統計口徑與 M4 公平性

- 正類權重只用鎖定 train 的陰性數除以陽性數。選模型只看 val macro AUROC，平手留最早 epoch。建議 AUPRC 固定為 [average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)，同列盛行率。val 與 test 的 AUPRC 不可直接比較，precision、F1 亦同。
- 每類以分數大於或等於閾值為陽性。取 val 達到 0.80 sensitivity 的最高觀察分數，保留所有同分者，記錄實際 sensitivity、specificity。Hernia 在 val 只有 14 張陽性，至少要命中 12 張，閾值不穩。不同病例組成仍可能改變 AUROC 與 sensitivity。
- 病人為抽樣單位，每次納入被抽中病人的全部影像，重複抽到就重複計權。版本差使用同一組病人抽樣與相同影像順序。建議 2,000 次、seed 42、95% 百分位區間。單類別重抽時記錄受影響指標無法估計的次數，禁止將缺失值當成 0 或變動 macro 的類別數。
- 三策略固定相同 DINOv2 骨幹、224 px、切分、增強、loss、有效 batch、預算與早停規則。保留每輪訓練秒數、整輪秒數、GPU 峰值（GiB）、參數量與實際 val 成績。只有設定與資料一致才沿用已有結果。較高解析度的敏感度分析只看 val。
- 本機 Transformers 5.24.1 的注意力投影為 `q_proj`、`v_proj`。凍結式 probe 的 `no_grad` 不能套用到 LoRA。M4 整合已將 [PEFT](https://huggingface.co/docs/peft/en/package_reference/lora) 納入專案依賴，仍須驗證實際掛載層與梯度。這是受保護設定的整合工作。

## M5 來源與重疊

已完成[來源清單核對](M5_overlap.md)。RAD-DINO 預訓練看過全部 NIH 影像（含 val 與 test）。只能比較這兩份釋出權重在指定流程下的結果，無法隔離預訓練領域、影像重疊與解析度的個別效果。512 px 快取放大至 518 px 不會恢復細節。

## M6 規格修訂與待核對項目

1. [盤點 §6](01_inventory.md) 中的 NEATX 3,543 張全是氣胸陽性。官方 test 的 2,665 張氣胸陽性中，有胸管 1,021、無胸管 739、未標 905。未標者不併入無胸管。兩組都沒有陰性，無法定義假陽性率或 [AUROC](https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc)。不補共用陰性、不填 0 或 0.5。
2. 依使用者決定，各組列影像及病人數、TP、FN、固定 val 氣胸閾值的 recall，報有管減無管的 recall 差與區間。按病人共同重抽後才分組，保留跨組病人關聯。官方與清理後各算一次。分數差只能提示可能的捷徑，不能證明因果。NEATX 為非醫師標註且限非商業使用。
3. §7 的 View Position 基線與 §8.3 禁令衝突。使用者核准僅限獨立稽核，以 train 內 PA、AP 各自每類陽性比例作為分數，閾值仍取自 val。影像模型始終禁止輸入此欄。
4. §6.1 預估移除 15 張。[M1 掃描 §3.1](02_verify_images.md) 可核實的跨組衝突群 5 移除 1 張，test 內同標籤群 13、16、25 各移除 1 張，衝突群 8、11、18、20 各移除 2 張，共 12 張。唯一已確認跨組近似配對同標籤且只有 1 張在 test，不增減。其餘感知雜湊候選未見確認依據。2026-12-19 使用者確認只依已確認證據排除 12 張，兩組未確認近似配對全部保留。詳見[輔助清單與各類變化](M6_manifest.md)。
5. [盤點 §5](01_inventory.md) 的 984 個框全在官方 test。熱力圖方法、影像座標映射、同類多框命中規則與版本清單須於評估前固定。建議每影像每類計一次，最亮點落入任一同類框即命中。在同一次推論取得所需資訊，禁止查看結果再改方法。
