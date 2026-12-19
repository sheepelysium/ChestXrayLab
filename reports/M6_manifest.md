# M6 輔助分析清單

2026-12-19 依使用者裁決定案。非醫療用途。此為評估前的資料稽核，沒有讀取模型輸出或執行 test。

[排除清單](M6_exclusions.csv) 只用於同一次推論之後的輔助分析。保留官方 25,596 張作為主要結果。依 image_id 套用遮罩後為 25,584 張。所有版本沿用同一清單，均須依當次授權先確認版本，每版只推論一次。官方與輔助結果各自按病人重抽，模型間同序配對，同一次比較沿用各模型在 val 固定的閾值。

## 清單來源與核對

- 以 [M1 掃描表 §3.1](02_verify_images.md) 的群號為 group_id。群 5、8、11、18、20 的原始標籤有衝突，對應的 9 張 test 影像列為 label_conflict。群 5 含已排除的 train_val 影像。
- 群 13、16、25 同標籤，依檔名排序各保留第一張，其餘 3 張列為 duplicate。群 15、23 與已確認的跨組近似配對各只含一張 test 影像且無衝突，全部保留。
- 舊估算為 15 張。感知雜湊候選中，距離 14 和 18 的兩對不同病人影像均無人工確認證據，四張全部保留。其他未確認配對同樣保留。沒有調整原始標籤、重切或刪除任何影像。
- 核對 [split_v1.sha256](../data/splits/split_v1.sha256) 後，要求清單的影像鍵唯一且全部位於官方 test。清單 SHA-256（UTF-8、LF、保留檔尾換行）為 `72f13296b81aedb34d6a4d394edef204ede8ea694d3104b08529091ec13921f8`。核對不符時停止評估。

## 各類少掉的陽性影像數

按 M1 報告逐張拆分多標籤。同一影像可計入多欄。

| 類別 | 減少張數 | 類別 | 減少張數 |
|---|---:|---|---:|
| Atelectasis | 1 | Hernia | 0 |
| Cardiomegaly | 0 | Infiltration | 4 |
| Consolidation | 0 | Mass | 0 |
| Edema | 1 | Nodule | 3 |
| Effusion | 2 | Pleural_Thickening | 1 |
| Emphysema | 1 | Pneumonia | 0 |
| Fibrosis | 0 | Pneumothorax | 2 |
