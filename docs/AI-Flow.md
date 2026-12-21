# 從 M2 接手

非醫療用途。M1 基準為 `8bcf6a9`，沿用總結與切分證據，禁止重跑或補造 M1 票。工程驗收通過即依依賴推進。權限依當次對話，這份文件不授權開批。

## 本機檢查

Windows PowerShell 先設 `$env:PYTHONIOENCODING="utf-8"`。用 uv 管理 Python，正式實驗使用規格的 3.11。只在新環境安裝鎖定依賴，避免替換其他環境。

1. `uv run --locked python scripts/handoff.py --check` 核對 Git、M1 證據、票券依賴、任務、tests/ 與完成票的鎖定回歸。pytest 失敗會回傳非零。changes 非空先檢視，不開批。independent 只表示沒有等待中的正式任務。選票時另查上游票的 feat 提交與鎖定前審查結果，遵守當次重試上限。
2. `uv run --locked python scripts/jobs.py status linear_probe` 查狀態。成功狀態必須與程式、輸入簽章及四份成果一致才能放行 T01。舊成果失配先核對，不刪檔重跑。
3. 只有使用者在家中正式機設定 `git config --local aiFlow.trainingHost ([System.Net.Dns]::GetHostName())`。兩機都有同型 GPU，不自動登記。確認 train／val 快取與環境後用 `uv run --locked python scripts/jobs.py check linear_probe`，不下載模型。未登記、技術測試失敗或略過、已有產物都禁止開始。
4. 家中正式機預檢通過後，由使用者或取得使用者當次明確授權的主對話助理將 check 換成 start，啟動並監控指定訓練。每次授權只涵蓋指定的單次訓練，不含自動重啟、其他實驗、權重下載或官方 test。票券自動實作者仍禁止啟動訓練。不要直接執行 06 腳本。status 查詢、stop 要求結束，心跳 15 秒，逾時 24 小時。日誌在 `.cache/jobs/linear_probe/`。best.pt 只供重建最佳模型，不支援中斷續訓。
5. 訓練成功後先檢查 history.json、curves.png、best.pt、val_probs.npy。只在獲准後提交可分享的結果摘要與曲線，禁止提交原始資料、逐張預測、權重、快取或本機日誌。T01 維持原本的正式成果門檻。

## v1.1.1 鎖後複審

已整合上游 c1c95b3。完整版同票同一驗收鎖的 Review 跨執行合計最多三次，保留重大缺陷及必要證據檢查。沿用本專案的 Python 3.11、GPT 角色及正式任務限制。詳細規則見 [v1.1.1](AI-Flow-v1.1.md)。

## v1.1 整合

上游 [b8e13d2](https://github.com/sheepelysium/AI-Flow/commit/b8e13d2796b0fa2dcd1ee4df25b01d4ef89079dd) 的[驗收與恢復規則](AI-Flow-v1.1.md)適用於本專案。保留 GPT 訂閱分開呼叫、家中正式機、任務簽章、保護檔案和既有 Lite 單次實作限制。使用長等待，完成後讀取摘要。

舊版修正歷史見 reports/AI-Flow.md 與 Git。升級不重置同版額度。舊票遇到已用完的修正額度時只允許複審，仍阻塞則停票。新版的本機歷史在 .cache/ai-flow，不提交。未執行上游付費 A/B 試驗。

## 工程批次

- 僅本專案依使用者決定採 GPT 訂閱。實作使用 `codex exec` 的 GPT-6.3-Astra，沿用 CLI 實作推理設定。驗收測試、規格檢查及 Review 使用 GPT-6.3-Astra low，另開唯讀、非持久工作階段。兩角色同屬 OpenAI，無跨家族獨立性，據實記錄。未啟用此專案例外時沿用跨家族限制。額度僅作提示，不能自動換供應商。
- 指定票的模型用量、本機提交、驗收鎖定均須當次授權。工作區乾淨後用 `uv run --locked python scripts/autopilot.py T02 T03 --milestone Core` 這類明列票號的命令。除非另獲授權，禁用推送。Lite 也會自動提交，不能用於已鎖票。
- 完整流程先驗基準與模型，再由 verifier 產生測試及空殼、盲寫與核規格。鎖定前每條要有實際執行的紅燈測試。通過規格檢查後才建立 `accept/Txx`。實作者不得更動 scripts/、prompts/、流程設定、基準證據、受保護檔案、驗收或既有測試。
- 實作後依次做鎖定驗收、完整 tests/、跨票回歸與獨立工作階段 Review。一般失敗最多三輪，鎖定後規格問題直接停止該票及下游，保留 WIP 交由使用者決定。工具、登入、額度或逾時錯誤停止該批，排除後從原票狀態恢復。禁止重建或移動驗收標籤。
- [工程紀錄](../reports/AI-Flow.md) 匯整既有成果與限制。開發中先分開實驗與純程式票；依賴正式結果的票必須列出「需要任務」或依賴已有結果的前置票。後續模型實驗須另行接上受管理任務，不能由實作者自行啟動。

## M3 加權線性探測

家中正式機使用 Python 3.11 與鎖定環境。先依 [M3 基準](../reports/M3_baseline.md#基準追溯) 核對 M2 歷史任務，再以 `python scripts/jobs.py status weighted_probe` 確認狀態。有效結果不重跑。

只在尚無結果且獲當次指定授權時，依序執行 `python scripts/jobs.py check weighted_probe` 與 `python scripts/jobs.py start weighted_probe`。啟動前須確認 CUDA、鎖定切分、影像快取、DINOv2 本機版本與基準產物。訓練入口也會離線複查。以 status 監控至結束，若失敗保留現場，重啟須重新授權。不可用新程式重算舊簽章來取代歷史紀錄。

## M4 正式任務

依 [M4 計畫](../reports/M4_plan.md) 沿用 M3 基準。T09 修改共用程式後，M2、M3 任務狀態會顯示輸入變更。以原版本及 [M3 報告](../reports/M3_summary.md) 所列 SHA-256 追溯。不得重新訓練基準或修改舊任務狀態。

在正式機以 Python 3.11 於首次訓練前執行 `python scripts/m4_preflight.py` 核對兩個空輸出目錄。分別使用 `python scripts/jobs.py check m4_lora` 與 `python scripts/jobs.py check m4_full`。各自取得當次指定授權並通過預檢才可將 check 換成 start，以 status 監控。兩組串行，後者只在前者產物通過後啟動。入口會複查該組輸出目錄、舊成果、主機和離線權重。每次僅啟動一次，失敗保留現場。高解析度需另外授權。

## M5 追溯

由 [M5 結案報告](../reports/M5_summary.md) 追溯正式結果。T11 更新共用訓練程式後，M4 的舊任務需用歷史版本校驗，禁止改寫任務狀態或重跑。[B 組中斷紀錄](../reports/M5_incidents.md) 說明舊版 m5_rad_lora_518 顯示 failed 的原因。只用 m5_rad_lora_518_single 和 m5_rad_lora_224_single 的成功產物。避免長時間持有 state.json，訓練期間可等待程序並查看日誌。jobs.py 的暫時寫入衝突重試不授權任何訓練重啟。

## M6 單次評估

**已完成，禁止重跑。** 下列為當次執行紀錄。查核請讀 [結案報告](../reports/M6_summary.md) 與任務 status。

[確認清單](../reports/M6_candidates.md) 限 A、B、C 與獨立拍攝基線。[計畫](../reports/M6_plan.md) 記錄固定配對、稽核與限制。只允許正式機按當次長任務授權操作。PowerShell 指定 `$env:UV_PROJECT_ENVIRONMENT=".cache/venv311"` 及 UTF-8，使用 `uv run --locked python scripts/jobs.py` 接以下參數。不要直接呼叫 13_m6.py。

1. 先查 `status m6_val`、`status m6_test` 和 .cache/m6 下的目錄。有輸出或中斷紀錄即停查，不移除檔案以重跑。確認工作區、來源、固定名單、模型及既有回歸後執行 `check m6_val`。check 只查主機、既有成果與前置測試，實際任務另查監控程序、CUDA、空間、雜湊與快取。
2. 以 `start m6_val` 啟動並用 `status m6_val` 監控。8,783 張全量 val，前 64 張用合成框，胸管標記和清理遮罩亦為合成。只用 3 次重抽驗證統計管線。禁止引用模擬分群結果。封存閾值須完全相符。因 AMP、梯度與分批差異，事前限定最大機率絕對差 0.005、各類判定翻轉率上限 0.001、macro AUROC 絕對差上限 0.0001。任一超限先查原因。
3. 僅在 val 成功、核對 .cache/m6/val/summary.json 中的 validation、工程已推送且具本次正式啟動權限後，才依序使用 `check m6_test`、`start m6_test`、`status m6_test`。正式入口會比對 val 任務簽章。各版本共用一個正式任務，無續跑。依監控日誌核對 A、B、C 及兩份 2,000 次重抽。需停止時用 `stop` 接任務名，停止不構成重啟授權。
4. .cache/m6/test 下的分片限本機分析。summary.json 的 original 為主結果，clean 為輔助，V 為拍攝基線，BA、CA、BC 依前者減後者。正式報告僅收錄彙總，逐類附盛行率及有效抽樣數。RAD-DINO 預訓練看過全部 NIH 影像（含 val 與 test）。非醫療用途。
