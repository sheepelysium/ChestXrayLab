# 從 M2 接手

DEV_SPEC.md 與 CLAUDE.md 的家教規則持續有效。M1 以 8bcf6a9 為基準，檢查總結及兩份切分檔。AI-Flow 只接剩餘工作，不建立假的 M1 完成票。T01 是 M2 訓練後的成果整理。M3、M4 的 loss 與 LoRA 練習已預留，待進入各里程碑才建立介面與測試。

## 目前可用的操作

Windows PowerShell 先設 `$env:PYTHONIOENCODING="utf-8"`。下列指令均在專案根目錄執行。

1. `uv run python scripts/handoff.py --check` 盤點 Git、基準、練習、任務與待辦。一般回歸只容許指定作業原本的 NotImplementedError。標準 pytest 仍會如實顯示待寫測試的失敗。changes 非空時只盤點，不自動提交。
2. 本人完成 train_step 後用 `uv run pytest tests/test_train_step.py` 及完整 pytest 驗證。需要提示時依序為觀念、方向、程式碼，一次一段。
3. 只在家中正式機由本人設定 `git config --local aiFlow.trainingHost ([System.Net.Dns]::GetHostName())`。不要在公司設定。先核對資料與環境，再用 `uv run python scripts/jobs.py check linear_probe` 檢查練習與主機限制。此檢查不下載模型、不驗證全部影像。
4. 取得訓練授權後，將 check 換成 start。用 status 查狀態、stop 要求結束，日誌在 .cache/jobs/linear_probe/。每 15 秒更新監控心跳，24 小時逾時。只使用 train 與 val，種子 42。原始 06 腳本沒有主機檢查，請使用管理入口。best.pt 只保存最佳權重，目前不能從中斷 epoch 續訓，不自動重跑。
5. 訓練成功後先確認 Git 變更，依對話授權分開保存程式與可提交報告。工作區乾淨且已取得實作者、模型用量及提交授權後，才用 `uv run python scripts/lite.py T01`。預設 Claude 實作、Gemini 檢查與審查。僅允許 Codex 時勿啟動。完成後以 Q1、Q2、Q6 練口試，等使用者確認再規劃 M3。

共用流程腳本與原專案的編號腳本同在 scripts/，均禁止實作者擅改。未來新增訓練功能放在 src/chestxraylab/，新入口需另行整合。
