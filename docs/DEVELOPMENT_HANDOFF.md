# 最新交接

**2026-12-21 · 開發線 `work` · M0 實作中**

## 本次留下的工作

專案負責人指定從 M0 ADEngine 開始規劃與測試驅動開發。[M0 實作計畫](superpowers/plans/2026-12-21-m0-adengine.md)已提交於 `f6cf301`。已選 A，逐項 TDD，最後獨立審查。[元件 MVP 草案](superpowers/specs/2026-12-21-device-mvp-design.md)的其他部分仍待審閱。

- 從 GitHub 開新任務請選 `work`，M0 程式基準為 `9d29379`。用 `git log -1 -- docs/DEVELOPMENT_HANDOFF.md` 查交接提交，按 [AGENTS.md](../AGENTS.md) 回讀遠端。
- 原雲端工作區另有八份未追蹤的 `參考用/` 說明，這次不納入提交。新檢出可能沒有該目錄。尚未取得一維模擬器、尺度化與電路建模的參考原件，引用前核對來源、授權、單位和適用條件。
- [基準結果](DEVELOPMENT_STATUS.md)包含臨時檢查的 14 個失敗及數值參考。基準盤點時 unittest 探索為 0 項。切勿將參考值檢查視為修正完成。

- M0-1　匯入、模式驗證與獨立 ADContext 完成，6 項測試通過。

- M0-2　逐分量比較、Dense 維度防護與一般運算回歸，累計 15 項通過。

- M0-3　aux1、aux2 共用穩定公式，累計 19 項通過。

## 接下來

依計畫中第一個未完成項目接手，最後獨立審查。
