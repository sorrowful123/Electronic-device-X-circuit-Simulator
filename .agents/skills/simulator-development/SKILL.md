---
name: simulator-development
description: Use when a simulator task starts in a fresh chat or cloud checkout, an engineering or scientific decision needs recording, tests discover zero cases, or work needs a handoff across models or plugins.
---

# 模擬器開發交接索引

以可重現的證據定位工作。根目錄 [AGENTS.md](../../../AGENTS.md) 保存工作流程。這份索引可直接以文字閱讀，不需外部 Skill 或前次對話。

| 要查的問題 | 來源 |
| --- | --- |
| 上次停在哪裡、接下來先做什麼 | [最新交接](../../../docs/DEVELOPMENT_HANDOFF.md) 與當前 Git 差異 |
| 哪些可執行、如何驗證、有哪些失敗 | [開發進度](../../../docs/DEVELOPMENT_STATUS.md) 的基準指令、已知問題與程式碼 |
| 哪些只是目標 | [概觀](../../../docs/PROJECT_OVERVIEW.md) 和[架構](../../../docs/ARCHITECTURE.md) |
| 討論共識存在哪裡 | [決策索引](../../../docs/decisions/README.md) 的 technical（TDR）與 scientific（SDR） |

## 一個交接例子

修改 Bernoulli 函數時，近零展開的推導、適用區間和導數極限屬 SDR。Dense 與 Sparse 共用函數的呼叫介面屬 TDR。將兩筆互相連結，在進度記錄邊界測試結果，在交接留下下一個尚未通過的案例。

## 常見誤讀

- 規格中的參數只在對應決策核准的範圍內生效。查決策狀態與證據。
- `Ran 0 tests` 無法證明功能。查進度裡的可重跑檢查，分開回報驗證範圍。
- 本機提交、遠端分支與同名對話是不同識別資訊。依 AGENTS.md 的收尾步驟核對推送結果。
