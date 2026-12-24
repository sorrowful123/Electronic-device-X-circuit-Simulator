# 電路圖編輯與求解 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal**　畫電路、重用自訂元件、執行 DC 與暫態並重現半波整流。
**Architecture**　SVG 編輯器保留接腳連線，Python 依圖面展開子電路，再交 MNA。
**Tech Stack**　Python、SciPy、原生 JavaScript、Playwright。
**Spec**　[電路圖設計](../specs/2026-12-24-schematic-design.md)

## Global Constraints

既有 `python3 -m gui` 和 Poisson 頁仍能用。資料用 SI。保留端點草案與其他分支。

## Review Focus

1. 兩份子電路內部節點不同名。
2. 控制端不能汲取電流，電感歷史只在收斂後更新。
3. 外部模型、斷線及無效 JSON 不得靜默求解。
4. 移動或旋轉時端點識別不變，交叉導線不短路。
5. 修改後不可顯示過期曲線。

### 1　電感與放大器

- [x] 在 `tests/test_circuit_extra.py` 以 `assertAlmostEqual(p.current["L"], .5)` 核對 1 Ω、1 H、1 V 階躍第一秒，另驗差動增益及回授。
- [x] 跑 `python3 -B -W error -m unittest tests.test_circuit_extra` 確認缺元件。
- [x] 在 `circuit/elements.py`、`solver.py`、`__init__.py` 加入 `Inductor(name,p,n,inductance)`、`Amplifier(name,p,n,plus,minus,gain)` 與輔助電流列。
- [x] 重跑並通過，按路徑提交。

### 2　圖面轉換

- [x] 在 `tests/test_schematic.py` 以兩份分壓器驗證 `assertAlmostEqual(v, .5)` 及獨立性，拒絕未綁模型、無效接腳與斷線。
- [x] 跑 `python3 -B -W error -m unittest tests.test_schematic` 確認缺少轉換。
- [x] 在 `gui/schematic.py` 建立 `solve_schematic(data: dict) -> dict`，接受 parts、wires、models 及分析設定，用等價集合合併接腳。由 `gui/server.py` 提供 `POST /api/circuit`。
- [x] 重跑並通過，按路徑提交。

### 3　電路頁

- [x] 在 `tests/schematic_browser.py` 測新增、吸附、移動、旋轉、復原、JSON 來回、子電路實例及失效結果。對照整流輸出的 `assertAlmostEqual(ripple, .862975, places=4)`。
- [x] 跑 `python3 -B -W error -m unittest tests.schematic_browser` 確認缺少頁面。
- [x] `gui/static/schematic.html`、`schematic.css`、`schematic.js` 負責畫面與 SVG 操作，`gui/static/index.html` 及 `gui/server.py` 加入口與靜態資源。
- [x] 驗證 Chromium、`python3 -B -W error -m unittest discover`，提交後獨立審查，記錄結果。
