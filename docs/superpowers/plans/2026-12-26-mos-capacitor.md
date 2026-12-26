# 一維 MOS 電容 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用閘壓掃描量出理想 MOS 的表面電位、載子剖面、閘極面電荷和準靜態 C–V。

**Architecture:** 氧化層與矽共用介面節點，對照消去氧化層的邊界模型。以半無限矽第一積分核對兩路離散解。

**Tech Stack:** Python、NumPy、SciPy、Mesh1D、共用阻尼 Newton 和線性求解入口。

**Spec:** [已確認的範圍](../specs/2026-12-26-mos-capacitor-design.md)

## Global Constraints

300 K、5 nm SiO₂、均勻 P 型矽受體濃度 10²² m⁻³、理想平帶電壓 0 V、背接地。矽採 Boltzmann 統計和完全游離。SI 制，電荷與電容按單位面積計。

## Review Focus

平帶附近避免消去誤差。介面只積分矽側半格。負閘壓的閘極電荷為負。失敗點不得顯示有效數值。準靜態電容需與電荷斜率一致。

---

### Task 1: 半無限矽參考解

**Files:** 新增 `device/mos.py` 及 `tests/test_mos.py`。

**Interfaces:** 沿用 `device.pn` 常數。`reference(gate: float) -> Reference` 含 `surface, charge, capacitance`。

- [ ] 平帶、微小偏壓、累積與強反轉先驗下列條件。

```python
self.assertAlmostEqual(reference(0.).capacitance, .0018537146, places=10)
self.assertLess(reference(-1e-10).charge, 0.)
self.assertAlmostEqual(reference(.7848253632).surface, .714317152, places=8)
```

- [ ] 執行 `python3 -B -W error -m unittest tests.test_mos` 確認缺少參考解。
- [ ] 穩定計算指數餘項，依第一積分與氧化層壓降用 brentq 解表面電位，平帶取極限。
- [ ] 重跑同一命令，確認通過。
- [ ] 按路徑提交參考解與測試。

### Task 2: 氧化層網格與等效邊界

**Files:** 擴充 `device/mos.py` 與 `tests/test_mos.py`。

**Interfaces:** `MOSCapacitor(segments=512, *, oxide_cells=5, depth=2e-6)`，零氧化層格數代表等效邊界。`solve(gate, previous=None, *, max_iterations=50, linear_solver=None) -> Point` 提供三個比較量、電位、電場、矽載子和電荷收支。

- [ ] 新增介面權重、三解交叉比較、電荷收支、微分及無效輸入測試。

```python
self.assertAlmostEqual(full.surface, reduced.surface, delta=1e-9)
self.assertLess(abs(full.charge + full.silicon_charge + full.back_charge), 1e-11)
self.assertAlmostEqual(full.capacitance, (plus.charge-minus.charge)/2e-5, delta=1e-8)
```

- [ ] 重跑 Task 1 的命令，確認新案例先失敗。
- [ ] 矽側從介面向背面漸疏。組裝電位通量差、矽側載子電荷與解析斜率，使用阻尼 Newton。收斂後對閘壓微分，用同一工作點的 Jacobian 解靈敏度。
- [ ] 重跑測試並以 128、256、512、1024 段比較三解誤差，另查矽厚度影響。
- [ ] 按路徑提交兩種離散解與測試。

### Task 3: 閘壓掃描、圖與交接

**Files:** 新增 `examples/mos.py`、`tests/test_mos_example.py`。更新 README、架構、研究決策、進度、交接。

**Interfaces:** `python3 -B -m examples.mos OUTPUT` 由平帶分向 −0.5、+1.2 V 掃描，步距 0.025 V。輸出 JSON 和可離線查閱的圖，突出累積、空乏、反轉。

- [ ] 驗證成功時 69 點、負偏壓的電荷符號和失敗時無假資料。

```python
self.assertEqual(len(rows), 69)
self.assertLess(rows[0]["charge"], 0.)
self.assertNotIn("capacitance", failed)
```

- [ ] 執行 `python3 -B -W error -m unittest tests.test_mos_example` 確認新測試失敗。
- [ ] 實作 `scan(segments=512, *, max_iterations=50) -> list[dict]` 和輸出，保留各方向失敗／跳過紀錄。
- [ ] 以 `python3 -B -W error -m unittest discover -q` 及實際報告核對圖表、數據和誤差。
- [ ] 更新研究紀錄及交接，檢查差異後按路徑提交。
