# 手繪區域與函數定義域 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal**　使用者在函數編輯器選取一塊手繪材料後，能在畫布及取樣讀值核對源項的作用範圍。

**Architecture**　單檔離線示範。材料畫布存區域編號，函數面板存所選編號與高斯參數。熱圖和取樣共用同一個判斷。

**Tech Stack**　HTML、Canvas 2D、JavaScript、Python unittest、Playwright Chromium。

**Spec**　[使用目的、取捨及示範假設](../specs/2026-12-23-region-domain-design.md)

## Global Constraints

實體座標以 μm 表示，強度為相對值。僅供預覽，保留 v4、M2 和現有資料格式。

## Review Focus

- 同色的 A、B 各自獨立。
- 有效零值須與區域外留白區分。
- 公式另有限制時，切換材料不得清除限制。
- 挖孔與復原後，讀值和畫面須同步。
- 390 px 寬的畫面上，觸控位置與實體座標須一致。

---

### Task 1　選取區域並驗證分布

**Files**　新增 `prototypes/Device-Lab-regions.html` 與 `tests/region_domain_browser.py`。

**Interfaces**　以左下角為原點，畫布 12 × 8 μm。預設 A、B 中心分別為 (4,4)、(9,4)，半徑 2 μm。`sample(x, y)` 回傳相對強度或 `null`。高斯預設中心 (4,4)、標準差 2 μm、振幅 1。

- [ ] 先寫瀏覽器測試，選 A 時驗證下列讀值，再用指標在中心挖孔、復原，並在 390 px 寬度重跑。以畫面像素和讀值分別核對。

  ```python
  self.assertEqual(values(), [1, None, None])  # (4,4), (9,4), (0,0)
  self.assertAlmostEqual(sample(5, 4), math.exp(-1/8))
  self.assertEqual(sample(4, 4), 0)  # 振幅改成 0
  self.assertIsNone(sample(4, 4))  # 還原振幅後另限 x ≥ 5
  self.assertIsNone(sample(4, 4))  # 切至不限材料，仍限 x ≥ 5
  self.assertAlmostEqual(sample(9, 4), math.exp(-25/8))
  ```

- [ ] 執行 `python3 -B -m unittest -v tests.region_domain_browser`，確認因示範頁尚缺而失敗。
- [ ] 建立離線頁。提供畫筆、橡皮擦、復原、區域選擇、可調高斯與可選的 x 下限。先檢查區域及公式條件，再於固定座標求值。切換至不限材料時只解除區域限制。
- [ ] 重跑上述瀏覽器測試與 `python3 -B -m unittest -v tests.function_editor_browser`。確認兩組皆通過且不發出網路請求。
- [ ] 核對文件及 `git diff --check`，依 [AGENTS.md](../../../AGENTS.md) 在交付時按路徑提交。
