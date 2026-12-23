# 二維材料平移與源項座標 Implementation Plan

> **For agentic workers**　Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal**　讓使用者拖曳整區，並決定高斯分布是否一起移動。

**Architecture**　直接平移區域編號圖，保留孔洞。歷史記錄保留每區位移，依目前引用的區域與座標模式更新源項。

**Tech Stack**　離線 HTML Canvas、原生 JavaScript、Python unittest、Playwright、Chromium。

**Spec**　[二維材料平移與源項座標](../specs/2026-12-23-region-motion-design.md)

## Global Constraints

僅修改 `prototypes/Device-Lab-regions.html` 和 `tests/region_domain_browser.py` 及說明。每步 0.1 μm，等於 6 個取樣間距。預設固定位置。維持單檔、單一高斯及最近 24 步。

## Review Focus

1. 同色異區不得連動，同編號的分離筆跡須一起移動。
2. 重疊、越界及取消後不損失材料或重做紀錄。
3. 手機觸控向上拖曳時 y 增加，鬆手只提交一次。
4. 切換模式、引用區域或手動改參數後，復原只套用目前應有的位移。
5. x 下限平移後保留閉端點，分布中心可移出畫布而不被裁回。

---

### Task 1　材料平移

**Files**　上述 HTML 的畫布工具與手勢，以及瀏覽器測試。
**Interfaces**　沿用 `snapshot()`、`commit(before)`、`restore(from,to)`。新增 `translateRegion(s,dx,dy)`，回傳含新區域圖與位移的快照或錯誤提示。dx、dy 為整數步數。

- [x] 新增 `test_move_fixed` 系列，包含同色、分離筆跡、孔洞、取消、拒絕重疊與越界、復原及觸控。

```python
self.click("移動")
self.drag((4, 4), (4, 5))
self.assertAlmostEqual(self.sample(4, 5), math.exp(-1/8))
self.assertIsNone(self.sample(4, 2.5))
self.assertIsNone(self.sample(9, 4))
```

- [x] 跑 `python3 -B -m unittest tests.region_domain_browser -k move_fixed`，先確認找不到「移動」。
- [x] 加入工具與拖曳預覽，從起點讀取區域編號。比對原圖檢查所有落點。僅在有效位移放開時提交一次。
- [x] 重跑同一命令確認通過，核對差異後按兩個檔案路徑提交。

### Task 2　源項跟隨與驗證

**Files**　同一 HTML 的函數編輯器、歷史與取樣，以及瀏覽器測試。
**Interfaces**　讀取前一步的位移。新增 `shiftSource(dx,dy)`，依整數步數更新中心和 x 下限並同步控制項。

- [x] 新增 `test_move_follow` 系列，涵蓋模式、其他區、手動調參後復原、閉端點與畫布外中心。

```python
self.click("跟隨區域")
self.click("移動")
self.drag((4, 4), (4, 5))
self.assertEqual(self.sample(4, 5), 1)
self.assertAlmostEqual(self.sample(4, 4), math.exp(-1/8))
```

- [x] 跑 `python3 -B -m unittest tests.region_domain_browser -k move_follow`，先確認缺少模式按鈕。
- [x] 補上兩種座標模式。選「不限區域」回到固定。平移與復原以目前引用區的位移差同步更新，保留振幅及 σ。
- [x] 重跑二維全套及[一維驗證](../../DEVELOPMENT_STATUS.md#一維函數編輯器原型)，確認無失敗與跳過，按路徑提交。
- [x] 獨立審查後更新 README、決策、進度與交接。

交付時依 AGENTS.md 核對並推送 `work`，結果以遠端 SHA 為準。
