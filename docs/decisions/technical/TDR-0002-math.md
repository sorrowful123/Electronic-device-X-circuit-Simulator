# TDR-0002　自動微分與矩陣組裝

**Accepted · 2026-12-21 整理**　專案負責人確認 ADEngine 為非線性方程提供偏導數，神經網路的訓練及最佳化留在 PyTorch。共用數學核心包含 Matrix Assembly。

電路元件和離散網格都產生局部方程貢獻。共用組裝可避免電路與元件分別維護索引及加總邏輯，也能保留不同電路建模法。組裝時要驗證相鄰元素的重複貢獻是否累加。目前兩個 `mapADVar` 對同一目標索引採覆寫，不能直接當作累加器。

**Accepted · M0 · 2026-12-21**　負責人選定方案 A 執行 [M0 計畫](../../superpowers/plans/2026-12-21-m0-adengine.md)。以下是兩種表示法的共用契約。

- 以不可變的 `ADContext` 隔離求解器設定。保留 `ADEngine.initialize` 和 `Var` 作為共用預設入口。模式限字串 `dense` 或 `sparse`。size 必須是非負整數，拒絕布林值及形狀元組。初始化參數無效時拋出 `ValueError`，先前設定保留。
- `derivApproxEq(other, tol=1e-6, *, atol=0.0)` 對函數值及每個偏導各用一次 `math.isclose`，全部通過才相等。有限數 a、b 的條件為 `|a−b| ≤ max(atol, tol × max(|a|, |b|))`。舊版以函數值決定所有容許差，令零值自比失敗，也讓大常數遮蔽斜率差。接近零時依問題的尺度明訂絕對容許差。此比較只供同模式 AD 物件使用。
- Sparse 比較索引聯集，缺項當零。Dense 比較要求形狀相同，四則運算只允許等長向量或無種子的空向量常數，避免長度 1 被廣播到多個自由度。實作另拒絕非一維的 Dense 導數輸入，既有欄矩陣須先轉成一維向量。
- 兩個模組共用純量函數與斜率，數值依據見 [SDR-0004](../scientific/SDR-0004-ad-numerics.md)。回歸測試見 [tests](../../../tests/)。

**M1 實作 · 2026-12-22**　[元件一維編號](TDR-0003-mesh.md)可把局部 AD 的導數位置映至全域未知數欄號。`DofMap.local()` 只回傳欄號。兩條線段對同一頂點的殘差與 Jacobian 貢獻仍須由組裝器累加。

**Proposed**　將局部 Dense AD、全域稀疏矩陣和阻尼 Newton 結合仍屬[草案](../../superpowers/specs/2026-12-21-device-mvp-design.md)。可比較 Gummel 分裂法。尺度化公式、跨求解器的索引契約與求解器選擇尚待審閱。日後須另驗證組裝後的 Jacobian。
