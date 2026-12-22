# TDR-0002　自動微分與矩陣組裝

**Accepted · 2026-12-21 整理**　專案負責人確認 ADEngine 為非線性方程提供偏導數，神經網路的訓練及最佳化留在 PyTorch。共用數學核心包含 Matrix Assembly。

電路元件和離散網格都產生局部方程貢獻。共用組裝可避免電路與元件分別維護索引及加總邏輯，也能保留不同電路建模法。組裝時要驗證相鄰元素的重複貢獻是否累加。目前兩個 `mapADVar` 對同一目標索引採覆寫，不能直接當作累加器。

**Accepted · M0 · 2026-12-21**　負責人選定方案 A 執行 [M0 計畫](../../superpowers/plans/2026-12-21-m0-adengine.md)。以下是兩種表示法的共用契約。

- 以不可變的 `ADContext` 隔離求解器設定。保留 `ADEngine.initialize` 和 `Var` 作為共用預設入口。模式限字串 `dense` 或 `sparse`。size 必須是非負整數，拒絕布林值及形狀元組。初始化參數無效時拋出 `ValueError`，先前設定保留。
- `derivApproxEq(other, tol=1e-6, *, atol=0.0)` 對函數值及每個偏導各用一次 `math.isclose`，全部通過才相等。有限數 a、b 的條件為 `|a−b| ≤ max(atol, tol × max(|a|, |b|))`。舊版以函數值決定所有容許差，令零值自比失敗，也讓大常數遮蔽斜率差。接近零時依問題的尺度明訂絕對容許差。此比較只供同模式 AD 物件使用。
- Sparse 比較索引聯集，缺項當零。Dense 比較要求形狀相同，四則運算只允許等長向量或無種子的空向量常數，避免長度 1 被廣播到多個自由度。實作另拒絕非一維的 Dense 導數輸入，既有欄矩陣須先轉成一維向量。
- 兩個模組共用純量函數與斜率，數值依據見 [SDR-0004](../scientific/SDR-0004-ad-numerics.md)。回歸測試見 [tests](../../../tests/)。

**M1 實作 · 2026-12-22**　[元件一維編號](TDR-0003-mesh.md)可把局部 AD 的導數位置映至全域未知數欄號。`DofMap.local()` 只回傳欄號。兩條線段對同一頂點的殘差與 Jacobian 貢獻仍須由組裝器累加。

## 2026-12-22　M2 共用矩陣組裝

**Accepted**　專案負責人選定 C 方案。共用核心接收方程列、未知數欄、數值殘差與 Jacobian 區塊。保留 DenseAD、SparseAD，經轉換層提供逐列送入 AD 的寫法。解析導數也可直接使用數值入口。兩種 AD 的實際效能留待後續比較。

只用 A 方案時，各物理模型要自行擷取導數。只用 B 方案時，組裝器要理解 AD 物件。C 的代價是維護兩種轉換與對照測試，換來同一套累加規則以及模型端的簡潔寫法。沿用 [M1](TDR-0003-mesh.md) 的局部至全域映射，不以 `mapADVar` 合併重複索引。

**參考依據**　查閱 `work@b333134` 中的原始碼與書籍，未執行參考模擬器。

- [pyEDA](../../../參考用/other/pyEDA/PDE/NLEqns.py) 的 `setFunJac` 逐列加殘差、收集導數，`assembleJac` 經 COO 轉 CSR 合併重複座標。
- [GSS DDML1](../../../參考用/other/gss/src/solver/ddm1e/semiequ1e.cc) 第 525–612、731–774、840–863 行在三角形內用九個局部導數方向。高場模型下 A–B 邊的通量可能依賴 C。兩端六列對三點九欄的貢獻拆成六個 3×3 區塊累加。見 [GSS 書籍](../../../參考用/other/gss_book.pdf) 第 107–109、141 頁。
- [GSS 的組裝流程](../../../參考用/other/gss/src/solver/ddm1e/ddm_nt1e.cc) 第 218–298 行先累加到暫存 Jacobian，再按內點、邊界與介面處理。[絕緣體方程](../../../參考用/other/gss/src/solver/ddm1e/insulequ1.cc) 第 168–180 行直接寫解析係數。這些做法支持分開列與欄、保留數值入口。M2 未決定採用 PETSc 或兩份全域矩陣。

**待驗證**　電路全域矩陣稀疏是負責人考慮字典儲存導數的動機。單一元件的局部偏導仍可能稠密，字典查找的速度優勢尚待量測。先前單一電阻與通量算式的 Python 微型計時排除了播種、映射、組裝和求解，不能據此指定各模擬器永久採用哪個模式。後續以相同輸入、精度與解誤差對照分段及端到端耗時。

**Accepted**　負責人核准 [M2 設計](../../superpowers/specs/2026-12-22-m2-assembly-poisson-1d-design.md)。以一維線性 Poisson 交叉核對兩種 AD 與解析導數。每次評估使用新的組裝器，局部索引可重複，數值區塊須驗完整筆才寫入。全域 Jacobian 用 CSR，保留端點欄，替換端點列。使用稀疏直接法求一次修正量，驗解後才寫回。單位與殘差門檻見 [SDR-0001](../scientific/SDR-0001-discretization.md)。

**實作**　[數值核心](../../../assembly/core.py)逐項加殘差，COO 轉 CSR 時加總重複座標。[轉換層](../../../assembly/ad.py)保留 Dense 的每個局部位置，Sparse 只走訪現有鍵值。[元件端](../../../device/poisson.py)逐段建立兩個種子，組裝和求解可獨立呼叫。實測見[進度](../../DEVELOPMENT_STATUS.md#m2-一維驗證)。[MVP 草案](../../superpowers/specs/2026-12-21-device-mvp-design.md)中的阻尼 Newton、Gummel 分裂法、尺度化及跨求解器索引另議。
