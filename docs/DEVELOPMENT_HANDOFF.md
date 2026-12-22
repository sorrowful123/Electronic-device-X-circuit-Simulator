# 最新交接

**2026-12-22 · 開發線 `work` · M0 與 M1 一維版完成，M2 組裝方案已選，設計稿待審閱**

本次從 `work@b333134` 接手，只更新設計與交接文件。M1 程式與測試基準為 `b987b73`，M0 維持 `33775d2`。無已知環境阻塞或需接手的未提交程式變更。實際工作區與遠端版本須按 [AGENTS.md](../AGENTS.md) 重新核對。

## M2 下一步

負責人已選 [C 方案](decisions/technical/TDR-0002-math.md)，以共用數值核心搭配 AD 轉換層，保留 DenseAD、SparseAD，未來再比較實際效能。[一維 Poisson 設計稿](superpowers/specs/2026-12-22-m2-assembly-poisson-1d-design.md)的介面、求解方法與驗收條件仍待負責人審閱。尚未實作 M2。審閱後先寫實作計畫，再用測試驗證重複索引的累加、兩種 AD 及解析偏導的一致性。算例預期值見[進度](DEVELOPMENT_STATUS.md#m2-設計核對)。

## M1 一維成果

負責人確認本輪只做一維 Mesh、Field、DOF。[設計](superpowers/specs/2026-12-22-m1-mesh-1d-design.md)與[計畫](superpowers/plans/2026-12-22-m1-mesh-1d.md)已落實於 [device](../device/)。[README 範例](../README.md)可直接執行。

- `Mesh1D` 以公尺儲存非均勻線段和頂點控制長度。材料界面共用頂點，尚未按材料側拆分未知數。
- `Field` 可更新頂點或線段純量。`DofMap` 只編未知場，保留兩端電位欄號。兩段的局部 AD 位置同為 (0,1)，可分別對應全域 (0,1) 與 (1,2)。
- 在根目錄執行 `python3 -B -W error -m unittest discover -v`，M0 的 25 項加 M1 的 20 項全數通過。舊範例 `python3 -B -W error ADEngine/ADEngine.py` 退出 0。詳見[進度與限制](DEVELOPMENT_STATUS.md)。

## 留待後續

分區等一維 Poisson 開工後再做。負責人希望把固定格數的相鄰網格分區，評估以 GPU shared memory 暫存 Ghost 資料。按線段或頂點分區、尾區與交界歸屬、跨區塊交換均未定案。一維可先比對未分區解，再測傳輸與求解開銷。

後續矩形動態細分採四元樹管理，細分可先留在 CPU。CPU 和實體 GPU 都須求解矩形 Poisson，先比較速度與準確度，再評估四元樹三角化。見 [TDR-0003](decisions/technical/TDR-0003-mesh.md) 與 [SDR-0005](decisions/scientific/SDR-0005-rectangular-poisson.md)。尚無 CPU／GPU 求解結果或加速比。硬體、後端、比較門檻與粗細介面通量公式待選。

### 改網時要回看的反例

以下是研究算例，未納入求解器。重現結果見[開發進度](DEVELOPMENT_STATUS.md#改網研究核對)。

| 發現 | 下次研究要查什麼 |
| --- | --- |
| [新舊控制體積轉移](decisions/scientific/SDR-0006-control-volume-transfer.md)維持總量 7，粗化再細分後峰值由 5 降到 3 | 分別查電子、電洞總量、非負性與局部峰值。區分頂點取樣值與區域平均值 |
| [跨格三角形 ADM](decisions/technical/TDR-0003-mesh.md#三角形與-leaf-的覆蓋關係) 在兩個 Leaf 各占一半 | 比對逐片搜尋。兩格都能找到同一片，組裝只計一次。另查合併點恰為接觸端點或材料轉角的情形 |
| [粗細介面通量](decisions/scientific/SDR-0005-rectangular-poisson.md#子面誤差如何在整面抵消)有 24 組兩個子面都錯，整面合計卻正確 | 逐子面查解析值及兩側抵消，另比較切向重建 |
| [三角形接縫](decisions/scientific/SDR-0001-discretization.md)只二分貼邊粗三角形時，最小算例出現兩條負權重邊 | 比較單格過渡模板與加中心點方案的最小角、邊權重、控制面積與新增 DOF |

## M0 成果

從 `3cf0bba` 按負責人選定的方案 A 執行 [M0 計畫](superpowers/plans/2026-12-21-m0-adengine.md)。四個任務均以測試先重現失敗，再修正並重跑。兩種模式現在可用獨立 ADContext，已處理匯入、近似比較、Dense 維度、aux1、aux2、bernoulli、expm1。介面及理由見 [TDR-0002](decisions/technical/TDR-0002-math.md) 和 [SDR-0004](decisions/scientific/SDR-0004-ad-numerics.md)。

- 開新 Cloud 任務請選 `work`。用 `git log -1 -- docs/DEVELOPMENT_HANDOFF.md` 查交接版本，按 [AGENTS.md](../AGENTS.md) 核對本機及遠端。保留 `main`。
- 接手時查看[參考用資料夾](../參考用/)下各主題的新增檔案。[other](../參考用/other/) 已有 pyEDA、GSS 手冊與原始碼（基準 `8da5a25`）。引用前核對來源、授權、單位及適用條件。
- 獨立審查後已修正次正規數斜率的捨入順序，並封住透過 size 建立矩陣、透過可變 mode 改變求解器設定的路徑。極小斜率在乘導數種子前仍可能下溢，重現案例見[尚未處理](DEVELOPMENT_STATUS.md#尚未處理)。

## M2 第一個物理算例

建議 M2 先寫一個無因次的一維 Poisson 組裝測試。取 x=(0,1,3)、φ=x²、ε=1，兩端 Dirichlet 值為 0 和 9。採通量 F=−ε dφ/dx，內點的通量差為 −4−(−1)=−3，等於源項 −2 乘控制長度 1.5。若殘差定為右通量減左通量再減積分源項，內點殘差應為 0，該列對三個電位的偏導為 (−1,1.5,−0.5)。現有 `mapADVar` 會覆寫重複索引，須驗證相鄰段的貢獻能正確累加。組裝通過後再驗解析解與網格收斂。
