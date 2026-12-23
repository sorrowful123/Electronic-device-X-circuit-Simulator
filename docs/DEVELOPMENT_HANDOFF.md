# 最新交接

**2026-12-23 · 開發線 `work` · 圖形尺寸與貼邊操作**

本次從 `work@35a793f` 接手。二維原型與測試基準 `0077bc5`，一維原型基準 `e287ddc`。下次按 [AGENTS.md](../AGENTS.md) 核對 HEAD、遠端與工作區，保留 `main`。本次範圍無已知阻塞或待併入的程式變更。

## 這次完成與下一步

- **已確認**　手畫圖形可改尺寸，材料拖到外框可貼邊滑動，油漆桶可填到外框。各區仍能獨立引用。原型設定見 [TDR-0005](decisions/technical/TDR-0005-gui.md#圖形參數與畫布邊緣)。
- **試尺寸**　開啟[二維原型](../prototypes/Device-Lab-regions.html)，取消「疊加源項」並清空畫布。選 C，在「圖形參數」建立實心矩形，左下角 (0, 4)、寬 12、高 0.3 μm。把高度改成 0.2，按「套用尺寸」。見[操作說明](../README.md#用尺寸建立材料層)和[八個圖形的截面](figures/precision-geometry.png)。
- **試貼邊**　清空後從上邊拉直線到下邊，選另一區填左側。靠邊吸附預設開啟，勾「只填封閉區」可拒絕碰外框的填色。重設後拖動 A 到左牆再上下移動。與其他區域重疊仍會取消。只有整區平移連動「跟隨區域」的源項，見[兩種模式](figures/region-motion.png)。
- **驗證**　[重跑紀錄](DEVELOPMENT_STATUS.md#圖形尺寸與貼邊操作)含獨立審查後新增的五個修正案例。二維 46 項、一維 v4 的 5 項、正式版 103 項、正式 GUI 與正弦範例皆通過。觸控以 Chromium 模擬。
- **目前界線**　二維只預覽色票和相對高斯，沒有物性、儲存或求解。尺寸保留數值，但約 16.7 nm 的取樣間距無法可靠顯示更薄的材料。任意組合函數仍在[一維 v4](../prototypes/Device-Lab-v4.html)試用。兩頁均未接入正式 GUI 或 M2。
- **建議下一步**　以 5 nm 介電層檢查如何從輸入尺寸保留兩側界面並產生網格。接入二維求解前須確認[求解域](decisions/scientific/SDR-0005-rectangular-poisson.md#畫布與求解域)、空白處的介質或排除規則、接觸段與偏壓。單一圖形縮放時高斯的寬度是否連動仍待決定。

## 既有 M2 網格與源項研究

正式網格與 GUI 程式基準 `cf7746b`。可從[操作說明](../README.md#用顏色設定一維-poisson)試「手動 · XMESH 漸變間距」及「自適應 · 高斯電荷」。瀏覽器紀錄不隨 Git 保存，既有案例請另存 JSON。

負責人確認[三種網格操作](decisions/technical/TDR-0003-mesh.md#一維網格的三種操作模式)，手動採 GSS 式參數調整，使用者決定規則與資源取捨。[103 項測試及 Chromium 驗收](DEVELOPMENT_STATUS.md#三種網格模式)通過。依[設計](superpowers/specs/2026-12-22-m2-mesh-modes-design.md)完成 [XMESH 與細分](../device/meshing.py)、[初始與逐輪建網](../gui/meshing.py)、[控制面板](../gui/static/meshing.js)。獨立審查發現的草稿、浮點、隱藏欄位與超限診斷問題已修正。

先試 [README 三個範例](../README.md#三種網格模式)。預覽與求解共用初始建網。新模式按區間著色，細分後重建場和電荷。規則衝突或求解輪數耗盡時保留前次成功結果。自適應指標沒有全域誤差保證。下一步可沿用[雙高斯峰基準](decisions/scientific/SDR-0007-poisson-charge.md#雙高斯峰的混合布點)在求解器外比較相鄰倍率與精度成本，分開核對頂點、整條曲線和弱峰電場。正式 GUI 仍只支援單一高斯，對數門檻、一般函數、粗化與載子轉移待研究。

另有[雙材料案例](decisions/scientific/SDR-0007-poisson-charge.md#材料內部與交界的集中源)可確認集中源是否採位置與帶符號面電荷密度、建網時保留頂點。集中源輸入尚未整合。二維優先研究界面電荷、暫緩孤立點源屬建議。

負責人已選[獨立函數源項方案 A](decisions/technical/TDR-0005-gui.md#獨立函數源項)，各項與背景電荷按正負相加。[短設計](superpowers/specs/2026-12-22-m2-additive-sources-design.md)中的作用範圍及離散方式待審閱。選 A 並未定案求積演算法。

[48 次數值核對](DEVELOPMENT_STATUS.md#函數源項與離散方式)使用既有的 M2 逐點輸入。[窄峰圖](decisions/scientific/figures/poisson-source-peak.svg)展示頂點取樣可能高估或漏掉整個窄峰。積分平均仍會遺失同一控制體積內的位置資訊，驗收要另查網格加密後的電位。

## GUI 操作與下一步

根目錄執行 `python3 -B -m gui`，見 [README 操作與截圖](../README.md#用顏色設定一維-poisson)。[著色](../gui/static/paint.js)設定線段 ε、固定 ρ 和兩端電位。[轉換層](../gui/poisson.py)按半段長度算[控制體積平均](decisions/scientific/SDR-0007-poisson-charge.md#著色線段的固定電荷)，再呼叫既有 M2。結果保留求解時的色帶。可重載 JSON、疊圖和匯出 CSV，重整會清空暫存紀錄。

GUI 首版的 [84 項測試、獨立 Chromium 操作流程及 16,384 段試跑](DEVELOPMENT_STATUS.md#一維-poisson-操作介面)均通過。用「著色驗證」交換 P、Q 確認中間電位從 3 V 變為 2 V。舊式均勻與自訂座標仍按線段配色，新模式按區間配色。

**M3 後續**　負責人已確認 M3 完成後會用 GUI 驗收。先審閱 PN 接面的未知量、尺度化與接觸條件，同步定義色票需要的材料和摻雜參數，以及平衡分布、I–V、電流守恆的顯示方式。細節仍待確認，見 [TDR-0005](decisions/technical/TDR-0005-gui.md)。M3 尚未實作。

## 一維 Poisson 研究交接

[SDR-0007](decisions/scientific/SDR-0007-poisson-charge.md) 保存重跑條件、解析參考解與[峰值圖](decisions/scientific/figures/poisson-sheet-charge.svg)。高斯電荷的取樣誤差可能被極小殘差掩蓋，指數衰減案例可用來比較初始網格。集中源分配到兩個頂點時，原有頂點電位正確，電荷位置的插值仍低估 41.21%，整條曲線峰高低估 38.46%。

[M2.1–M2.5](DEVELOPMENT_STATUS.md#m2-後續研究提案) 暫列研究方向，尚未核准為 M3 的前置工作。若先做基準測試，建議以 4,096 段、seed 42 的高斯案例核對兩種源項輸入與參考解，再比較分段耗時。若直接進入 M3，先確認下節的 PN 設計問題。

## M2 成果與下一步

負責人核准 [C 方案](decisions/technical/TDR-0002-math.md)與[設計](superpowers/specs/2026-12-22-m2-assembly-poisson-1d-design.md)。按[計畫](superpowers/plans/2026-12-22-m2-assembly-poisson-1d.md)完成五組測試驅動開發。從 [README](../README.md) 的非均勻網格範例開始。

- [Assembly](../assembly/core.py) 累加重複列欄及長方形區塊，[ADAdapter](../assembly/ad.py) 接受 Dense 局部方向對應的全域欄號或 Sparse 的全域鍵。保留兩種 AD，[CPU 計時](decisions/technical/TDR-0002-math.md#m2-效能試跑)僅為試跑。
- [一維 Poisson](../device/poisson.py) 採頂點中心 Box 法，固定 ρ、逐段 ε、兩端 Dirichlet。`assemble_poisson` 回傳 R 和 CSR Jacobian。`solve_poisson` 更新 φ 並回傳驗過的殘差。三路均顯式選模式。邊界須依左、右順序提供，字典或集合會被拒絕。
- M2 完成時共 75 項測試通過。`python3 -B -W error -m examples.poisson_1d` 實測三路 16→32 段收斂階均為 2.002087。詳見[測試與數值](DEVELOPMENT_STATUS.md#m2-一維驗證)。

**建議下一步，待決定**　若先驗證一維分區，沿用 M2 的非均勻兩段與分段 ε 案例，先決定每區按線段或頂點計數、交界方程由誰累加。再比對未分區的逐段通量、R、J 與解。若先做 M3，從 [PN 接面草案](superpowers/specs/2026-12-21-device-mvp-design.md)確認未知量、尺度化與平衡時的接觸條件。固定電荷的單次線性修正只適用 M2。

## M1 一維成果

負責人確認本輪只做一維 Mesh、Field、DOF。[設計](superpowers/specs/2026-12-22-m1-mesh-1d-design.md)與[計畫](superpowers/plans/2026-12-22-m1-mesh-1d.md)已落實於 [device](../device/)。[README 範例](../README.md)可直接執行。

- `Mesh1D` 以公尺儲存非均勻線段和頂點控制長度。材料界面共用頂點，尚未按材料側拆分未知數。
- `Field` 可更新頂點或線段純量。`DofMap` 只編未知場，保留兩端電位欄號。兩段的局部 AD 位置同為 (0,1)，可分別對應全域 (0,1) 與 (1,2)。
- 在根目錄執行 `python3 -B -W error -m unittest discover -v`，M0 的 25 項加 M1 的 20 項全數通過。舊範例 `python3 -B -W error ADEngine/ADEngine.py` 退出 0。詳見[進度與限制](DEVELOPMENT_STATUS.md)。

## 留待後續

一維 Poisson 已有未分區基準。負責人希望把固定格數的相鄰網格分區，評估以 GPU shared memory 暫存 Ghost 資料。按線段或頂點分區、尾區與交界歸屬、跨區塊交換均未定案。一維可先比對未分區解，再測傳輸與求解開銷。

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
