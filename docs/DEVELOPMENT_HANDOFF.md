# 最新交接

**2026-12-22 · 開發線 `work` · M0 ADEngine 已完成，M1 設計討論中**

接手時以 `33775d2` 為 M0 程式與測試基準。可用 `git log --oneline 33775d2..HEAD` 查看後續變更。M1 尚未開始實作。

## M1 討論

本輪從 `work@36bd122` 接手。負責人選擇一維優先，讓 M2 Poisson 早點取得可用的 Mesh、Field 與 DOF。見 [M1 第一版設計](superpowers/specs/2026-12-22-m1-mesh-1d-design.md)。一維分區適合先檢查 Ghost 資料與 GPU 開銷。

後續矩形動態細分採四元樹管理，細分可先留在 CPU。CPU 和實體 GPU 都須求解矩形 Poisson，先比較速度與準確度，再評估四元樹三角化。見 [TDR-0003](decisions/technical/TDR-0003-mesh.md) 與 [SDR-0005](decisions/scientific/SDR-0005-rectangular-poisson.md)。尚無 CPU／GPU 求解結果或加速比。硬體、後端、比較門檻與粗細介面通量公式待選。

已核對矩形格心差分的[子面通量反例](DEVELOPMENT_STATUS.md)，整面總量正確仍可能掩蓋兩個子面的誤差。不同網格可選不同細分方法。[SDR-0001](decisions/scientific/SDR-0001-discretization.md) 的六類三角模板、1,024 組線性場與十組跨格覆蓋檢查均為獨立實驗。待矩形比較完成，再研究接觸端點或材料轉角的保護、重剖分後的 DOF 與電荷轉移。

## M0 成果

從 `3cf0bba` 按負責人選定的方案 A 執行 [M0 計畫](superpowers/plans/2026-12-21-m0-adengine.md)。四個任務均以測試先重現失敗，再修正並重跑。兩種模式現在可用獨立 ADContext，已處理匯入、近似比較、Dense 維度、aux1、aux2、bernoulli、expm1。介面及理由見 [TDR-0002](decisions/technical/TDR-0002-math.md) 和 [SDR-0004](decisions/scientific/SDR-0004-ad-numerics.md)。

- 在根目錄執行 `python3 -B -W error -m unittest discover -v`，25 項皆通過。舊範例 `python3 -B -W error ADEngine/ADEngine.py` 退出 0。詳見[進度與限制](DEVELOPMENT_STATUS.md)。
- 開新 Cloud 任務請選 `work`。用 `git log -1 -- docs/DEVELOPMENT_HANDOFF.md` 查交接版本，按 [AGENTS.md](../AGENTS.md) 核對本機及遠端。保留 `main`。
- 接手時查看[參考用資料夾](../參考用/)下各主題的新增檔案。[other](../參考用/other/) 已有 pyEDA、GSS 手冊與原始碼（基準 `8da5a25`）。引用前核對來源、授權、單位及適用條件。
- 獨立審查後已修正次正規數斜率的捨入順序，並封住透過 size 建立矩陣、透過可變 mode 改變求解器設定的路徑。極小斜率在乘導數種子前仍可能下溢，重現案例見[尚未處理](DEVELOPMENT_STATUS.md#尚未處理)。

## 接下來

先以 x=(0,1,3) m 核對控制長度 (0.5,1.5,1) m，並檢查兩端的接觸標記及第二段的局部至全域編號。M2 可用無因次座標 (0,1,3)、φ=x²、ε=1 核對中點的通量差 −4−(−1)=−3，等於源項 −2 乘控制長度 1.5。現有 `mapADVar` 會覆寫重複索引。全域組裝須另驗相鄰元素共用列的累加。
