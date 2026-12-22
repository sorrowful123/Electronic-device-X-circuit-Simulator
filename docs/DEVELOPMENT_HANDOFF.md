# 最新交接

**2026-12-22 · 開發線 `work` · M0 ADEngine 已完成，M1 設計討論中**

接手時以 `33775d2` 為 M0 程式與測試基準。可用 `git log --oneline 33775d2..HEAD` 查看後續變更。M1 尚未開始實作。

## M1 討論

本輪從 `work@f7fecab` 接手，僅更新文件與圖解。負責人已確認不同網格可選不同細分方法。沿用原四元樹的方案仍在研究，見 [TDR-0003](decisions/technical/TDR-0003-mesh.md)。保留 W、重切粗格時可直接按葉格定位。合併 W 至 D 後，三角形 ADM 同時覆蓋兩格，空間查詢允許多筆引用，元素貢獻只組裝一次。

[SDR-0001](decisions/scientific/SDR-0001-discretization.md) 記有六類模板、兩種接法的 1,024 組線性場檢查，以及十組跨格覆蓋檢查。均為獨立實驗。下次可將圖中 W 設為接觸端點或材料轉角，先檢查保留標記與禁止誤合併的條件，再討論材料側、DOF 與場轉移。尚未驗證動態重建或電荷守恆。

## M0 成果

從 `3cf0bba` 按負責人選定的方案 A 執行 [M0 計畫](superpowers/plans/2026-12-21-m0-adengine.md)。四個任務均以測試先重現失敗，再修正並重跑。兩種模式現在可用獨立 ADContext，已處理匯入、近似比較、Dense 維度、aux1、aux2、bernoulli、expm1。介面及理由見 [TDR-0002](decisions/technical/TDR-0002-math.md) 和 [SDR-0004](decisions/scientific/SDR-0004-ad-numerics.md)。

- 在根目錄執行 `python3 -B -W error -m unittest discover -v`，25 項皆通過。舊範例 `python3 -B -W error ADEngine/ADEngine.py` 退出 0。詳見[進度與限制](DEVELOPMENT_STATUS.md)。
- 開新 Cloud 任務請選 `work`。用 `git log -1 -- docs/DEVELOPMENT_HANDOFF.md` 查交接版本，按 [AGENTS.md](../AGENTS.md) 核對本機及遠端。保留 `main`。
- 接手時查看[參考用資料夾](../參考用/)下各主題的新增檔案。[other](../參考用/other/) 已有 pyEDA、GSS 手冊與原始碼（基準 `8da5a25`）。引用前核對來源、授權、單位及適用條件。
- 獨立審查後已修正次正規數斜率的捨入順序，並封住透過 size 建立矩陣、透過可變 mode 改變求解器設定的路徑。極小斜率在乘導數種子前仍可能下溢，重現案例見[尚未處理](DEVELOPMENT_STATUS.md#尚未處理)。

## 接下來

M0 範圍內無已知阻塞。後續建議先審閱[元件 MVP 草案](superpowers/specs/2026-12-21-device-mvp-design.md)的 M1 Mesh、Field 與自由度編號，確認邊界和局部到全域的索引契約，再規劃測試。現有 `mapADVar` 會覆寫重複索引。全域組裝須另驗相鄰元素共用列的累加。M0 僅驗證局部導數，後續數值方案和 PN 細節仍待審閱。
