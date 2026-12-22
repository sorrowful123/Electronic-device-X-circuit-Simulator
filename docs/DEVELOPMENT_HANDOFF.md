# 最新交接

**2026-12-22 · 開發線 `work` · M0 ADEngine 與 M1 一維第一版已完成，下一步為 M2 一維 Poisson**

本輪從 `work@36bd122` 接手。M1 程式與測試基準為 `b987b73`，M0 維持 `33775d2`。可用 `git log --oneline 36bd122..HEAD` 查看本輪及後續提交。無已知阻塞或需接手的未提交程式變更。實際工作區與遠端版本須按 [AGENTS.md](../AGENTS.md) 重新核對。

## M1 一維成果

負責人確認本輪只做一維 Mesh、Field、DOF。[設計](superpowers/specs/2026-12-22-m1-mesh-1d-design.md)與[計畫](superpowers/plans/2026-12-22-m1-mesh-1d.md)已落實於 [device](../device/)。[README 範例](../README.md)可直接執行。

- `Mesh1D` 以公尺儲存非均勻線段和頂點控制長度。材料界面共用頂點，尚未按材料側拆分未知數。
- `Field` 可更新頂點或線段純量。`DofMap` 只編未知場，保留兩端電位欄號。兩段的局部 AD 位置同為 (0,1)，可分別對應全域 (0,1) 與 (1,2)。
- 在根目錄執行 `python3 -B -W error -m unittest discover -v`，M0 的 25 項加 M1 的 20 項全數通過。舊範例 `python3 -B -W error ADEngine/ADEngine.py` 退出 0。詳見[進度與限制](DEVELOPMENT_STATUS.md)。

## 留待後續

分區等一維 Poisson 開工後再做。負責人希望把固定格數的相鄰網格分區，評估以 GPU shared memory 暫存 Ghost 資料。按線段或頂點分區、尾區與交界歸屬、跨區塊交換均未定案。一維可先比對未分區解，再測傳輸與求解開銷。

後續矩形動態細分採四元樹管理，細分可先留在 CPU。CPU 和實體 GPU 都須求解矩形 Poisson，先比較速度與準確度，再評估四元樹三角化。見 [TDR-0003](decisions/technical/TDR-0003-mesh.md) 與 [SDR-0005](decisions/scientific/SDR-0005-rectangular-poisson.md)。尚無 CPU／GPU 求解結果或加速比。硬體、後端、比較門檻與粗細介面通量公式待選。

已核對矩形格心差分的[子面通量反例](DEVELOPMENT_STATUS.md)，整面總量正確仍可能掩蓋兩個子面的誤差。不同網格可選不同細分方法。[SDR-0001](decisions/scientific/SDR-0001-discretization.md) 的六類三角模板、1,024 組線性場與十組跨格覆蓋檢查均為獨立實驗。待矩形比較完成，再研究接觸端點或材料轉角的保護、重剖分後的 DOF 與電荷轉移。

## M0 成果

從 `3cf0bba` 按負責人選定的方案 A 執行 [M0 計畫](superpowers/plans/2026-12-21-m0-adengine.md)。四個任務均以測試先重現失敗，再修正並重跑。兩種模式現在可用獨立 ADContext，已處理匯入、近似比較、Dense 維度、aux1、aux2、bernoulli、expm1。介面及理由見 [TDR-0002](decisions/technical/TDR-0002-math.md) 和 [SDR-0004](decisions/scientific/SDR-0004-ad-numerics.md)。

- 開新 Cloud 任務請選 `work`。用 `git log -1 -- docs/DEVELOPMENT_HANDOFF.md` 查交接版本，按 [AGENTS.md](../AGENTS.md) 核對本機及遠端。保留 `main`。
- 接手時查看[參考用資料夾](../參考用/)下各主題的新增檔案。[other](../參考用/other/) 已有 pyEDA、GSS 手冊與原始碼（基準 `8da5a25`）。引用前核對來源、授權、單位及適用條件。
- 獨立審查後已修正次正規數斜率的捨入順序，並封住透過 size 建立矩陣、透過可變 mode 改變求解器設定的路徑。極小斜率在乘導數種子前仍可能下溢，重現案例見[尚未處理](DEVELOPMENT_STATUS.md#尚未處理)。

## 接下來

建議 M2 先寫一個無因次的一維 Poisson 組裝測試。取 x=(0,1,3)、φ=x²、ε=1，兩端 Dirichlet 值為 0 和 9。採通量 F=−ε dφ/dx，內點的通量差為 −4−(−1)=−3，等於源項 −2 乘控制長度 1.5。若殘差定為右通量減左通量再減積分源項，內點殘差應為 0，該列對三個電位的偏導為 (−1,1.5,−0.5)。現有 `mapADVar` 會覆寫重複索引，須驗證相鄰段的貢獻能正確累加。組裝通過後再驗解析解與網格收斂。
