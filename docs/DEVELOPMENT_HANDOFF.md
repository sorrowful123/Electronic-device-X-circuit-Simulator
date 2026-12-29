# 最新交接

> **2026-12-29 · `device-solver` · 交接**　基準 `bb9b2d0`。完成[兩種三角形接縫與規模測試](DEVELOPMENT_STATUS.md#二維三角形接縫研究)、[四元樹與 Box 的 CPU 局部更新](DEVELOPMENT_STATUS.md#cpu-局部更新與重解)，並將動態細分接入[二維 nMOS 全耦合直流求解器](DEVELOPMENT_STATUS.md#二維-nmos-動態細分)。20 nm 選格策略的 Iᴅ 比固定 L3 高 0.110%～0.476%，全程時間中位數為 L3 的 0.64～1.21 倍，尚無一致的加速效果。
>
> **對角線實驗**　[Poisson](DEVELOPMENT_STATUS.md#二維-poisson-對角線與插值) 的 44,161 點案例採 P1 插值時，交錯對角線使末輪 CG 從 763 步降到 482 步。用四角平均時兩者均為 482 步。[低汲壓 nMOS](DEVELOPMENT_STATUS.md#二維-nmos-對角線比較) 的 72 對狀態中，Iᴅ 最大相對差 3.186×10⁻¹⁴，Newton 步數相同。保留同向預設，交錯可選。這些結果限於本次網格、插值和求解方法。
>
> **驗證與交付**　全套 407 項測試通過，無失敗或跳過。八組 Poisson 對照均已重跑。[Colab 筆記本](../examples/M5-Stitching.ipynb) 已同步原始碼並核對八組 CPU 結果。無 CPU 阻塞。離線報告與原始計時檔留在版本庫外，重跑指令見進度頁。本輪程式、測試與文件一併交接，無其他待納入的原始碼。最新提交及遠端狀態以 Git 查證。
>
> **限制與下一步**　目前只加密，未合併。nMOS 的載子轉移僅供直流初猜，暫態歷史及電荷守恆轉移待研究。氧化層、SG 邊資料及稀疏矩陣仍需全域處理，改網後重解全系統。下一步建議在相同 Iᴅ 差距預算下比較界面法向加密與電流選格，再以 CPU 的矩陣和邊通量核對固定大小分區與 Ghost Cell。此主機無可用 CUDA 裝置，GPU 加速仍待 Colab 實測。

> **2026-12-27 · `device-solver` · 交接**　基準 `f5b5ebb`。本輪交付[四端 PB 研究模型](pb-channel.md)、凍結對照表、測試與[電導及遷移率實驗紀錄](DEVELOPMENT_STATUS.md#電導與遷移率對照)。同一低場輸運下，L4 六點弱反轉的 gm、gds 誤差中位數降到 6.60%、6.81%。對齊後的原模型與 PB 模型沿用 D-Avg，與 BSIM3 原卡的有效遷移率相近。兩者曾共用校準資料，不能當作獨立製程驗證。
>
> **收尾複驗**　PB 專項 11 項與全套 371 項皆通過，無失敗或跳過。兩張 PB 表與交付檔逐位元組相同。從解壓副本重算電導統計並重跑 ngspice 原卡及 C 卡。散射版另複驗 L1 的 0.65 V 點，完整 L1 至 L3 與 L4 二維結果沿用本次實驗紀錄。
>
> **交付界線**　正式二維求解器仍用固定遷移率。Lombardi 電子表面散射只在獨立試算包 `PB-mobility.zip` 驗證，GSS 的矽材料動態庫未隨參考原始碼提供。工作區另存 `PB-channel.zip`、`nMOS-Weak.zip` 和 `nMOS-BSIM3.zip`，壓縮檔不隨 Git 傳送。未改 `compact-ml`、未通知另一對話、無需合併分支。沒有已知阻塞 PB 重跑的問題。遠端狀態以 Git 查證。
>
> **下次建議**　先重現 0.65、1.30 V 閘壓與 25 mV 汲壓的固定遷移率和表面散射對照。若繼續實作，先驗證邊通量對局部場及濃度的導數，再用重解差商核對 gm、gds 和網格收斂。是否採用完整 Lucent、調整 θ 或更動 VAE 訓練基準仍待決定。見[研究限制](decisions/scientific/SDR-0015-nmos.md#局部遷移率與模型校準)。

> **2026-12-27 · `device-solver` · 自洽 PB 電荷版**　以 `f5b5ebb` 為基準，新增可選的 [PBChannel](pb-channel.md)，配合原始與對齊兩組靜電參數驗算。[112 筆平衡資料、54 筆低汲壓及 371 項回歸](DEVELOPMENT_STATUS.md#長通道-pb-電荷版)已核對。固定相同低場輸運，L4 六點弱反轉電流誤差中位數由 25.36% 降至 6.69%。新舊模型分開保留，未改 `compact-ml`。下一步可獨立驗證端點電荷與電容，或在匹配的遷移率條件下研究二維端部差異。高場與實際製程尚未驗證。

> **2026-12-27 · `device-solver` · 弱反轉剖面**　完成[36 個工作點與三種網格檢查](DEVELOPMENT_STATUS.md#弱反轉剖面實驗)。工作區獨立包 `nMOS-Weak.zip` 保留剖面、對照及重跑程式。對齊固定遷移率後，突變空乏近似低估表面電位是此例的主要差距。[厚度差方向會隨網格改變](decisions/scientific/SDR-0015-nmos.md#弱反轉的空乏電荷與剖面)。下一步可驗證平帶到強反轉連續的靜電關係及導數，尚未修改預設模型。

> **2026-12-27 · `device-solver` · BSIM3 三方試配**　依 `f5b5ebb` 和 `compact-ml@746ce39` 完成[二維 154 點及保留組驗證](DEVELOPMENT_STATUS.md#bsim3-三方試配)。三張候選卡、資料與重跑腳本在工作區獨立實驗包 `nMOS-BSIM3.zip`，未改兩個模型的預設。需兼顧小 gds 時可先檢驗 C 卡。下一步優先核對弱反轉的網格敏感度、表面電位及等效電荷厚度。[參數映射與結論](decisions/scientific/SDR-0015-nmos.md#bsim3-研究卡三方對照)僅限此尺寸及溫度，未驗證跨製程、AC 或暫態。

> **2026-12-27 · `device-solver` · 長通道物理對照**　從 `5c95f64` 接續，新增[共用參數、換算限制與重跑說明](nmos-long.md)。參考卡來自 `compact-ml@12657ae`，未合併分支。以 `python3 -B -m examples.nmos_long --single` 重跑 5 µm 閘長、20 µm 寬、9 nm 氧化層的低汲壓比較。工作區另存 `nMOS-Long.html` 和 `nMOS-Long.csv`。[14 組二維數據、360 項回歸與 v1 快速比對](DEVELOPMENT_STATUS.md#長通道參數對照)已完成。分支狀態以 Git 為準。
>
> **後續候選**　0.7 V 的電荷估算組仍有 30–43% 差距。建議先比較零汲壓的中央表面電位、反轉面電荷和弱反轉斜率。不要以單點調整 VFB 或遷移率取代驗證。此算例的空間一致遷移率縮放只適用無源穩態。尚未校準高場、真實製程或端點電荷。先前兩個自由節點的負載實驗仍可獨立進行。

> **2026-12-27 · `device-solver` · 嵌套式 DC 首次負載實驗**　從 `19754c5` 接續。[`a65918b` 的單一汲極範例](../examples/nmos_load.py)已在工作區用同一電路分別跑二維 TCAD 和 `compact-ml@6665946` 快速模型。`b9e69a1` 補上獨立審查後的斜率抵銷檢查及可選的熱平衡初值。[48 次負載實驗、24 個斜率核對、354 項回歸與高阻補測](DEVELOPMENT_STATUS.md#嵌套式-dc-負載線)已記錄。1 TΩ 的特例沿用前次解會停滯，指定 `--seed equilibrium` 可收斂。工作區另存 `nMOS-Mixed.html`、`nMOS-Mixed.csv`、`nMOS-Mixed.zip`。分支與推送狀態以 Git 核對。
>
> **後續候選**　目前僅汲極為未知量。可再加一顆源極電阻，驗證兩個自由節點、汲源交叉導數與基板分流。先確認快速模型如何定義源極、基板電流，避免直接套用 TCAD 的端點假設。共用端點介面尚待另一分支審閱，未整併分支、校準模型或驗證混合暫態。無已知環境阻塞。
>
> **2026-12-27 · `device-solver` · 四端 nMOS 直流微分電導**　從 `348d398` 接續。`0d8f5a8` 加入獨立源極、基板偏壓及[四種電導算法](../README.md#四端直流微分電導)，`23cd510` 修正獨立審查發現的低精度偏壓和重疊取樣。[345 項測試、200 點 v1、12 組四端工作點及三級網格補測](DEVELOPMENT_STATUS.md#四端直流微分電導)均通過。工作區另存 `nMOS-G.html`、`nMOS-G.csv` 和含原始資料及重跑程式的 `nMOS-G.zip`。無已知阻塞，工作分支與遠端狀態依 Git 核對。
>
> **後續候選**　已取得 DC 的 I、G，每米寬度、D/S/B/G 順序。先按寬度換算，固定 50 mV 電源、串聯電阻與低汲壓 nMOS，試驗外層 Newton 能否用元件回傳的 gds 求工作點，用獨立負載線求根核對。暫不改共用端點草案，仍待 `compact-ml` 審閱。尚無 Q、C，未接 MNA 或暫態。關閉工作點的基板跨導[依閘長呈現不同符號](decisions/scientific/SDR-0015-nmos.md#四端直流微分電導)，勿將單一符號直接設成全域模型約束。
>
> **2026-12-26 · `device-solver` · nMOS 輸出特性**　從 `a09554f` 接續，完成[兩種閘長的 0–50 mV 正反掃描](DEVELOPMENT_STATUS.md#二維-nmos-輸出特性)。用現有求解器共 352 筆，全部收斂。176 對正反結果、64 筆端點、12 項 nMOS 測試與獨立複核均通過。版本庫記錄重跑方式和[弱反轉對照](decisions/scientific/SDR-0015-nmos.md#低汲壓輸出特性與初值)。工作區 `nMOS-Output.zip` 含離線圖表、原始數值、重跑與測試腳本。無已知阻塞，原 v1 基準未改。提交與遠端狀態以 Git 為準。
>
> **後續候選**　閘壓 0.5 V 時曲線中點比兩端連線高 41–44%。若研究微分電導，先縮小零點附近步距，核對差商和 Jacobian 靈敏度。此結果只涵蓋正汲壓與零點的穩態，尚未驗證負汲壓、高場、飽和特性及電路耦合。
>
> **2026-12-26 · `device-solver` · 電極設定參考**　從 `bcc7db6` 接續。已記錄 [GSS 接觸設定](decisions/technical/TDR-0005-gui.md#gss-電極設定參考)，供後續 CAD 與載子方程整合時比較。未選定新格式。重讀 [nMOS 基板分流與 24 項回歸結果](DEVELOPMENT_STATUS.md#電極設定與基板分流)，現有基準仍為 v1。此輪只補文件，無已知技術阻塞。後續若掃汲壓，可用 0 與 50 mV 兩端核對原解，另查中間偏壓的正反掃描及端電流守恆。
>
> **2026-12-26 · `device-solver` · 二維 nMOS 低汲壓基準**　自 `3fc04fd` 接續，求解器、範例及凍結基準見 `eb467d4`。[216 點結果、335 項回歸、離線瀏覽器與 32 點換排序驗證](DEVELOPMENT_STATUS.md#二維-nmos)均通過。獨立審查發現接地背面右側的準費米參考偏差，已[修正並重算](decisions/scientific/SDR-0015-nmos.md)。請用 `tests/data/nmos-v1.json`，不要沿用修正前的試算。
>
> **重跑與後續候選**　[先跑 32 點再跑 200 點](../README.md#二維-nmos)。另交付工作區 `nmos.html`、`nMOS-Methods.pdf`、`nMOS-Results.csv` 和 `nMOS-Verification.zip`。壓縮檔附雙精度場量與比對腳本，產物留在版本庫外。無已知開發阻塞或待合併的程式變更。尚未接入 CAD、電路或 GPU。可先固定網格測另一種線性求解法，或在低場範圍補汲壓掃描，分辨通道和基板分流。高場模型待定。本次為本機功能增量，分支及推送狀態依 Git 查證。
>
> **2026-12-26 · `device-solver` · 可離線求解的 MOS 展示**　從 `201c924` 接續。執行 `python3 -B -m examples.mos_live /tmp/MOS-Solver.html` 可重建。工作區另存 `/workspace/MOS-Solver.html`、同名預覽 PNG 及只含 HTML 的 ZIP。[回歸 323 項、跨語言 224 組、離線操作 5 項](DEVELOPMENT_STATUS.md#瀏覽器內的-mos-求解展示)均通過。受管瀏覽器限制本機檔案網址，測試直接載入文件內容。未變更正式求解器，無已知開發阻塞。此次為本機功能增量，分支與推送狀態以 Git 查證。
>
> **後續候選**　獨立審查發現[閘端附近的格距會影響電容](decisions/scientific/SDR-0014-mos2d.md#閘極端點對齊格點後還要檢查兩側格距)。展示頁的 0.75 µm 閘極已改用局部加密格點，跨閘長比較前應檢查取樣位置。若繼續 MOSFET，可先驗證源汲極接觸在零偏壓的平衡電流。此展示尚未包含源汲極傳輸。
>
> **2026-12-26 · `device-solver` · 二維理想 MOS 電容**　從 `c555bc2` 接續。[全覆蓋及有限閘極](DEVELOPMENT_STATUS.md#二維-mos-電容)三種閘長共 207 組成功。318 項回歸及 2 項獨立驗收通過。獨立審查後已標示失敗來源並驗證頂面電極兩端的橫向通量。執行 `python3 -B -m examples.mos2d /tmp/mos2d --refine` 可重建報告。工作區另存 `MOS2D-Lab.html`、`MOS2D-Lab.png` 和 `MOS2D-Lab.zip`。無已知阻塞，版本與遠端以 Git 核對。
>
> **研究發現與後續候選**　[電荷分區檢查](decisions/scientific/SDR-0014-mos2d.md)顯示有限閘極的面電容差異隨閘壓改變方向。端點最大橫向場仍隨加密上升。若往 MOSFET 延伸，可先在矽內加入源汲極摻雜與接觸，驗證零汲極偏壓熱平衡及接觸電流，再測小汲極偏壓。此次只有電容的熱平衡電位與準靜態響應，未接入正式 GUI、電路或 GPU。
>
> **2026-12-26 · `device-solver` · 一維理想 MOS 電容**　從 `5bd5f96` 接續。完成[主解、等效氧化層、半無限矽與離線實驗](DEVELOPMENT_STATUS.md#一維-mos-電容)。四級各 69 點全部收斂，512 段矽的最大表面電位誤差 8.12 µV，電容差除以 Cₒₓ 最大 3.80e−5。獨立審查後修正近平帶電荷錯號與迭代法假收斂，310 項測試通過。用 `python3 -B -m examples.mos /tmp/mos` 重建報告。工作區另存 `MOS-Lab.html` 與 `MOS-Lab.zip`。無已知阻塞或其他待併入的程式變更，提交與遠端以 Git 核對。
>
> **後續候選**　[一維理想模型](decisions/scientific/SDR-0013-mos.md)可作二維長閘極的中央剖面基準。先讓閘極覆蓋整個頂邊，側邊零通量，驗證橫向均勻解、介面半格與單位面積電容，再縮短閘極分辨邊緣效應。暫未接到正式 GUI 或電路，未驗高頻與非理想效應。
>
> **2026-12-26 · `device-solver` · 雙圓導線與偏心電纜**　從 `550a6ca` 接續。依負責人要求先回測二維靜電。[90 組試算](DEVELOPMENT_STATUS.md#雙圓導線與偏心電纜)核對電容、間隙電場、高斯面及能量。既有 295 項測試通過。M4 可直接解階梯導體，圓周交點的係數修正由外部試算提供，尚未接入正式 CAD。這次只在版本庫記錄研究結果。離線報告 `Cable-Lab.html` 與試算包 `Cable-Lab.zip` 另存於工作區。
>
> **後續候選**　若要正式支援圓形電極，可先固定同一幾何，測試非整格圓心、極短交點距離與未解析間隙的拒絕條件，再決定格邊處理方式。實際雙絞線的絞距和絕緣外皮未驗。MOS 電容仍為候選，無已知阻塞。提交與遠端由 Git 核對。
>
> **2026-12-26 · `device-solver` · 局部接觸的網格加密實驗**　從 `53bb204` 接續。[二維 PN 四級加密](DEVELOPMENT_STATUS.md#局部接觸的網格加密實驗)已完成。最後一次加密，兩種網格的端電流變化均小於 0.2%，固定區域平均 |Jy| 變化小於 1%，端點附近峰值則各升約 43%。[均勻摻雜解析對照](decisions/scientific/SDR-0002-pn.md#局部歐姆接觸的網格敏感度)支持混合邊界的解釋。新增 4 項獨立驗收，既有 295 項回歸也全數通過。未改求解器或預設值。圖與資料包 `PN2D-Convergence.zip` 另存於工作區。無已知阻塞，提交與遠端以 Git 核對。
>
> **後續候選**　往 MOS 結構延伸前可先驗一維 MOS 電容的矽／氧化層界面、閘壓與表面電位關係，再用二維長閘極的中央截面比對。若繼續研究接觸，可另加有限接觸電阻，固定物理參數後比較同一取樣區。真實接觸的峰值仍未驗證。
>
> **2026-12-26 · `device-solver` · 收尾交接**　從 `fc823b8` 接續，核對至 `da75ff5`。本輪完成求解方法查表、共用線性求解與預條件器管理、M5 對照實驗及二維矽漂移擴散。收尾重跑 [295 項測試、一維 PN 78 點及二維 PN 104 點](DEVELOPMENT_STATUS.md#二維矽漂移擴散)，全部通過，無失敗或跳過。四份二維掃描 JSON 與工作區 `PN2D-Results.zip` 逐位元組一致。資料包及 `PN2D-Flow.png` 未納入版本庫。無待併入的程式變更或已知阻塞，遠端狀態以 Git 回讀為準。
>
> **目前重點**　依新優先順序先做元件方程，Multigrid 與固定 Jacobian 實驗保留待研究。[二維等溫矽穩態求解器](ARCHITECTURE.md#二維矽漂移擴散)已接 M4 固定網格及共用線性入口，支援局部歐姆接觸、SRH 開關、解析與稀疏 AD 導數。獨立審查後修正極小偏壓可能提早結束的問題。
>
> **後續候選**　局部接觸端點的電流密度峰值仍隨加密上升。先固定物理尺寸與取樣區域，分開檢查端電流、局部平均與尖端峰值的網格敏感度。二維載子輸運尚未接入 GUI、暫態、電路或 GPU。
>
> **2026-12-26 · `device-solver` · 研究平台定位**　基準 `6681fb5`。已確認[數值方法研究平台](decisions/technical/TDR-0001-architecture.md#數值方法研究平台)的方向。比較實驗保留研究者的選法與失敗紀錄。自適應策略可由研究者指定，依網格或矩陣自動選法仍待研究。只改文件，[3 項比較測試](DEVELOPMENT_STATUS.md#開發進度)通過，無已知阻塞。下方固定 PN 線性系統的實驗仍是候選，未指定新的開發順序。
>
> **2026-12-26 · `device-solver` · 跨案例 Krylov 比較**　從 `04005d6` 接續。Python 共用入口已接上 [CG、BiCGSTAB 與 Jacobi](ARCHITECTURE.md#共用線性求解與時間積分)，沿用預設直接法。完整與半寬電極、兩種 PN 網格共 40 組，29 組通過、3 組未完成偏壓掃描、8 組不適用。獨立審查後補正預條件器失敗時的迭代計數及 CG 拒絕輸入後的紀錄，重跑結果一致。[實驗表與驗證](DEVELOPMENT_STATUS.md#跨案例-krylov-比較)列出操作次數及物理誤差。
>
> **後續候選**　三組未完成的 PN 掃描都沒用預條件器。可固定相同的 PN Jacobian 及右端，分開比較線性成本與 Newton 路徑。參考[研究限制](decisions/scientific/SDR-0011-m5-solvers.md#二維靜電與一維-pn-交叉比較)。工作區根目錄的 `M5-Krylov-Comparison.json` 可由範例重建。未改 GUI，未測 GPU 或耗時。無已知開發阻塞，提交與遠端狀態由 Git 核對。
>
> **2026-12-26 · `device-solver` · M5 尺度化與殘差修正**　從 `97ef630` 接續。新增[獨立 CPU 研究範例](../examples/poisson_scaling.py)，未改正式求解器。65,536 段三個突變點固定重用舊分解時，對稱對角尺度化和一次外部修正均未在 128 輪內達標。改用 FP64 通量差並補回已儲存的對角差額，三點均以 94 輪通過。較寬的 256 輪對照發現縮放後的停止判準可能提前退出。詳見[60 次對照與 271 項測試](DEVELOPMENT_STATUS.md#m5-尺度化與殘差修正)和[實驗推導](decisions/scientific/SDR-0011-m5-solvers.md#尺度化殘差修正與乘積捨入)。
>
> **後續候選**　固定相同的殘差驗收，在非均勻網格與不同介電率跳躍複驗。尚未選定新預設或測試 GPU。工作區根目錄另存 `M5-Scaling-CPU.json`，報告可由範例重建。無已知開發阻塞，提交與遠端狀態由 Git 核對。
>
> **2026-12-26 · `device-solver` · 共用預條件器與試步回復**　`6574b37` 收入先前線性入口與 T4 驗收，`421d46c` 加入 CPU 管理器。`0546ee4` 接上 PN 與靜電驗收、電路 Newton、SDIRK2、VSVO 拒步與暫用取樣。獨立審查後修正 FP64 驗收、數值溢位重試與稀疏輸入保護。[266 項測試及 PN 整合驗收](DEVELOPMENT_STATUS.md#共用預條件器與試步回復)通過。此輪未改 GPU、GUI、積分公式、端點草案或其他分支。無待併入的前置程式，提交與遠端狀態以 Git 核對。
>
> **本輪研究前的問題**　65,536 段的 [CSR 固定重用](decisions/scientific/SDR-0011-m5-solvers.md#通量差與-csr-乘積的對照)每序只通過 3/6，通量差與按需重建都能通過。PN 每輪重建和按需重用也各有成本。保留預設直接法。尺度化與殘差修正的對照見上。元件暫態與 Mixed-Mode 時間控制仍待設計。本輪無推送操作。
>
> **2026-12-26 · `device-solver` · M5 一維分區預條件器**　從 `c1fd805` 接續。新增 [FGMRES 與 Block Jacobi 的三種重建策略](../README.md#一維-fgmres-與預條件器重用)。[236 項測試與 CPU 筆記本](DEVELOPMENT_STATUS.md#m5-分區預條件器重用)通過。65,536 段的每步重建、全程沿用、按需門檻 60／50 共需 219、421、323、277 輪。僅比較工作量。[SDR-0011](decisions/scientific/SDR-0011-m5-solvers.md#分區預條件器的重用實驗)記錄限制。這是獨立線性實驗，尚未接入 PN。原有全域前綴和實驗保留。
>
> **實機驗證 · `bca2133`**　[Colab Tesla T4 報告](decisions/scientific/SDR-0011-m5-solvers.md#colab-t4-驗收與掃描順序)指紋相符，門檻 60 的 CPU 與 CUDA 各 18 次求解全數通過，未測加速比。本機 CPU 另交換第 2、3 步，門檻 50 從 277 輪增至 311 輪且多建立一次。這次只更新文件。可接著用相同兩組順序，比較本步係數變化與上步迭代數觸發重建的差異。門檻、正式後端及百萬段全域前綴和的 GPU 驗收仍待確認。
>
> **2026-12-25 · `device-solver` · 元件求解方法與驗證紀錄**　自 `fc823b8` 接續。新增[流程與方法表](DEVICE_SOLVER_GUIDE.md)及 [SDR-0012 注意事項](decisions/scientific/SDR-0012-device-checks.md)，只改文件。重跑 [219 項單元測試與 PN 網格驗收](DEVELOPMENT_STATUS.md)，78 個偏壓目標點均通過。工作區另有 PDF 與 Excel 閱讀版，未納入版本庫。無待併入程式修改。二維流向對照仍是建議，元件暫態、端點介面與實體 GPU 驗證未完成。M5 下一步仍建議固定材料交界並移動計算分區，核對共用邊與全域誤差。
>
> **2026-12-25 · `device-solver` · M5 研究交接**　基準 `961c3a3`。本次將[一維分區、局部迭代、Schur 補與多重網格](decisions/scientific/SDR-0011-m5-solvers.md)整理成研究紀錄。只更新文件，沒有待併入的程式變更。[M5.1–M5.9](DEVELOPMENT_STATUS.md#m5-一維分區與-ghost-cell)仍是提案。現有核心每條執行緒算一列殘差，前綴和負責全域求解。每條執行緒處理多點與局部求解均未實作。
>
> **驗證與下一步**　重跑 `python3 -B -W error -m unittest discover -q`，219 項通過。建議下次先固定一維異質介電線，移動分區交界，按[操作數模型](decisions/scientific/SDR-0011-m5-solvers.md#一次殘差的操作數)核對共用邊、電位與守恆，再比較局部迭代和介面消去。此步可在沒有 GPU 的環境進行。實體 GPU 求解仍待驗證，端點介面仍是草案。
>
> **M5 範圍確認 · `ce25659` 後續**　目前只有元件模擬器需要[自訂 GPU 核心與分區](decisions/technical/TDR-0003-mesh.md#m5-一維分區實驗)。先以單一大型元件比較每條執行緒負責不同頂點數時的運算、記憶體存取和同步次數。每條執行緒處理多個頂點的方案仍在討論。本次只更新決策與交接，實機驗證進度不變。
>
> **2026-12-24 · `device-solver`**　由 `776d6ab` 分出，負責元件、電路兩個模擬器及 Mixed-Mode 耦合。此開發線僅推送至 `origin/device-solver`。緊湊模型與神經網路由 `compact-ml` 另行開發。見[分工規劃](decisions/technical/TDR-0004-handoff.md#元件與電路模擬器的分工)。
>
> **M5 從 `3baff0f` 接續**　`23fb1f0` 新增[一維 Poisson 與 Ghost Cell](../README.md#一維-poisson-與-ghost-cell)獨立實驗。先解一個大型一維系統。每區最多 256 個內部頂點，左右各讀一個相鄰電位。只有殘差使用分區模板，初解與一次修正皆沿全線求解。[互動圖解](../prototypes/Device-Lab-ghost.html)和[Colab 筆記本](../examples/M5-Poisson-Ghost.ipynb)可獨立下載。工作區另存圖解、畫面、筆記本副本及 M5-CPU.json。收尾為文件，無待併入程式修改。
>
> **本輪驗證**　[219 項單元與 2 項瀏覽器測試](DEVELOPMENT_STATUS.md#m5-一維分區與-ghost-cell)通過。筆記本已跑完本機 CPU 路徑。[百萬段三對角初解](decisions/scientific/SDR-0010-poisson-gpu.md)逐列殘差通過，最大離散誤差仍達 6.46 × 10⁻⁷ V，一次修正後降至 4.65 × 10⁻¹³ V。兩版 CUDA 核心通過編譯。這台環境無 NVIDIA GPU，連往 Colab 收到 HTTP 403。裝置求解和加速比未驗證。
>
> **實機驗證待辦**　在 Colab NVIDIA GPU 執行筆記本並檢查 `m5-ghost.json`。先核對指紋前綴 `be904e6d8a18`、`gpu.status`、三組單例的電位誤差與守恆，再比較同機 CPU、CUDA 直接讀取和 Ghost 版。分開檢查 128／256／512 點的局部計時與 256 點完整求解的純求解和含傳輸耗時。若失敗先看 `gpu.reason`。保留[後端選型與效能門檻](decisions/technical/TDR-0003-mesh.md#m5-一維分區實驗)待實測。
>
> **M4 基準**　從 `12e7dce` 接續。M4 固定網格二維靜電與 CAD 首版完成。物理核心 `2cb2003`、轉換器 `8daa22c`、工作台及實體邊鏈 `c1e42a9`、獨立審查與回歸修正 `633bd6c`。收尾為文件，無待併入程式變更。用 `python3 -B -m gui` 開啟 [工作台](http://127.0.0.1:3000/plane)，比較整面與中央一半電極。見[操作](../README.md#二維靜電與-cad)及[驗證指令](DEVELOPMENT_STATUS.md#m4-固定網格二維靜電工作台)。工作區另有 Device-Lab-M4.zip 與畫面，未納入版本庫。
>
> **驗證與限制**　205 項單元、9 項工作台、117 項原型瀏覽器及一維 Poisson 腳本通過。[末兩組改網](decisions/scientific/SDR-0005-rectangular-poisson.md#m4-固定網格與局部電極)電容相差 0.17%，探針場向量相差 0.51%。只支援矩形域，GUI 由水平垂直 CAD 建矩形網格。Python 已比較矩形、非鈍角三角形與帶電混合接縫。各自重建[約束邊鏈](decisions/technical/TDR-0003-mesh.md#m4-的實體線段和跨網格物理)，未決定通用三角化或動態改網法。
>
> **後續**　一維速度不能判定二維三角化。未來[暫態優先驗證二層迭代](decisions/technical/TDR-0001-architecture.md#暫態耦合與改網)，保留全耦合。兩者都需保留已接受步的載子與電荷歷史。跨分支端點草案仍待另一分支審閱。
>
> **M3 基準**　從 `60fcfc8` 接續。M3 一維矽 PN 接面完成。[熱平衡](../device/pn.py) `f588ab4`、[正逆偏掃描](../device/pn_solver.py)與匯出 `6dc329b`、[工作台](../README.md#一維矽-pn-接面) `15d8046`、審查修正及加密驗收 `e148c80`。執行 `python3 -B -m gui`，開啟 `/pn`，點 −0.2 V，比較 SRH 開關對逆偏電流和淨產生的影響。既有電路的 [VSVO 驗證](DEVELOPMENT_STATUS.md#vsvo-自動步長與階數)仍適用。
>
> **驗證與交付**　[195 項測試、網格驗收、11 項瀏覽器測試和 Poisson 腳本](DEVELOPMENT_STATUS.md#m3-一維矽-pn-接面)均通過。兩種復合設定各用 200、400、800 段，78 個目標點均收斂，總電流密度沿線最大差 ≤ 1.41×10⁻¹¹ A/m²。[少數載子與捨入誤差](decisions/scientific/SDR-0002-pn.md#逆偏下的捨入誤差)已留回歸測試。無已知阻塞或待併入程式變更，收尾為文件。十組預先計算資料的離線 HTML 與 Python 下載包放在工作區，未納入版本庫。重現基準用 `python3 -B -W error -m tests.pn_convergence`。
>
> **M3 限制**　目前為一維固定幾何、理想接觸和常數遷移率的穩態案例，未校準，不含崩潰或穿隧。跨分支[端點草案](superpowers/specs/2026-12-24-terminal-model-design.md#給-compact-ml-的審閱重點)仍待 `compact-ml` 審閱，尚未把 PN 接入電路。

**2026-12-23 · 開發線 `work` · 二維繪圖與靜電驗證**

本次從一維函數編輯器交接 `69ff7e5` 接續，收尾前核對至 `da9525c`。依 [AGENTS.md](../AGENTS.md) 查本機與遠端，保留 `main`。無待併入的程式修改。下列原型可分別開啟，正式 GUI 仍使用 M2 一維 Poisson。

| 從哪裡接手 | 已完成與限制 |
| --- | --- |
| [二維繪圖原型](../prototypes/Device-Lab-regions.html) · `dad5101` | 依區域引用高斯源項，支援材料填色、CAD 邊界條件、尺寸修改、剖面提取、縮放和碰撞滑動。可匯出網格。手繪取樣與曲邊精度仍有限，見[操作說明](../README.md#試用二維材料與源項)。 |
| [雙層平板](../examples/parallel_plate.py) · `dabcc2d` | 讀取繪圖原型匯出的矩形網格，驗證介面電荷和電場。限兩層均勻介質、整面電極、絕緣側邊與零體電荷。自 `eda1a39` 起與鏡像法共用 [Box 組裝](../examples/_box.py)。見[重畫案例](../README.md#用雙層介電質平板驗證二維網格)。 |
| [鏡像法實驗室](../prototypes/Device-Lab-image-lab.html) · `664bd6a` | 固定幾何自行建網，對照格距、畫布大小與圓周位置誤差。瀏覽器以對稱半域求解，[Python 基準](../examples/image_plane.py)使用完整網格。`bec2dfd` 移除多餘求解並補驗取消操作。兩者均未接入任意 CAD 幾何。 |

- **直接試用**　開啟[單檔實驗室](../prototypes/Device-Lab-image-lab.html)，選「圓周比較」和「跑完整組」。回看 250 nm，勾「顯示網格」，切換兩種算法看橘點。再比較 62.5 nm 的電場與電位誤差。見[操作畫面](figures/circle-comparison.png)。原「重現 28 次求解」維持原樣。
- **結論與驗證**　`python3 -B -W error -m examples.image_plane --circle` 重跑[四組數據](DEVELOPMENT_STATUS.md#固定網格的圓周比較)。只修正[格邊到圓周的距離](decisions/scientific/SDR-0005-rectangular-poisson.md#圓周交點對照)，62.5 nm 的間隙場偏差從 −5.3794% 變為 +0.1679%。已核對通量與電荷守恆。
- **收尾狀態**　[255 項測試、正式 GUI 與三個算例](DEVELOPMENT_STATUS.md#二維繪圖與靜電算例的收尾驗證)均通過。首次有 9 項瀏覽器測試逾時，分開複驗通過。建議逐套執行。無已知阻塞，收尾只改交接與進度文件。
- **未決與建議下一步**　`f9b9c26` 記錄[幾何、源項與解的變化](decisions/technical/TDR-0003-mesh.md#二維加密的三種依據)，加密指標和門檻未定。若續做圓周驗證，可固定現有 0.5 μm 間隙，先在 Python 完整網格水平移動圓心，與原來對齊格線的結果對照。同步平移解析解與場觀測點，分開檢查內插誤差、電容與場偏差。此步驟尚未排定。
- **暫緩**　`da9525c` 記錄[窄間隙備忘](decisions/technical/TDR-0003-mesh.md#窄間隙備忘)。等實例遇到精度或成本問題再討論，暫不縮小間隙做實驗，也未採用各向異性細分或薄層近似。

## 先前的單檔靜電實驗室

從 `work@adeeb6b` 接手。`443b421` 實作離線求解與操作，`8a66c86` 修正圓周判定及操作狀態。查 [AGENTS.md](../AGENTS.md) 核對本機和遠端，保留 `main`。無已知阻塞或待併入變更。

- **直接試用**　用瀏覽器開啟[單檔 HTML](../prototypes/Device-Lab-image-lab.html)，首次會算圓柱 10R。按 20R 再按「求解」，或按「重現 28 次求解」。[操作說明](../README.md#在瀏覽器親手做實驗)和[畫面](figures/image-lab.png)。CSV 依每次求解匯出，重整會清除分頁紀錄。
- **驗證**　[132 項測試與操作驗收](DEVELOPMENT_STATUS.md#單檔靜電實驗室)。以 `python3 -B -W error -m unittest -v tests.image_lab_browser` 重跑離線 Chromium 和 Python 對照。原始 28 組電位差均在 10⁻⁹ V 內。瀏覽器採[半域迭代法](decisions/scientific/SDR-0005-rectangular-poisson.md#瀏覽器半域對照)，兩者共同的圓周階梯誤差仍在。
- **限制與下一步**　只支援這兩個固定幾何的對稱問題，與 CAD 和正式求解器分開。若接著改進曲面，建議先維持現有階梯解作對照，量測真實圓周交點對電荷守恆和電場的影響。演算法尚未選定。

## 先前的鏡像法與有限畫布驗證

從 `work@9955a32` 接手，算例與測試 `eda1a39`，獨立審查後報告修正 `73e1747`。依 [AGENTS.md](../AGENTS.md) 查本機與遠端。預設開發線為 `work`，保留 `main`。本次無已知阻塞或待併入的程式修改，產生的 HTML 可重建。正式 GUI、CAD、M2、M3、四元樹及 GPU 範圍不變。

- **試用**　在倉庫根目錄執行 `python3 -B -W error -m examples.image_plane --report image-plane.html`。開啟報告，先比較 10R 和 20R 的電容，再切換線電荷與加密網格。見[說明](../README.md#用鏡像法檢查畫布大小)與[實際畫面](figures/image-plane.png)。
- **範圍**　負責人確認[固定畫布加密、固定近場格距擴大畫布](decisions/scientific/SDR-0005-rectangular-poisson.md#鏡像法與有限畫布)。[獨立 CPU 算例](../examples/image_plane.py)自行建網，與雙層平板共用 Box 組裝。沒有通用曲面電極、開放邊界或三維點電荷功能。
- **結果**　[28 次求解及 242 項回歸](DEVELOPMENT_STATUS.md#鏡像法的兩組對照)。20R 的接地外框對電容影響 +0.6969%，總偏差 −1.4478%。100R 的外框影響只剩 +0.0276%，總偏差仍為 −2.1091%。局部電場誤差隨加密可回升。
- **建議下一步，待確認**　先固定 8 × 4 μm 與解析外框，比較圓周階梯近似和格邊與圓的真實交點處理。用相同網格核對間隙場、圓外最大電位誤差、反應電荷與守恆，再評估雙線剖面。演算法與驗收門檻未定。

## 先前的雙層平板驗證

從 `work@026dfe4` 接手，平板範例與測試基準 `dabcc2d`，二維繪圖程式基準 `dad5101`。依 [AGENTS.md](../AGENTS.md) 核對 HEAD、遠端與工作區，保留 `main`。本次範圍無已知阻塞或待併入的程式變更。正式 M2、M3、四元樹與 GPU 的里程碑不變。

- **試用**　在倉庫根目錄執行 `python3 -B -m examples.parallel_plate --report plate.html`。開啟 `plate.html` 切換正、零、負面電荷，比較介面電位、兩側電場與電荷收支。見[報告畫面](figures/parallel-plate.png)和[用二維原型重畫並匯出網格](../README.md#用雙層介電質平板驗證二維網格)。
- **範圍**　[獨立 Python 範例](../examples/parallel_plate.py)在完整矩形網格求解，限兩個均勻平層、兩個整面電極、絕緣側邊及零體電荷。SiO₂、Si₃N₄ 介電常數為示範值。繪圖頁仍負責編輯和匯出，未加入一般二維求解器。手繪取樣、曲邊、局部電極與非零高斯源項尚未支援。
- **驗證**　[公式與取向](decisions/scientific/SDR-0005-rectangular-poisson.md#雙層平板的介面電荷)和[重跑紀錄](DEVELOPMENT_STATUS.md#雙層平板的二維驗證)。+20 μC/m² 時，介面 0.856037 V，最大電位誤差 4.88 × 10⁻¹⁵ V。獨立審查後修正共同電位偏移與端點型別。117 項二維瀏覽器、111 項單元測試、5 項一維 v4、正式 GUI 和正弦範例皆通過。
- **後續候選**　負責人也提出雙絞線剖面。可用均勻介質中兩根等半徑平行圓導體的靜電剖面，量測每米電容。這個基準不含三維絞距效應，尚未實作。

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
