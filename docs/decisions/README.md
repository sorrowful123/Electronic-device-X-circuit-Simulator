# 決策索引

技術紀錄 TDR 說明程式責任、資料結構、介面與計算工具。學術紀錄 SDR 說明模型、假設、方程、適用範圍與驗證方法。混合問題分開記錄、彼此連結，避免同一公式在多處演變。

下列初始紀錄於 2026-12-21 整理。來源為專案負責人在規劃討論中確認的方向，另有 [MVP 草案](../superpowers/specs/2026-12-21-device-mvp-design.md) 可對照。決策狀態只涵蓋各檔列明的範圍。整份草案仍待審閱，實作程度另查[開發進度](../DEVELOPMENT_STATUS.md)。

| 紀錄 | 已確認的方向 | 未定或延後 |
| --- | --- | --- |
| [TDR-0001](technical/TDR-0001-architecture.md) | [數值方法研究平台](technical/TDR-0001-architecture.md#數值方法研究平台)、Mixed-Mode 與三個獨立分支、PyTorch 的角色。端點介面 DC 必備 I、G，Q、C 成對選填。為支援模型替換，[優先採用嵌套式](technical/TDR-0001-architecture.md#嵌套式耦合與模型替換)，保留全耦合 | 自動選法的研究與驗證。介面審閱與耦合實作排程見 TDR-0006 |
| [TDR-0002](technical/TDR-0002-math.md) | 物理方程 AD、M0 設定與比較契約、M2 方案 C（數值組裝核心與 DenseAD、SparseAD 轉換層）、[共用線性求解入口](technical/TDR-0002-math.md#共用線性求解入口)、[CPU 預條件器與試步回復](technical/TDR-0002-math.md#預條件器與試步回復)、[CPU Krylov 方法](technical/TDR-0002-math.md#cpu-krylov-方法) | 兩種 AD 的實際效能比較、跨求解器索引、非線性求解與尺度化、GPU 預條件器管理、元件與電路的時間控制 |
| [TDR-0003](technical/TDR-0003-mesh.md) | M1 先做一維 Mesh、Field、DOF。先定義材料範圍，啟動求解才建網。保留[手動參數、規則式與自適應](technical/TDR-0003-mesh.md#一維網格的三種操作模式)。初始密度依源項及二維邊界分布並可調。試驗密度指數、每區下限、「目標段數＋最大段數」和[源項混合布點](technical/TDR-0003-mesh.md#源項的基本解析度與物理加密)。各網格可選不同細分方法。[先 M4 固定網格二維靜電，再於 M5 驗證一維 GPU](technical/TDR-0003-mesh.md#m4-與-m5-的順序)。MVP 矩形四元樹可由 CPU 管理，CPU 與 GPU 均實跑 Poisson | [實心圖形與二維網格預覽試驗](technical/TDR-0003-mesh.md#實心圖形與二維網格預覽)、[幾何填色與源項加密](technical/TDR-0003-mesh.md#幾何填色與源項加密)、[二維加密的三種依據](technical/TDR-0003-mesh.md#二維加密的三種依據)、[多條布點規則的協調](technical/TDR-0003-mesh.md#多條布點規則如何協調)、密度參數、分區與一維 GPU 加速、細分準則與跨格三角形的四元樹映射 |
| [TDR-0004](technical/TDR-0004-handoff.md) | 可替換技能與跨對話交接 | 外掛品牌及版本不綁定 |
| [TDR-0005](technical/TDR-0005-gui.md) | GUI 先操作一維 Poisson，以著色指定環境及邊界，支援[實體區間與網格預覽](technical/TDR-0005-gui.md#三種網格模式的介面)。獨立函數源項與背景相加。[函數按鍵、滑桿、二維手繪與解析邊界、引用手繪區域作為定義域](technical/TDR-0005-gui.md#函數編輯與二維材料)。[選區域作畫、同材質同色](technical/TDR-0005-gui.md#二維繪圖工具與材料色票)。[平移材料時源項可固定或跟隨](technical/TDR-0005-gui.md#材料平移與源項座標)。[圖形尺寸、碰牆滑動與貼邊填色](technical/TDR-0005-gui.md#圖形參數與畫布邊緣)。[CAD 點選、零厚度邊界與按面填色](technical/TDR-0005-gui.md#cad-邊界與填色)。[自訂畫布、剖面提取與 CAD 擦除](technical/TDR-0005-gui.md#剖面提取與畫布範圍)。[縮放與平移視野](technical/TDR-0005-gui.md#縮放與平移視野)。[一維 PN 接面工作台](technical/TDR-0005-gui.md#一維-pn-接面工作台) | 原型與求解器整合、二維區域表示及手繪取樣精度、其他分支操作與長期平台 |
| [TDR-0006](technical/TDR-0006-circuit.md) | 先用基本元件驗證獨立 DC 與暫態電路。[電路圖與子電路](technical/TDR-0005-gui.md#電路圖與子電路)、[電感與放大器](technical/TDR-0006-circuit.md#電感與電壓放大器)、[積分法選項](technical/TDR-0006-circuit.md#暫態方法選擇)、[VSVO](technical/TDR-0006-circuit.md#vsvo-控制器) | [嵌套式 DC](technical/TDR-0001-architecture.md#嵌套式耦合與模型替換)已驗證單一汲極負載，多端整合待審 |
| [SDR-0001](scientific/SDR-0001-discretization.md) | FVM、Box Method、M2 一維 Poisson 方程與正弦解收斂門檻 | 二維通量公式與收斂門檻、[接縫模板與格心反例的適用範圍](scientific/SDR-0001-discretization.md#接縫模板與格心通量的適用範圍) |
| [SDR-0002](scientific/SDR-0002-pn.md) | [一維矽 PN 漂移擴散與 SRH](scientific/SDR-0002-pn.md#一維矽接面基準)，優先延伸至[二維矽漂移擴散](scientific/SDR-0002-pn.md#二維矽漂移擴散)，雪崩崩潰留待 MVP 後 | 製程校準、崩潰模型 |
| [SDR-0003](scientific/SDR-0003-variation.md) | 以緊湊模型生成製程變異研究資料 | VAE 架構、輸出、分布與校準 |
| [SDR-0004](scientific/SDR-0004-ad-numerics.md) | M0 輔助函數的值、導數與局部驗證 | 元件物理、全域 Jacobian 另驗 |
| [SDR-0005](scientific/SDR-0005-rectangular-poisson.md) | 二維矩形動態細分的速度與準確度供三角化方案取捨。[以鏡像法分開檢查網格與外框](scientific/SDR-0005-rectangular-poisson.md#鏡像法與有限畫布) | [雙層平板驗證](scientific/SDR-0005-rectangular-poisson.md#雙層平板的介面電荷)、[圓周交點對照](scientific/SDR-0005-rectangular-poisson.md#圓周交點對照)、一般曲邊與開放邊界處理、粗細子面通量、精度與計時細節 |
| [SDR-0006](scientific/SDR-0006-control-volume-transfer.md) | 研究中，尚未選定改網轉移方法 | 新舊控制體積相交、載子總量與局部峰值、跨材料轉移 |
| [SDR-0007](scientific/SDR-0007-poisson-charge.md) | 研究中，含窄峰取樣、GUI 著色換算、集中電荷、薄層分配、[相鄰倍率與段數預算](scientific/SDR-0007-poisson-charge.md#目標段數與最大段數)及[雙峰誤差比較](scientific/SDR-0007-poisson-charge.md#雙高斯峰的混合布點) | 函數求積、初始網格與交界平滑、一維集中源輸入、二維界面與孤立點的範圍 |
| [SDR-0008](scientific/SDR-0008-function-domains.md) | 函數加減取聯集、乘除與巢狀函數取座標交集。[選取手繪區域後截去區域外的貢獻](scientific/SDR-0008-function-domains.md#手繪區域與公式條件) | 區域與公式條件合用、嚴格代入值檢查、缺項和非法值的區分、物理單位與求積 |
| [SDR-0009](scientific/SDR-0009-circuit.md) | 以簡化二極體做非線性驗證，另用 RC 解析解及[半波整流與濾波](scientific/SDR-0009-circuit.md#正弦半波整流與濾波)檢查暫態 | [積分法比較](scientific/SDR-0009-circuit.md#積分法比較)及 [VSVO 誤差控制](scientific/SDR-0009-circuit.md#vsvo-誤差控制)已有驗證，接面儲電和模型校準待定 |
| [SDR-0010](scientific/SDR-0010-poisson-gpu.md) | M5 先驗單一大型一維案例。記錄跨區通量、百萬段初解誤差與全域修正 | Colab GPU 實測、區塊大小、傳輸與全域求解成本 |
| [SDR-0011](scientific/SDR-0011-m5-solvers.md) | 以操作數比較一維分區，另做[二維靜電與一維 PN 交叉比較](scientific/SDR-0011-m5-solvers.md#二維靜電與一維-pn-交叉比較) | [FGMRES 與 Block Jacobi 重用](scientific/SDR-0011-m5-solvers.md#colab-t4-驗收與掃描順序)已做 CPU 與 T4 數值驗證。[尺度化、殘差修正與乘積捨入](scientific/SDR-0011-m5-solvers.md#尺度化殘差修正與乘積捨入)已做 CPU 對照。重建準則、加速比、多重網格、Schur 補、改網及端點縮減待驗 |
| [SDR-0012](scientific/SDR-0012-device-checks.md) | 對照[求解流程與方法表](../DEVICE_SOLVER_GUIDE.md)，按步驟查閱幾何、源項、迭代與守恆的驗證紀錄 | 研究整理。二維輸運的旋轉試驗、跨材料轉移與端點驗證仍待實作 |
| [SDR-0013](scientific/SDR-0013-mos.md) | 理想一維 MOS 的閘極、矽側半格電荷、準靜態微分電容與半解析對照 | 已確認一維範例和交叉驗證，已做四級加密。二維延伸見下一項，非理想模型待研究 |
| [SDR-0014](scientific/SDR-0014-mos2d.md) | 二維 MOS 的全覆蓋對照、有限閘長、電荷響應分區與端點場 | 已確認先核對一維再縮短閘極。幾何、絕緣外框與網格屬本次研究設定，已做數值驗證 |
| [SDR-0015](scientific/SDR-0015-nmos.md) | 平面 nMOS 的接觸、中央截面電流和低汲壓換法基準 | 原兩種閘長已做 200 點掃描、16 點加密及[四端微分電導比較](scientific/SDR-0015-nmos.md#四端直流微分電導)。另建[長通道與緊湊模型對照](scientific/SDR-0015-nmos.md#長通道與緊湊模型對照)，弱反轉與高場待查 |

## 更新方法

1. 將會改變後續工作的討論結論記入對應紀錄。相同議題可附有日期的進展。新議題取該類別下一個未用編號，新增檔案並更新本索引。尚未定案也可留案。
2. 寫明日期、狀態、來源與確認者、問題、選擇與理由、替代方案、影響、驗證方式和未決事項。來源可為使用者確認摘要、程式碼版本或可查證的文獻。未取得來源就標為待查。
3. SDR 另記符號、單位、模型假設、適用區間、驗證基準及文獻定位。把專案採用意向、文獻結論、數值實驗分開。TDR 另記受影響模組、介面相容性及回歸檢查。
4. 狀態採 Proposed（提案）、Researching（研究）、Accepted（負責人確認）、Deferred（延後）、Rejected（否決）、Superseded（已取代）。已核准決策改變時，新建紀錄說明理由，舊紀錄標明取代者，雙向連結並保留歷史。
5. 在進度或交接引用編號，避免只留下「見上次聊天」。研究資料若存於本機，標明尚未進版控，記錄可分享的出處並先核對授權。
