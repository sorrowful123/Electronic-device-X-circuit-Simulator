# 開發進度

更新日期 2026-12-31。M0、M1 與 M2 一維 CPU 版已完成，可使用[一維 Poisson 操作介面](#一維-poisson-操作介面)。短期任務看[交接](DEVELOPMENT_HANDOFF.md)，設計狀態看[決策](decisions/README.md)。

## 里程碑

目前 M 系列涵蓋共用數學核心與元件模擬器，下一個數值模擬目標是 M3。沿用 `d8b5f2e` 的分組，M4–M6 尚未逐項分配工作。

| 里程碑 | 實作與驗證 | 尚缺 |
| --- | --- | --- |
| M0 自動微分 | 已完成 · [25 項](#m0-驗證基準)。獨立 ADContext、DenseAD、SparseAD、數值函數 | 舊版與一般次方差異見文末 |
| M1 Mesh、Field、DOF | 已完成 · [20 項](#m1-一維驗證)。一維非均勻網格、場、局部與全域編號 | [分區、材料側拆分及二維擴充](decisions/technical/TDR-0003-mesh.md)待設計 |
| M2 共用組裝與一維 Poisson | 已完成 · [30 項](#m2-一維驗證)。[方案 C](decisions/technical/TDR-0002-math.md)、固定電荷、兩端定電位，三路均達二階 | 尚無正式 AD 效能結論或分區實作 |
| M3 一維 PN 接面漂移擴散 | [目標已確認](decisions/scientific/SDR-0002-pn.md)，尚未實作 | 熱平衡、正逆偏 I–V、總電流守恆與 GUI 驗收。[設計草案](superpowers/specs/2026-12-21-device-mvp-design.md)中的未知量、接觸條件及 SRH 復合模型仍待審閱 |
| M4–M6 二維 Poisson 與動態細分 | [矩形四元樹與 CPU／實體 GPU 實測納入 MVP](decisions/scientific/SDR-0005-rectangular-poisson.md)。已另做[雙層平板固定網格 CPU 驗證](#雙層平板的二維驗證)，動態細分尚未實作 | 先比較矩形求解速度與精度，再評估四元樹三角化。另保留三角網格 Poisson 基準 |
| GUI 圖形使用者介面 | [首版可操作 M2](#一維-poisson-操作介面)，[三種網格模式](#三種網格模式)、實體區間與端點著色、求解、比較及匯出。[一維函數編輯器](#一維函數編輯器原型)與[二維 CAD、填色建網和邊界條件](#cad-點選與邊界條件)可分別試用，支援[剖面提取與自訂範圍](#剖面影像與自訂畫布)、[畫布縮放與平移](#二維畫布縮放與平移) | 函數源項接入 M2、二維任意公式、曲邊格面與物理條件組裝、[M3 完成後以 GUI 驗收](decisions/technical/TDR-0005-gui.md)，其他分支與長期平台待定 |

**其他方向**　[電路模擬器、緊湊模型與神經網路、元件模擬器](decisions/technical/TDR-0001-architecture.md)同等重要，頂層為 Mixed-Mode Simulation。本分支已完成[緊湊模型與獨立電路驗證](compact-v1.md)。[製程變異與 PyTorch 模型](decisions/scientific/SDR-0003-variation.md)、共用耦合介面待續。[雪崩崩潰](decisions/scientific/SDR-0002-pn.md)留作 MVP 後的進階挑戰。

## 緊湊模型與神經網路

### 移除獨立重建網路的聯合訓練

**2027-01-02 · compact-ml**　[第 35 輪、重跑指令及量測定義](mos-process-joint.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#移除獨立重建網路的聯合訓練) · [圖集](figures/process-joint/Direct35.pdf)。實驗程式 f4e465b。P2、P4、P7 各三個種子，兩種方法共 18 份電性模型。固定掃描輸出電導 RMSE 由 8.46、13.35、17.34 變為 10.69、12.74、13.53 µS。P7 的元件間電導變異 R² 從 0.835 提高到 0.960，隨機偏壓仍有 492/98,304 點低於 −1 µS。

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -B -W error -m unittest tests.test_mos_process_joint tests.test_mos_curve_joint tests.test_mos_process tests.test_mos_encoder_path tests.test_mos_curve_vae tests.test_mos_small_ann tests.test_mos_curve_gds tests.test_mos_zero_latent tests.test_mos_curve_dense -v
~~~

51 項通過，無失敗或跳過。18 份權重各抽 39 個偏壓，AD 對四階中心差分最大絕對差 2.604 × 10⁻¹³ S。原九組預測與第 33 輪逐值一致。從獨立壓縮包重建 8 份 CSV、7 張 PNG、互動 HTML 和 22 個陣列一致。離線互動頁檢查桌面及手機寬度、108 個讀值與滑桿。Colab 筆記本以固定版本本機原始碼在 CPU 跑過 smoke。未驗證雲端下載、GPU、全專案、實測或電路收斂。

### 同製程的尺寸與編碼軌跡

**2027-01-02 · compact-ml**　[第 34 輪](mos-encoder-path.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#同製程的尺寸與編碼軌跡)。P7 的 3 個種子、4 條路徑共 2,172 筆，沿用第 33 輪的資料與 VAE。每個尺寸重新編碼兩條轉移曲線。

~~~bash
python -B -W error -m unittest tests.test_mos_encoder_path tests.test_mos_process tests.test_mos_zero_latent tests.test_mos_small_ann tests.test_mos_curve_vae tests.test_mos_curve_gds -v
python -B -W error -m examples.mos_cvae.encoder_path --root /tmp/mos33 --out /tmp/mos34
~~~

CPU 33 項通過，無跳過或失敗。起點電流與留測資料、固定長度時加倍寬度的電流比皆通過相對容差 1e−12。步距減半後三種子的同步總路程相對差皆低於 2.4e−6。離線包獨立重算 paths.csv、summary.csv 逐位元組相同。Chromium 離線檢查 24 組端點、旋轉、重設、縮放、逐步切換及 375 px 版寬。未評估實測資料或跨尺寸預測準確度。

### 受限製程變異

**2027-01-02 · compact-ml**　[第 33 輪、假設與重跑方法](mos-process.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#受限製程變異) · [Colab](../examples/mos_cvae/MOS_Process.ipynb)。程式 59697f3。三組配對的合成 NMOS，P7 的輸入變動為 −4.775% 至 +4.915%。四條掃描電流 NRMSE 0.321%，電導 RMSE 17.34 µS。隨機偏壓的電導 RMSE 10.59 µS，533/98,304 點低於 −1 µS。

~~~bash
python -B -W error -m unittest tests.test_mos_process tests.test_mos_zero_latent tests.test_mos_small_ann tests.test_mos_curve_vae tests.test_mos_curve_gds -v
~~~

29 項通過，無失敗或跳過。40 顆舊資料範圍內元件的 10,720 個掃描點與 V1.1 Dual Number 比較，電流與偏導最大絕對差 3.01 × 10⁻¹⁶ A 以內、5.29 × 10⁻¹⁶ S 以內。64 顆 P7 各 7 點五點差分，步距 20 µV，與教師偏導最大差 1.38 × 10⁻¹² S。另核對九份 ANN 各 39 點、63 組掃描及標稱評分、六頁圖集與離線重算。筆記本使用本機固定版本程式碼通過 CPU smoke 及續跑。未跑全專案、Colab GPU、實測或電路收斂。

### 固定零向量的標稱元件

**2027-01-01 · compact-ml**　[第 32 輪與重跑方法](mos-zero-latent.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#固定零向量的標稱元件)。三個種子、四種 ANN 架構，固定原始零、縮放後零、生成噪聲零或標稱編碼。30 × 5 原始零在四條掃描、1,024 個隨機偏壓的電導 RMSE 為 9.14、7.37 µS。掃描只一個種子重現 1.8 V 的先降後升，隨機偏壓仍有 14/3,072 點低於 −1 µS。

~~~bash
python -B -W error -m unittest tests.test_mos_zero_latent tests.test_mos_small_ann tests.test_mos_curve_vae tests.test_mos_curve_gds -v
~~~

24 項通過，無失敗或跳過。CPU 雙精度逐一核對 12 份原逐顆編碼基準，從曲線重算 144 組標稱誤差。電壓五點差分步距 20 µV，48 組各 39 個偏壓，與自動微分最大差 3.55 × 10⁻¹³ S。離線解壓後重跑，CSV、NPZ 與 PNG 位元一致，另檢視 PDF 三頁。未跑全專案、GPU、量測或電路收斂。

### 小型電流 ANN 的寬深與泛化

**2027-01-01 · compact-ml**　[第 31 輪與重跑命令](mos-small-ann.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#小型電流-ann-的寬深與泛化) · [Colab](../examples/mos_cvae/MOS_Small_ANN.ipynb)。程式 78dccab、圖表 c6e4a67。以第 20 輪的兩層電流模型比較 30 × 2、60 × 2、30 × 5、60 × 5。30 × 5 在 20 組未見尺寸的四條掃描及隨機偏壓，電導 RMSE 為 13.86、11.60 µS。固定編碼的 64 顆測試元件分別為 9.95、7.92 µS。高閘壓轉折仍不穩定。

`python -B -W error -m unittest tests.test_mos_small_ann tests.test_mos_curve_vae tests.test_mos_curve_gds tests.test_mos_curve_dense tests.test_mos_curve_joint -v` 通過 33 項，無跳過。比對第 20 輪三份原模型權重和訓練紀錄，重算 4,464 條掃描。各模型抽 39 點以五點差分核對自動微分，最大差異小於 3.31 × 10⁻¹³ S。封存後離線重算六份 CSV 與掃描陣列一致。驗證本機 CPU 筆記本 smoke 和重跑，另核對互動圖 4,512 組選擇。尚未驗證全專案、Colab GPU、實測或電路收斂。

### 寬深網路與低比例 Asinh

**2027-01-01 · compact-ml**　[第 30 輪與重跑命令](mos-ann-capacity.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#寬深網路與低比例-asinh) · [Colab](../examples/mos_cvae/MOS_ANN_Capacity.ipynb)。程式 9a92304。三個種子、十二組設定，比較 128 × 9、192 × 9、128 × 19 的 Tanh 殘差純 ANN。全新四個尺寸的 P1 全域電導 RMSE 依序為 4.59、5.17、5.08 µS，單點含偏導計時為各架構 P1 和 F5 六份權重的中位數 3.25、4.10、5.45 ms。加大網路出現部分種子的基體電荷失準。F4 的典型誤差與 F6 的小電導精度值得保留，轉折仍有偏差。未更動預設。

執行 `python3 -B -W error -m unittest discover -v` 通過 411 項，新增電荷報表後執行 `python3 -B -W error -m unittest tests.test_mos_ann_capacity tests.test_mos_ann_shape -v` 通過 16 項，範圍重疊。重現上一輪 864 筆評分、198 筆數值檢查和 576 筆訓練紀錄。重算 3,996 條掃描與 1,332 組模型及尺寸的[偏導與守恆檢查](figures/ann-capacity/checks.csv)。另核對本機 CPU 筆記本 smoke、重跑沿用權重與雙工作程序只評估 F5。封存解壓後以 CPU 離線重算 36 份權重，七份非計時 CSV 完全一致，所有掃描陣列逐值相同。未實測部署、Colab GPU、實際量測或電路收斂。

### 電導損失與激活函數

**2027-01-01 · compact-ml**　[第 29 輪、方法與重跑命令](mos-ann-shape.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#電導損失與激活函數)。程式 0cb439f，PyTorch 2.8 CPU 雙精度。三個種子、十組設定。比較五種電導損失配比、配對與差值項、直接替換 SELU。新四組的全偏壓電導 RMSE 為 A 3.73、AC1 4.56、P1 4.23、SELU-A 15.09 µS。高閘壓轉折仍不穩定。保留既有預設。

`python3 -B -W error -m unittest discover -v` 在啟動時收集 402 項。另補兩項測試後執行 `python -B -W error -m unittest tests.test_mos_ann_shape tests.test_mos_ann_mixed tests.test_mos_ann_geometry tests.test_mos_single_device tests.test_mos_ann_coverage tests.test_mos_ann_coverage_silu tests.test_mos_log_slope -v`，收集 46 項。兩次皆無失敗或跳過，覆蓋範圍重疊。另完成雙工作程序 AC2 × Tanh／SELU 小規模訓練、單工作程序重載、本機筆記本 smoke 與續跑。重算 2,970 條掃描指標，針對 990 組模型與尺寸核對五點差分與 AD，Tanh 最大電流偏導誤差低於 3.74 × 10⁻¹³ S，SELU 達 8.48 µS。檢查[第一層激活輸入零點](figures/ann-shape/jumps.csv)及[守恆](figures/ann-shape/checks.csv)。封存檔解壓離線重算六份 CSV 及所有掃描陣列一致。未在 Colab GPU、真實製程或電路中驗證。

### 固定訓練預算的混合取樣

**2027-01-01 · compact-ml**　[第二十八輪與重跑命令](mos-ann-mixed.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#固定訓練預算的混合取樣)。程式 5c9dd7f、ce94766。PyTorch 2.8 CPU 雙精度。沿用第 27 輪六份純 ANN 權重並從頭訓練六份混合取樣模型。每尺寸 4,096 點、6,144 次更新、三個種子、兩種汲端電導權重，Mono 維持 25。原 16 組和新 4 組留測尺寸在權重 25 時，1.8 V 掃描電導 RMSE 分別下降 16.5% 和 17.5%，兩種取樣都只有 1/20 組重現先降後升。[相鄰訓練線](figures/ann-mixed/neighbors.png)也低估轉折，原 16 組全偏壓的負電導超標點從 677 增至 711。

`python -B -W error -m unittest tests.test_mos_ann_mixed tests.test_mos_ann_geometry tests.test_mos_single_device tests.test_mos_ann_coverage tests.test_mos_ann_coverage_silu tests.test_mos_log_slope -v` 通過 37 項，無失敗或跳過。另跑雙工作程序 smoke、三種子 pilot、本機 CPU 筆記本 smoke 與續跑。離線解壓 12 份模型和資料重新評估，八份 CSV 逐位元組一致。第 27 輪 150 筆評分、150 筆核對和 576 筆損失與原始檔一致。348 組模型與尺寸各抽 32 點，四端五點差分對 AD 最大差異 3.96 × 10⁻¹³ S、7.94 × 10⁻²⁴ F。[守恆核對](figures/ann-mixed/checks.csv) · [訓練紀錄](figures/ann-mixed/history.csv)。未跑全專案測試、Colab GPU、外插、實測或電路收斂。

### 純 ANN 的寬度與長度插值

**2027-01-01 · compact-ml**　[第二十七輪與重跑命令](mos-ann-geometry.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#純-ann-的寬度與長度插值)。程式 059c400，PyTorch 2.8 CPU 雙精度。使用 9 組訓練尺寸，另保留 16 組測試，分開輸入寬度和長度。四端電導歸一化、Mono 25 均保留。汲端電導權重從 1 提至 25，48 個未見尺寸與種子配對的電導 RMSE 均改善，電容矩陣相對二範數誤差均上升。固定汲壓 1.8 V、基板偏壓 0 V，閘壓 2.90、3.20、3.30 V 三點的中位數曲線先降後升者只有 2 和 1 組，V1.1 為 16 組。

`python -B -W error -m unittest tests.test_mos_ann_geometry tests.test_mos_single_device tests.test_mos_ann_coverage tests.test_mos_ann_coverage_silu tests.test_mos_log_slope -v` 通過 30 項，無失敗或跳過。另跑雙工作程序 smoke 和三種子 pilot。逐一重載六份最佳權重核對驗證損失。150 組模型與尺寸各取 32 點，四端五點差分與 AD 最大差異在 2.74 × 10⁻¹³ S、7.33 × 10⁻²⁴ F 以內。[守恆核對](figures/ann-geometry/checks.csv) · [訓練紀錄](figures/ann-geometry/history.csv)。筆記本在本機 CPU 以 smoke 執行及續跑，離線解壓重算七份 CSV 一致。未跑全專案測試、Colab GPU、外插、實測或電路收斂。

### 聯合訓練與輸出電導轉折

**2027-01-01 · compact-ml**　[第二十六輪與重跑命令](mos-curve-joint.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#聯合訓練與輸出電導轉折)。程式 235c57e，PyTorch 2.8 CPU 雙精度。以 30 × 2 電流 ANN 兼任條件式解碼器，聯合訓練兩組各三個種子。固定汲壓 1.8 V 掃描，無 Mono 的電導 RMSE 中位數從 17.89 降到 14.71 µS，有 Mono 從 15.47 降到 15.09 µS。兩組均未穩定重現 2.90 至 3.20 V 的下降，其他偏壓仍有負電導。

`python -B -W error -m unittest tests.test_mos_curve_joint tests.test_mos_curve_dense tests.test_mos_curve_gds tests.test_mos_curve_vae tests.test_mos_cvae -v` 通過 33 項，無失敗或跳過。比對第 25 輪 84 筆評分與資料，重載六份新權重核對驗證損失。對六個新模型的 64 顆元件逐一檢查 1.8 V 掃描的 67 點，固定編碼、汲壓步長 20 µV 時五點差分與 AD 最大差異 4.05 × 10⁻¹³ S 以內。筆記本以本機 CPU 小規模執行及續跑，離線重算 ZIP 六份 CSV 一致。未跑全專案測試、Colab GPU、實測、先驗生成或電路收斂。

### 曲線 VAE 的密集取樣與 Mono Loss

**2027-01-01 · compact-ml**　[第二十五輪與重跑命令](mos-curve-dense.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#兩條曲線編碼後的密集偏壓與單調性)。程式 3044feb、d212ab1，PyTorch 2.8 CPU 雙精度。八條訓練曲線每顆另加 4,096 個隨機偏壓，四組三種子共 12 個 ANN。合用密集取樣及 25 倍單調性懲罰，四條測試掃描的輸出電導 RMSE 從 51.41 降至 24.58 µS，隨機測試從 31.89 降至 20.52 µS，負電導未消除。

`python -B -W error -m unittest discover -v` 通過 374 項。曲線 VAE、電導與密集取樣相關 19 項通過，新增負值幅度診斷後另以 `python -B -W error -m unittest tests.test_mos_curve_dense -v` 通過 6 項，均無失敗或跳過，三次有重疊。三個基準組的權重與訓練紀錄和第 20 輪完全一致。抽查 24 筆新標籤並重算 12 份最佳驗證值。固定編碼五點差分與 AD 的最大差異在原掃描為 2.53 × 10⁻¹³ S，隨機測試為 3.93 × 10⁻¹³ S。本機 CPU 小規模執行及續跑筆記本，離線 ZIP 重算五份 CSV 一致。未測 Colab GPU、實測或電路收斂。

### 對數斜率與輸出電導

**2027-01-01 · compact-ml**　[第二十四輪、圖表及重跑命令](mos-ann-log-slope.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#汲極電流對數斜率)。程式 872b64f、5a0a949。PyTorch 2.8 CPU 雙精度。重載三個原版 Tanh 網路，另訓練九個網路。固定 VDS = 0.7 V、VSB = 0.5 V，VGS 從 1.05 掃至 1.65 V，原版、平滑對數斜率、asinh 電導、後兩者各半的輸出電導 RMSE 中位數為 5.34、4.49、1.50、2.41 µS。三維 4,096 點則為 5.34、8.58、10.48、7.87 µS。

`python -B -W error -m unittest discover -v` 通過 369 項。另執行本輪及覆蓋實驗的 11 項，調整圖表後本輪 4 項再通過，均無失敗或跳過。核對三份舊權重和八份資料檔，重載全部權重比對最低驗證損失、三維測試集 RMSE、三條掃描及對數差分。五點中心差分與 ANN 偏導的最大絕對差低於 2.38 × 10⁻¹³ S 與 2.99 × 10⁻²⁴ F。[數值檢查](figures/ann-log-slope/checks.csv) · [分區指標](figures/ann-log-slope/scores.csv)。以快取原始碼在本機 CPU 執行筆記本小規模測試、續跑與打包，解壓交付 ZIP 後離線重算四份 CSV 一致。未測雲端 GPU、實測資料和電路收斂。

### 單顆元件的隱藏層比較

**2027-01-01 · compact-ml**　[第二十三輪與重跑命令](mos-ann-coverage-silu.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#固定偏壓覆蓋下的激活函數)。程式 985a68b。PyTorch 2.8 CPU 雙精度，四種偏壓取樣、三個種子。比較 12 個第二十二輪 Tanh 基準與 12 個新訓練的 SiLU 網路。三個密集組合計九對，SiLU 有七對在小電導區降低 RMSE，僅一對改善整體跨導。密集組在 0.7 V 掃描線低於 −1 µS 的次數從 67 降至 20，三維測試集則從 156 增至 173。

`python -B -W error -m unittest discover -v` 通過 364 項，包含本輪三項。增補圖表配對檢查後，`python -B -W error -m unittest tests.test_mos_ann_coverage_silu tests.test_mos_ann_coverage tests.test_mos_single_device -v` 通過 19 項，本輪四項亦單獨重跑通過。均無失敗或跳過。核對八份資料、三組初始化及 24 份權重，重新計算的五份 Tanh CSV 與前輪一致。SiLU 端點偏導對五點差分最大絕對差低於 9.73 × 10⁻¹⁴ S 與 1.80 × 10⁻²⁴ F。[數值檢查](figures/ann-coverage-silu/checks.csv) · [逐次配對](figures/ann-coverage-silu/paired.csv)。筆記本採本機快取原始碼，CPU 小規模執行、續跑與封存通過。從交付 ZIP 重算評估與圖表，全部 CSV 一致。未測雲端 GPU、實測資料或電路收斂。

### 單顆標稱元件的偏壓覆蓋

**2027-01-01 · compact-ml**　[第二十二輪、方法與重跑命令](mos-ann-coverage.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#單顆標稱元件的偏壓覆蓋)。程式 dea600a，PyTorch 2.8 CPU 雙精度。固定 V1.1 NMOS 的尺寸與溫度，12 個網路每次各訓練 6,144 步。48 與 4,096 個隨機訓練點的測試輸出電導 RMSE 中位數為 11.56 與 5.34 µS。密集網格的顯著負電導次數較少。密集隨機種子 22 在 VGS = 1.375 V、VDS = 0.7 V、VSB = 0.5 V 的輸出電導為 −2.89 µS，V1.1 為 +9.04 µS。Sobol 種子 21 的四端電荷誤差達 73.05%，保留該結果。

`python -B -W error -m unittest discover -v` 通過 360 項，其中本輪 6 項。增補診斷後以 `python -B -W error -m unittest tests.test_mos_ann_coverage -v` 通過 7 項，均無失敗、跳過。八組資料各抽九點核對 V1.1，重載所有最佳權重。五點差分與 ANN 自動微分最大絕對差低於 2.94 × 10⁻¹³ S 與 1.98 × 10⁻²⁴ F。[偏導與守恆](figures/ann-coverage/checks.csv) · [逐次結果](figures/ann-coverage/metrics.csv)。Colab 筆記本使用本機快取原始碼，CPU 小規模首次執行、沿用權重、封存通過。從交付 ZIP 離線重跑評估與繪圖，六份 CSV 和原始評估一致。未驗證雲端 GPU、量測資料或電路收斂。

### CVAE 的標稱元件

**2027-01-01 · compact-ml**　[原點對照與重跑方法](mos-cvae-d16-ratio.md#潛在向量原點與標稱元件)使用第二十一輪原版權重、三個種子，每個種子 8 種設計各 100 點。直接令 $\mathbf z=\mathbf 0$ 和取標稱觀測的後驗均值，電流 RMSE 中位數分別為 102.71 與 27.52 µA。分開載入 N、P 權重和使用原實驗成對載入流程得到相同結果。[標稱訓練提案](decisions/scientific/SDR-0003-variation.md#cvae-的標稱元件) 尚未實作。

### Golden Sample 的量測假設

**2026-12-31 · compact-ml**　[SDR-0003](decisions/scientific/SDR-0003-variation.md#golden-sample-的共享製程參數) 已確認同一份 Golden Sample 的 I–V、C–V 分開量測且共享製程參數。樣本間差異用於研究製程變異，平均僅用於萃取代表性緊湊模型參數。量產代表性與平均步驟仍待確認。僅更新文件，可用 `git diff --check b64b56e HEAD` 檢查格式，未更動第二十一輪的資料產生與訓練流程。

### 原 CVAE 的三項電導權重

**2026-12-31 · compact-ml**　[第二十一輪方法與命令](mos-cvae-d16-ratio.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#三項電導的誤差權重)。程式 ad7b88c、3da0bbc。PyTorch 2.8 CPU 雙精度。六個第十三輪基準網路、十八個新網路，三個訓練種子，兩批各 64 顆測試元件。各極性重算權重使新批次的跨導與輸出電導 RMSE 中位數分別降 20.7%、26.7%。電容相對誤差從 8.85% 增至 18.54%，在一對固定元件的反相器掃描中 5/99 未收斂。

- 核實 384 張相異參數卡。基準在舊批次的偏壓、參數卡、後驗均值、電流與三項電導逐值重現。逐檔核對訓練 RMS、三項權重及末段最佳驗證損失。重算 11,520 筆訓練及驗證總損失，最大絕對差 2.85 × 10⁻¹⁴ 以內。
- [數值檢查](figures/cvae-d16-ratio/checks.csv)固定各元件的後驗均值，每條掃描取中間點，逐端以 20 µV 步長五點差分核對。電導最大絕對差低於 2.63 × 10⁻¹³ S，電荷偏導低於 6.84 × 10⁻²⁴ F。全掃描四端電荷和為零，四端電流偏導和絕對值低於 1.74 × 10⁻¹⁸ S，電容矩陣列和及行和絕對值低於 2.53 × 10⁻²⁹ F。
- `python -B -W error -m unittest discover -s tests -p 'test_mos*.py' -v` 跑 104 項，後續 `tests.test_mos_d16_ratio` 跑 6 項（含新增 2 項），`tests.test_compact_bench` 跑 7 項。合計 113 項相異測試通過，零跳過。筆記本以本機固定版本快取執行 CPU smoke，驗證續跑、七頁 PDF 及 ZIP。未驗證網路下載、Drive、GPU、實測或一般電路收斂性。

### 輸出電導損失權重 25

**2026-12-31 · compact-ml**　[第二十輪方法與命令](mos-curve-gds.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#輸出電導監督與初始尺度)。程式 40eeb0b，PyTorch 2.8 CPU 雙精度。八條組直接加權時未見掃描電導 RMSE 從 120.80 升至 318.63 µS，改用 mS 初始化後配對結果為 103.30 降至 51.41 µS。

- 自動微分計算 124,416 個訓練與驗證位置的電導，核對電流與第十九輪資料相同。重讀權重確認各種子跨設定的元件編碼相同，重算 24 個 ANN 的 64 顆測試元件各 430 個曲線位置的電流與偏導、誤差及負電導數。原始基準重現。[差分檢查](figures/curve-gds/audit.csv)每個 ANN 取首顆元件 39 個位置，閘壓及汲壓偏導與 20 µV 五點差分最大絕對差低於 4.15 × 10⁻¹³ S。
- [新增六項測試](../tests/test_mos_curve_gds.py)和原有測試共 76 項通過，零跳過。CPU smoke 執行整份筆記本並檢查封裝。未驗證雲端取檔、Drive、GPU、實測或這個 ANN 的電路收斂。

### 兩條轉移曲線與獨立 ANN

**2026-12-31 · `compact-ml`**　[第十九輪方法和命令](mos-curve-vae.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#兩階段的元件辨識與電流擬合)。程式 `24676b9`，PyTorch 2.8 CPU 雙精度，三組 VAE 與六個 30 × 2 Tanh ANN。每顆元件以兩條各 81 點的曲線辨識。後段 ANN 從兩條加到八條時，未見掃描的電流 NRMSE 中位數由 5.697% 降至 1.333%，輸出電導 RMSE 由 242.97 降至 120.80 µS。

- 檢查 1,280 顆不同參數的元件，抽查訓練和驗證資料與 AD 真值，重讀三份權重，重算 64 顆測試元件全部 430 個曲線位置的電流及偏導、VAE 重建與 1,024 組生成樣本，核對存檔。[數值檢驗](figures/curve-vae/audit.csv)對各 ANN 首顆測試元件取 39 點，閘壓和汲壓的自動微分與 20 µV 五點差分最大絕對差低於 4.15 × 10⁻¹³ S。
- [新增 8 項測試](../tests/test_mos_curve_vae.py)與第十八輪 62 項共 70 項通過，零跳過。筆記本使用本機固定版本快取跑完 CPU smoke，核對 ZIP。雲端下載、Drive、CUDA、實測、電荷與此 ANN 的電路模擬尚未驗證。

### 單顆 ANN 的 SiLU 對照

**2026-12-31 · `compact-ml`**　[第十八輪方法與命令](mos-ann-silu.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#隱藏層激活與輸出電導)。程式 `bf65829`，PyTorch 2.8 CPU 雙精度。對 C、E 做兩種資料量、兩種監督、三種子的配對。4,096 點共同監督時，0.5 V 基板偏壓平面換用 SiLU 後，C 的輸出電導 RMSE 中位數由 12.34 升至 29.08 µS，E 從 38.37 降至 23.93 µS。僅電流時 E 從 70.88 降至 66.26 µS。

- 重讀 48 份權重，核對最低驗證步數，從每份 13,983 個測試偏壓每隔 83 點重算一次電流與偏導。從全陣列重算 144 列的誤差和負電導次數，與保存值一致。[加密組](figures/ann-silu/dense/audit.csv)與[原取樣](figures/ann-silu/pilot/audit.csv)各模型檢查 106 點，四端偏導與 20 µV 五點差分的最大絕對差低於 2.44 × 10⁻¹³ S。另在每模型 171 個中心縮小雙側間距，見 [continuity.csv](figures/ann-silu/dense/continuity.csv)。
- [新增六項測試](../tests/test_mos_ann_silu.py)連同第十七輪的七組測試共 62 項通過，零跳過。本機固定原始碼快取、CPU smoke 已跑完筆記本和封裝。尚未驗證遠端取檔、Drive、GPU、實測或 ANN 電路收斂。

### 單顆 ANN 輸出函數

**2026-12-31 · `compact-ml`**　[第十七輪方法與命令](mos-ann-heads.md) · [SDR-0003](decisions/scientific/SDR-0003-variation.md#單顆-ann-的電流表示與監督)。程式 `6342e36`，PyTorch 2.8 CPU 雙精度，60 個模型各 1,536 步。1,024 與 4,096 個訓練偏壓共用驗證點及三個基板偏壓測試平面。加密組同時監督電流及偏導時，0.5 V 基板偏壓平面上 C、D、E 的輸出電導 RMSE 中位數為 12.34、40.72、38.37 µS，低於 −10 pS 的次數為 927、0、0（各 13,467 點）。

- [加密數值驗證](figures/ann-heads/dense/audit.csv)與[原取樣](figures/ann-heads/pilot/audit.csv)各模型 106 個偏壓，用 20 µV 五點差分核對四個端點，最大絕對差小於 5.95 × 10⁻¹³ S。60 份權重重讀後每隔 83 筆重算一次，與保存值一致。逐一重算 180 列的電流 NRMSE、電導 RMSE 與負值次數。模型間精度差異另見報告。
- [單元測試](../tests/test_mos_ann_heads.py)與既有 anchor_gm、bias_maps、single_device、mos_cvae、compact、compact_bench 共 56 項通過，零跳過。筆記本以本地固定版本的檔案快取跑完 smoke、圖表及封裝，未測雲端取檔、Drive、CUDA、實測或 ANN 電路。訓練與評估限定單顆合成元件。

### 偏壓殘差圖與局部斜率校準

**2026-12-31 · `compact-ml`**　[第十六輪](mos-cvae-bias-maps.md)以第十五輪 CPU 雙精度權重計算 67 × 67 網格、另一基板偏壓單點及 1.525 V 留出線。[網格彙整](figures/cvae-bias-maps/maps.npz)包含 12 組殘差圖和參考值。[校準表](figures/cvae-bias-maps/local.csv)另列負電導次數。兩次計算的圖陣列、三份數值 CSV 和離線 HTML 相同。

- `python -B -W error -m unittest tests.test_mos_bias_maps tests.test_mos_anchor_gm tests.test_mos_single_device tests.test_compact tests.test_compact_bench -v` 40 項通過，失敗及跳過均為 0。[獨立檢查](figures/cvae-bias-maps/audit.csv)在固定 z 的 6,912 個工作點對照原始端點 Jacobian 和 20 µV 五點差分，電導最大絕對差小於 2.58 × 10⁻¹³ S。三張 V1.1 卡各查九點的導數，64 張參考卡各九個重合點和既有快取一致。
- Chromium 以網頁內容載入方式核對 16 組選單狀態和峰值按鈕，另查 390 像素寬的排版。PDF 11 頁可渲染。局部校準僅為離線試算，未確認電路收斂或實際量測精度。

### 單點電流與跨導

**2026-12-31 · `compact-ml`**　[程式](../examples/mos_cvae/anchor_gm.py) `f514d16`。[第十五輪說明與指令](mos-cvae-anchor-gm.md)、[圖集](figures/cvae-anchor-gm/CVAE-ID-gm.pdf)、[偏壓範圍](figures/cvae-anchor-gm/ranges.csv)、[配對比較](figures/cvae-anchor-gm/pairs.csv)、[完整摘要](figures/cvae-anchor-gm/summary.csv)、[導數驗證](figures/cvae-anchor-gm/audit.csv) 及 [Colab](../examples/mos_cvae/MOS_CVAE_ID_GM.ipynb)。

- CPU 雙精度，兩個 Decoder、三個種子、兩種觀測共 12 個網路。重訓的六個 A 組與上輪 V 的尺度、權重及歷程相同。B 組僅加一個標準化觀測跨導，初始權重增量為零。資料重新產生後逐張量相同。原測試 16 顆與新測試 64 顆的所有種子配對均改善差異分數，但新批的高壓輸出電導誤差上升。256 × 3 的中位數由 6.40% 升至 6.72%，128 × 9 由 8.45% 升至 9.10%。
- 驗證 120 顆教師的固定觀測點，跨導與五點差分最大絕對差小於 2.29 × 10⁻¹³ S。12 個網路共查 8,640 點，固定 z 後以 20 µV 五點差分檢查，電導與電容最大絕對差小於 2.46 × 10⁻¹³ S 與 3.07 × 10⁻²⁴ F，電流及電荷守恆。重載下載包的 12 組權重，10 份實驗表及兩份稽核表逐位元相同。
- `python -B -W error -m unittest tests.test_mos_anchor_gm tests.test_mos_single_device tests.test_compact tests.test_compact_bench -v` 33 項通過，失敗及略過均為 0。本機 Jupyter `smoke` 執行 7 個程式格，核對 24 份來源及 26 個匯出檔。尚未測試 GPU、雲端 Colab、實測資料、其他幾何及溫度、PMOS、電路收斂與暫態。

### 單顆 NMOS 與 Sigmoid

**2026-12-31 · `compact-ml`**　[訓練與選模](../examples/mos_cvae/single_device.py) `4f207d7`。[第十四輪方法與重跑方式](mos-ann-sigmoid.md)、[21 頁圖集](figures/ann-sigmoid/ANN-Sigmoid.pdf)、[分組比較](figures/ann-sigmoid/comparison.csv)、[等價換算](figures/ann-sigmoid/equivalence.csv)、[同電流案例](figures/ann-sigmoid/matched.csv)、[數值驗證](figures/ann-sigmoid/audit.csv) 及 [Colab](../examples/mos_cvae/MOS_ANN_Sigmoid.ipynb)。

- `pilot` 使用 CPU 雙精度、種子 21 至 23。固定一顆 NMOS 的四種監督任務共 90 個網路，另外 18 個網路比較已知製程擾動與單點推斷。每個網路獨立更新 1,536 次。訓練、驗證及測試分別使用 1,024、192 及 516 個不重疊的偏壓。已核對 5,184 筆損失、最佳權重與排程。
- 18 個三層 Tanh 網路換算為 Sigmoid 後，電流與電導的最大絕對差均小於 7.81 × 10⁻¹⁸，單位分別為 A、S。固定單顆完整監督時，128 × 9 殘差 Tanh 的綜合電流誤差 0.20%，額外加入單調性懲罰後負輸出電導由 80 降至 40 點，仍有局部負值。
- 教師以 11 點檢查 Dense、Sparse 和五點差分。網路固定 z 後以 20 µV 五點差分驗證 3,402 點，電導與電容最大絕對差小於 1.94 × 10⁻¹³ S 與 3.18 × 10⁻²⁴ F，電流、電荷守恆。從解壓目錄重載 108 組權重未觸發重訓，八份結果及一份稽核 CSV 與打包內容逐位元相同。
- `python -B -W error -m unittest discover -s tests -t . -p 'test_mos_*.py' -v` 通過 55 項。新增對照後執行 `python -B -W error -m unittest tests.test_mos_single_device tests.test_compact tests.test_compact_bench -v` 通過 28 項，扣除重複共 79 項，失敗及略過均為 0。本機 Jupyter `smoke` 完成 7 個程式格，核對 22 份來源和 67 個匯出檔。未驗證雲端、GPU、其他元件設計及電路實用性。

### D16 延長微調與 SIREN

**2026-12-31 · `compact-ml`**　[程式](../examples/mos_cvae/d16_siren.py) `a80275c`。[第十三輪實驗與重跑方式](mos-cvae-d16-siren.md)、[圖集](figures/cvae-d16-siren/D16-SIREN.pdf)、[微調配對](figures/cvae-d16-siren/tune.csv)、[驗證分項](figures/cvae-d16-siren/breakdown.csv)、[電性](figures/cvae-d16-siren/summary.csv)、[加密掃描](figures/cvae-d16-siren/dense.csv)、[反相器](figures/cvae-d16-siren/dc_summary.csv) 及 [Colab](../examples/mos_cvae/MOS_CVAE_D16_SIREN.ipynb)。

- `pilot` 使用 V1.1 合成的 448 張相異參數卡，沿用種子 17、18、19 的 12 個控制網路並訓練 24 個新網路。兩個 Tanh 組共用初訓，長版在第二階段另抽 40 輪並重排餘弦衰減，第三階段維持配對。SIREN 從頭訓練。已核對 8,160 筆歷程的損失、階段長度、學習率及選模紀錄。
- 12 對長版 Tanh 末段驗證總損失與電導項均降低。SIREN 與長版 Tanh 相比，總損失改善 0 對，電導項改善 1 對。新卡 E0 的 0.05 V 跨導誤差由長版 Tanh 的 11.48% 降至 SIREN 的 7.28%，1.8 V 輸出電導誤差由 25.56% 升至 34.33%。
- 檢查 24 個新網路共 120 個偏壓點的函數值、導數及守恆。三批電性掃描中 23,620 個低於 −10 pS 的輸出電導均由 20 µV 五點差分複核。另在新卡逐設計將 25 點加密為 193 點，檢查原取樣點與總變差。
- 兩批反相器共 15,840 次 DC 求解，含 V1.1 及九組網路組合。880 次未收斂，其中 876 次為二週期。未收斂末兩步的 1,760 筆總斜率與五點差分的最大絕對差小於 1.93 × 10⁻¹³ S。用種子 17 原卡第一對元件獨立重跑三組，逐步紀錄一致。
- CPU 雙精度。`python -B -W error -m unittest discover -v` 通過 299 項，失敗及略過均為 0。本機 Jupyter `smoke` 執行 7 個程式格，核對 39 份來源檔及匯出包。未測雲端 Colab、GPU、Drive、`full`、暫態和量測資料。

### D16 單調性與 L2

**2026-12-31 · `compact-ml`**　[程式](../examples/mos_cvae/d16_l2.py) `ff55a32`。[第十二輪實驗與重跑方式](mos-cvae-d16-l2.md)、[圖集](figures/cvae-d16-l2/D16-L2.pdf)、[微調配對](figures/cvae-d16-l2/tune.csv)、[電性](figures/cvae-d16-l2/summary.csv)、[負電導](figures/cvae-d16-l2/risk.csv)、[反相器](figures/cvae-d16-l2/dc_summary.csv) 及 [Colab](../examples/mos_cvae/MOS_CVAE_D16_L2.ipynb)。

- **設計與結果**　V1.1 `pilot`、CPU 雙精度、448 張相異參數卡。兩種 Encoder、兩種極性、種子 17 至 19、四種設定。沿用前輪 12 個控制模型，新增 36 個。訓練與驗證共 10,080 筆逐輪紀錄，兩個 L2 組共用初訓。第二階段從 20 改為 60 輪後，12 對末段最佳驗證損失中位數下降 17.19%。E2 新卡反相器從短版 0 次失敗增至長版 67 次，兩組各 792 次。
- **數值驗證**　檢查三階段權重、最佳輪、學習率、損失分解、180 組端點偏導與守恆。重算 360 筆逐種子電性和 120 筆摘要。三批掃描共 25,227 個低於 −10 pS 的輸出電導點，汲極電壓步距 20 µV 的五點差分均確認。20,592 次反相器 DC 檢查含 1,474 次未收斂，其中 1,473 次為二週期振盪。失敗末兩步共 2,948 點的總電流斜率和差分最大絕對誤差為 6.41 × 10⁻¹⁴ S。
- **測試**　`python -B -W error -m unittest discover -v` 執行 296 項，全數通過，無失敗或跳過。本機 Jupyter CPU `smoke` 執行 7 個程式區塊並驗證 81 個輸出檔。解壓三個續訓包，以報告中的指令省略 `--dc` 重評，48 個末段權重檔均未改寫，`loss`、`stages`、`summary`、`seeds`、`variation`、`designs`、`prior` 七份 CSV 逐位元組相同。尚未驗證 GPU、雲端 Colab、Drive、`full`、暫態及實測元件。

### D16 加寬 Encoder

**2026-12-31 · `compact-ml`**　[程式](../examples/mos_cvae/d16_encoder.py) `e37afea`。[第十一輪實驗與重跑方式](mos-cvae-d16-encoder.md)、[九頁報告](figures/cvae-d16-encoder/D16-encoder.pdf)、[元件差異](figures/cvae-d16-encoder/variation.csv)、[逐輪損失](figures/cvae-d16-encoder/loss.csv)、[電性](figures/cvae-d16-encoder/summary.csv)、[振盪與差分](figures/cvae-d16-encoder/cycle.csv)及 [Colab](../examples/mos_cvae/MOS_CVAE_D16_Encoder.ipynb)。

- `python -B -W error -m unittest discover -v` 通過 292 項，失敗與跳過均為零。新增 `tests.test_mos_d16_encoder` 三項，涵蓋初始 Decoder 與排程一致、獨立測試卡、續訓與載入檢查、差異分數及匯出。固定 37 個原始檔，本機 CPU Jupyter 跑完 `smoke` 七個程式區塊，驗證匯出壓縮包及筆記本版本。
- CPU PyTorch float64。核對 384 張合成參數卡無重複，兩組起始 Decoder 逐值相同，每對網路共用 1,200 次更新的觀測及查詢抽樣順序。沿用前輪 E0，原卡輸出逐值相同。核對 E2 六個網路各階段最佳權重、Adam 步數、學習率及 KL 係數。重算共 2,400 輪損失、60 行逐種子電性、20 行摘要。
- 沿用[第九輪偏壓與容許值](#d16-三階段訓練加倍)檢查 E2 的 30 組函數、稠密與稀疏雙數導數、守恆。兩批卡在兩組模型合計 2,736 個低於 −10 pS 的輸出電導經固定後驗平均、20 µV 步長五點差分確認。反相器四種配對的 30 次失敗都進入兩點振盪。60 個迭代位置的 KCL 斜率與五點差分最大差距 3.82 × 10⁻¹⁴ S。
- 完整包解壓重評、重算交叉配對指標及彙整既存電路紀錄，11 份 CSV 逐位元組相同。另從權重重跑 V1.1 和四種配對，兩批共 7,920 筆直流紀錄的所有彙整欄位均相同。只加寬 NMOS 時兩批反相器皆收斂，新卡固定 0.7 V 的負電導點仍由 260 增至 353，尚待獨立種子驗證。

### D16 電導擬合權重

**2026-12-31 · `compact-ml`**　[程式](../examples/mos_cvae/d16_weight.py) `c883666`。[第十輪實驗及重跑方式](mos-cvae-d16-weight.md)、[損失](figures/cvae-d16-weight/loss.csv)、[末段最佳值](figures/cvae-d16-weight/best.csv)、[電性](figures/cvae-d16-weight/summary.csv)、[反相器](figures/cvae-d16-weight/dc_trials.csv)及 [Colab](../examples/mos_cvae/MOS_CVAE_D16_Weight.ipynb)。

- `python -B -W error -m unittest discover -v` 通過 289 項，失敗和跳過均為零。當中 `tests.test_mos_d16_epochs` 三項測試涵蓋第一批總損失差額、兩種權重的續訓隔離、前輪預測一致及三批測試卡的報告。筆記本固定 36 個來源檔，本機 CPU Jupyter 跑完 `smoke` 七個程式區塊並驗證匯出檔。
- CPU PyTorch float64。三個種子分極性訓練，兩組的設定僅差 `wg`。逐項重算兩組合計 2,400 輪的訓練與驗證損失，核對六個新網路的排程與最佳權重。前輪兩批測試卡的控制組預測逐值相同。訓練、驗證及三批測試合計 448 張元件參數卡無重複。
- 沿用[前輪五組電壓與容許值](#d16-三階段訓練加倍)，以 `tests.test_compact.check_derivatives` 檢查 30 組函數、雙數導數及守恆。三批資料四條曲線兩組權重合計 4,049 個低於 −10 pS 的輸出電導，固定後驗均值做五點差分複核後皆低於門檻。另獨立重算 90 組逐種子指標與 30 組彙總。
- 解壓續訓包後以 CLI 重評與彙整已存電路紀錄，損失、逐種子指標、彙總、反相器四份 CSV 均逐位元組一致。反相器控制組沿用前輪原卡八對 792 次紀錄，新組 792 次皆收斂。固定 1.8 V 的輸出電導誤差仍約 29%，0.7 V 出現負電導的點增多。

### D16 三階段訓練加倍

**2026-12-31 · `compact-ml`**　[程式](../examples/mos_cvae/d16_epochs.py) `96bf31f`。[第九輪實驗與重跑方式](mos-cvae-d16-epochs.md)、[逐輪損失](figures/cvae-d16-epochs/loss.csv)、[階段最佳值](figures/cvae-d16-epochs/stages.csv)、[逐種子電性](figures/cvae-d16-epochs/seeds.csv)、[八對反相器](figures/cvae-d16-epochs/dc_trials.csv)及 [Colab](../examples/mos_cvae/MOS_CVAE_D16_Epochs.ipynb)。

- `python -W error -m unittest discover -s tests -t . -p 'test_mos*.py' -v` 通過 41 項，包含先前單獨執行的 7 項分批與輪數測試，失敗與跳過均為零。Colab 筆記本固定 35 個來源檔案，在本機 Jupyter CPU 跑完 7 個程式區塊的 `smoke`，匯出包校驗通過。
- CPU PyTorch float64，三個種子分開訓練 NMOS、PMOS。逐一核實 6 × 200 輪的學習率、KL 暖身、每階段 Adam 步數、驗證最佳權重。前 600 次更新與原單顆抽樣相同，後 600 次續抽，原控制組權重不變。四組資料共 384 張參數卡無重複。
- 以 `tests.test_compact.check_derivatives` 檢查六個網路，兩種極性按正負號套用五組 G、D、B、S 電壓 (1, 0.05, −0.5, 0)、(2, 0.7, −0.5, 0)、(2, 1.8, −0.5, 0)、(2.5, 3, −0.5, 0)、(1, 0, 0, 0) V。30 組函數、守恆與稠密、稀疏雙數通過。五點差分步長 20 µV，導數相對容許值 5e−6，電導及電容絕對容許值 1e−11 S、2e−22 F。兩批卡、四條曲線及三種方法中，7,900 個低於 −10 pS 的輸出電導以差分複核，均低於門檻。
- 獨立重算 90 組逐種子指標及 30 組彙總。另從完整壓縮包解壓重評並彙整已存電路紀錄，五份 CSV 均與原檔逐位元組一致。D16 加倍後原卡合併電流誤差由 4.36% 降至 2.19%，新卡由 4.20% 降至 2.13%。八對反相器 792 次中還有 3 次二週期振盪。固定 1.8 V 的輸出電導仍偏差，未推廣至正式電路。

### CVAE 同顆元件的 16 個工作點

**2026-12-31 · `compact-ml`**　[實驗程式](../examples/mos_cvae/device_batch.py) `dc7be4f`。[第八輪與重跑方式](mos-cvae-device-batch.md)、[首批資料](figures/cvae-device-batch/first_batch.csv)、[逐種子結果](figures/cvae-device-batch/seeds.csv)、[案例](figures/cvae-device-batch/example.png)、[八對反相器](figures/cvae-device-batch/pair_trials.csv)與 [Colab](../examples/mos_cvae/MOS_CVAE_Device_Batch.ipynb)。

- `python -W error -m unittest discover -s tests -t . -p 'test_mos*.py' -v` 通過 38 項，失敗與跳過均為零。涵蓋實際批次、配對標籤、固定查詢的觀測波動、訓練續跑及圖表。Colab 筆記本用固定版本 34 個本機來源檔在 Jupyter CPU 跑完 `smoke` 的 7 個程式區塊，ZIP 檢查通過。
- 三種子四個新組、兩極性合計 24 個新網路，另沿用 E 和 E_batch 的 12 個網路。寬域監督下，每批 16 顆改成一顆 16 點，掃描電流誤差由 2.14% 升至 4.36%，八對 DC 各 792 次失敗 51 與 384 次。三種子、兩極性的配對資料逐列比對集合和重數，訓練、驗證、測試與先驗參考合計 832 張卡未重複。檢查續訓與各階段最佳驗證權重、網格和掃描分數、固定查詢波動及彙整。
- `tests.test_compact.check_derivatives` 以 36 個網路固定後驗，極性歸一的 G、D、B、S 電壓 (2, 0.7, −0.5, 0)、(2.5, 3, −0.5, 0)、(1, 0, 0, 0) V，108 組 DenseAD、SparseAD、五點差分與守恆均通過。步長 20 µV，相對容差 5 × 10⁻⁶，絕對容差 10⁻¹¹ S 與 2 × 10⁻²² F。六組各篩 98,688 點，低於 −10 pS 的 45,291 點經差分確認，V1.1 為零。

### CVAE 五種方法與組內變異損失

**2026-12-30 · `compact-ml`**　[程式](../examples/mos_cvae/variation.py) `4a0e720`。[五組結果及重跑](mos-cvae-variation.md)、[圖集](figures/cvae-variation/report.pdf)、[逐種子紀錄](figures/cvae-variation/seeds.csv)、[八對反相器](figures/cvae-variation/pair_trials.csv)和 [Colab](../examples/mos_cvae/MOS_CVAE_Variation.ipynb)。

- `python -B -W error -m unittest discover -s tests -t . -p 'test_mos*.py' -v` 共 34 項通過，失敗與跳過均為零。涵蓋[新增 5 項](../tests/test_mos_variation.py)的中心化、梯度、不同偏壓及溫度隔離、續訓與報告。本機 Jupyter `smoke` 執行 7 個程式格，核對 34 個原始碼快取檔與匯出 ZIP。未跑全專案測試、Colab 雲端、GPU、Drive 或 `full`。
- `python -B -m examples.mos_cvae.variation --root /tmp/mos-variation --profile pilot --seeds 17 18 19 --device cpu`。PyTorch 2.8.0、NumPy 2.3.5。24 個 E 對照網路的階段權重、歷程與前輪逐位元組一致，新增 6 個同點共用並加變異項的網路。各跑 100 輪，90 個階段權重對應該段最低驗證損失。訓練 192、驗證 64、新測試 64、先驗參考 512 顆，識別碼與參數卡 832 筆均無重複。核對網格對角線、掃描變異分數、彙整數字及有限性。
- `tests.test_compact.check_derivatives` 固定 30 個網路各自的後驗平均，以極性歸一後 G、D、B、S 電壓 (2, 0.7, −0.5, 0)、(2.5, 3, −0.5, 0)、(1, 0, 0, 0) V 檢查 90 組 DenseAD、SparseAD、五點差分及守恆。步長 20 µV，導數相對容差 5 × 10⁻⁶，絕對容差 10⁻¹¹ S 與 2 × 10⁻²² F，均通過。每組篩 98,688 點，共 64,960 個低於 −10 pS 的旗標經差分確認，V1.1 為零。
- 逐顆或整批抽點搭配 16 筆監督的掃描電流 NRMSE 分別為 2.46%、2.30%，八對反相器各 792 次 DC 求解失敗 67、12 次。只在同點重建、同點加同批、再加組內變異損失分別失敗 0、0、198 次。所有失敗點均為兩點往返。圖集與 Colab 預設只含第一對。五組的先驗散布與負電導仍待改善。

### CVAE 同批共用觀測偏壓

**2026-12-30 · `compact-ml`**　[實驗程式](../examples/mos_cvae/batch_bias.py) `c7918d0`。[方法與結果](mos-cvae-batch-bias.md)、[圖集](figures/cvae-batch-bias/report.pdf)、[逐種子結果](figures/cvae-batch-bias/seeds.csv)、[首批元件](figures/cvae-batch-bias/first_batch.csv)和 [Colab](../examples/mos_cvae/MOS_CVAE_Batch_Bias.ipynb)。沿用 B、E 單筆電流和前輪網路，每批 16 顆同極性元件洗牌後共用隨機工作點。分別比較同點重建、原版 16 筆監督。未混合兩種損失。

- `python -B -W error -m unittest discover -v` 執行 277 項，失敗 0、跳過 0。[4 項新增測試](../tests/test_mos_batch_bias.py)涵蓋 loss 實收批次與標籤、異點標籤不變、線性回歸噪聲項、續訓和圖表輸出。本機 Jupyter `smoke` 完成 7 個程式格，核對 32 個快取檔和匯出 ZIP。未實測雲端 Colab、GPU、Drive 或 `full`。
- `python -B -m examples.mos_cvae.batch_bias --root /tmp/mos-batch --profile pilot --seeds 17 18 19 --device cpu` 可重跑。PyTorch 2.8.0、NumPy 2.3.5。CPU 平行訓練 24 個網路，另重用前輪 24 個對照，所有對照的階段最佳權重和訓練紀錄與前輪逐位元組相同。每網路 100 輪，144 個階段權重均對應各段最低驗證損失。訓練 192、驗證 64、新測試 64、先驗參考 512 顆，832 個識別碼、參數卡均無重複。重算每個設計的原點誤差、原點與掃描變異分數，核對所有彙整欄位。
- `tests.test_compact.check_derivatives` 核對 48 個網路，反相器元件固定後驗平均，極性歸一後 G、D、B、S 電壓取 (2, 0.7, −0.5, 0)、(2.5, 3, −0.5, 0)、(1, 0, 0, 0) V。144 組 DenseAD、SparseAD、五點差分與守恆檢查通過。步長 20 µV，導數相對容差 5 × 10⁻⁶，絕對容差 10⁻¹¹ S 和 2 × 10⁻²² F。每組篩 98,688 點，八組共 115,196 個低於 −10 pS 的旗標經差分確認，V1.1 為零。
- E16 保持 16 筆異點監督一致，逐顆抽點與同批共用偏壓的掃描差異分數中位數為 0.520、0.417。E1 的結果為 0.313、0.371，掃描電流 NRMSE 為 11.35%、14.52%。E1 和 E16 三次配對從單次後驗抽樣線性讀回觀測電流的分數都下降。反相器只用一對元件，每組 99 次求解。V1.1 全收斂，E16 原版與共用分別有 9、1 次失敗，均集中在種子 19。所有組別的失敗點都有兩點往返。

### CVAE 同點與異點訓練

**2026-12-30 · `compact-ml`**　[程式](../examples/mos_cvae/same_bias.py) `4dccf8c`。[方法與結果](mos-cvae-same-bias.md)、[圖集](figures/cvae-same-bias/report.pdf)、[逐種子數據](figures/cvae-same-bias/seeds.csv)與 [Colab](../examples/mos_cvae/MOS_CVAE_Same_Bias.ipynb)。各極性保留前輪 B、E 的單筆觀測和網路。主要對照是重建同點一筆和另抽異點一筆，另以原版 16 筆作參照。

- `python -B -W error -m unittest discover -v` 執行 273 項，失敗 0、跳過 0，包含 [4 項新增測試](../tests/test_mos_same_bias.py)。本機 Jupyter `smoke` 完成 7 個程式格，核對 30 個快取檔與固定版本內容、筆記本及 ZIP。尚未在雲端 Colab、GPU、Drive 或 `full` 執行。
- `python -B -m examples.mos_cvae.same_bias --root /tmp/mos-bias --profile pilot --seeds 17 18 19 --device cpu` 可重跑。PyTorch 2.8.0、NumPy 2.3.5。實際平行訓練 24 個新網路，沿用前輪 12 個網路及其訓練歷程。訓練 192、驗證 64、新測試 64、獨立先驗參考 512 顆，識別碼與參數卡各 832 筆無重複。36 個網路各 100 輪，108 個階段最佳權重都對應該段最低驗證損失。網格、掃描和先驗預測均有限，網格第 10 點的後驗平均與獨立掃描使用的向量逐項相同。
- 在各網路的反相器元件上固定後驗平均，極性歸一的 G、D、B、S 端電壓取 (2, 0.7, −0.5, 0)、(2.5, 3, −0.5, 0)、(1, 0, 0, 0) V。`tests.test_compact.check_derivatives` 共 108 組 DenseAD、SparseAD、五點差分與守恆檢查通過。步長 20 µV，導數相對容差 5 × 10⁻⁶，絕對容差 10⁻¹¹ S 和 2 × 10⁻²² F。每組篩 98,688 點，六組合計 92,339 個低於 −10 pS 的旗標由差分確認，V1.1 為零。
- E 同點、異點各一筆的掃描差異分數中位數為 0.309、0.178，電流 NRMSE 為 11.43%、10.46%。原版 E 為 0.450、2.65%，同時改變標籤數和涵蓋範圍。單一對反相器元件的 99 次求解中，V1.1、E 同點和 B 異點全收斂。B 同點 15 次失敗集中種子 17，E 異點 16 次失敗集中種子 19，原版 B、E 有 2、10 次失敗，均出現兩點往返。尚未達部署條件。

### CVAE 單點與多點觀測

**2026-12-30 · `compact-ml`**　[實驗程式](../examples/mos_cvae/observation.py)版本 `6bd6bf6`。[研究報告與重跑路徑](mos-cvae-observation.md)、[圖集](figures/cvae-observation/report.pdf)、[逐種子紀錄](figures/cvae-observation/seeds.csv)和 [Colab](../examples/mos_cvae/MOS_CVAE_Observation.ipynb)已整理。CPU PyTorch 2.8.0、NumPy 2.3.5。NMOS、PMOS 分離，A–E 使用兩層 32 單元 Encoder、四維潛在變數與 128 × 9 殘差 Decoder。個體參數只用於建立 V1.1 合成標籤。

- `python -B -W error -m unittest discover -v` 共 269 項通過，無失敗或跳過。包含 `tests.test_mos_observation` 的 5 項。另以本機 Jupyter 和固定版本的原始碼快取執行 `smoke`，7 個程式格完成，ZIP 解壓檢查通過。未在 Colab 雲端、GPU、Drive 或 `full` 執行。
- `python -m examples.mos_cvae.observation --root /tmp/mos-obs --profile pilot --seeds 17 18 19 --device cpu` 可重跑。實測將訓練平行分派，重用前次 G6。核對訓練 192、驗證 64、測試 64、先驗獨立參考 512 顆的識別碼及參數無重複。30 個新網路與 6 個 G6 各有 100 輪紀錄，108 個階段最佳權重均符合該段驗證最小值，保存的預測均有限。
- 對每次訓練的反相器元件固定後驗平均，以 `tests.test_compact.check_derivatives` 測試極性歸一後的 G、D、B、S 端電壓 (2, 0.7, −0.5, 0)、(2.5, 3, −0.5, 0)、(1, 0, 0, 0) V。108 組 DenseAD、SparseAD 及電流、電荷守恆檢查通過。五點差分步長 20 µV，導數相對容差 5 × 10⁻⁶，絕對容差 10⁻¹¹ S 與 2 × 10⁻²² F。6 組各篩 98,688 點，共 25,265 個低於 −10 pS 的旗標全部經五點差分確認，V1.1 同範圍為零。
- 三種子中位數下，C 用 16 筆電流達到同尺寸差異分數 0.506、電流 NRMSE 2.34%。B 一筆電流加偏壓接近零分，追加 E 標準化後為 0.481。獨立反相器只測一對，V1.1、C、D 各 0/99 失敗，E 有 9/99 失敗且集中種子 19。先驗生成散布、負電導及高閘壓跨導趨勢仍待改進。

### CVAE 深度與殘差連接

2026-12-29 · `compact-ml`　基準 `0754061`，實驗程式 `089f30f`。[設計與重跑指令](mos-cvae-depth.md) · [圖集](figures/cvae-depth/report.pdf) · [各種子測量](figures/cvae-depth/seeds.csv) · [Colab](../examples/mos_cvae/MOS_CVAE_Depth.ipynb)。

- `python -m unittest tests.test_mos_depth tests.test_mos_split tests.test_mos_cvae tests.test_compact tests.test_compact_bench -q` 共 36 項，失敗 0、跳過 0。包含等參數配對、零殘差恆等映射、續訓、獨立測試資料和圖表匯出。
- Python 3.12、PyTorch 2.8.0 CPU、NumPy 2.3.5。`pilot` 使用 20261230 的訓練與驗證資料、20261231 的測試與先驗參考，種子 17–19，六組、兩極性共 36 個網路，每個 100 輪。三段 checkpoint 都核對各段驗證最佳值。對每個最終模型，取反相器該顆元件的後驗均值，在極性歸一的 $(V_G,V_D,V_B,V_S)$ 為 $(2,0.7,-0.5,0)$、$(2.5,3,-0.5,0)$、$(1,0,0,0)$ V 下呼叫 `tests.test_compact.check_derivatives`。共 108 例通過稠密及稀疏 AD、五點差分和守恆檢查。步長 20 µV，偏導容許相對誤差 $5\times10^{-6}$，絕對誤差電導 10 pS、電荷偏導 $2\times10^{-22}$ F。
- G1 到 G6 的 $g_m$ 曲線誤差中位數依序為 6.90%、6.52%、6.31%、7.35%、6.42%、6.22%。每個架構在同一對 CMOS 元件各測 3 × 33 個 DC 點，失敗依序為 0、3、2、0、0、3 次，V1.1 每次都收斂。六組均有負電導。[高閘壓端點](figures/cvae-depth/gm-tail.csv)另列 64 顆元件 × 三種子 × 六組的兩點比較。
- 本機 Jupyter 下載固定版本的程式，與工作區逐檔相同。`smoke` 開啟權重匯出，8 個程式格執行完成。ZIP 完整性通過，包含 12 個最佳模型、8 張 PNG 和 8 頁 PDF。尚未測 Colab GPU、Drive 或 `full`。

### 分開訓練與單調性約束

2026-12-29 · `compact-ml`　基準 `5219306`，實驗程式 `f1ba537`。[設定、圖表與重跑指令](mos-cvae-split.md)、[逐種子數據](mos-cvae-split-results.csv)、[Colab](../examples/mos_cvae/MOS_CVAE_Split.ipynb)已備妥。

- `python -m unittest tests.test_mos_split tests.test_mos_cvae tests.test_compact tests.test_compact_bench -q` 共 31 項，失敗 0、跳過 0。新增獨立極性、兩種懲罰的混合梯度、剪枝、續訓、分流、實際步長、節點電導與多對檢查。`python -m examples.mos_cvae.study --root /tmp/split-study --profile smoke --prune --pairs 2` 完成。
- 三種子 `pilot` 資料種子 20261230。每組八對同一批測試元件，三次各掃 33 點。V1.1 失敗 0 次，混合 A、分開 B、再加單調性 C、再剪枝 D 依次失敗 136、143、32、216 次。527 次失敗皆有負節點 Jacobian，523 次呈現兩點往返。舊權重另重播原始三種子 DC，58 次失敗一致。暫態僅第二輪種子 17 首對試 100 ps，未驗收延遲。
- 本機 Jupyter 以固定版本下載原始碼，分別執行預設 `pilot` 及啟用 D、兩對的 `smoke`，各 10 個程式格完成。兩份 ZIP 均通過完整性檢查，含六張 PNG，模型權重可讀回。`pilot` 的 A/B/C 摘要與獨立 CPU 實驗種子 17 一致，計時除外。實際 Colab GPU、Drive 與 `full` 尚未測。

### CVAE 和 Taylor Gate 首輪試驗

2026-12-29 · `compact-ml`　從 `f0e2987` 開始，實驗程式 `0c86d92`。[參數、損失、啟動指令與試跑圖表](mos-cvae.md)及[筆記本](../examples/mos_cvae/MOS_CVAE.ipynb)已備妥。只使用原有 V1.1 本徵元件，未納入候選 PB 或老化。套件與測試獨立放在 `examples/mos_cvae` 與 `tests/test_mos_cvae.py`。

- Python 3.12、PyTorch 2.8.0+cpu、NumPy 2.3.5，`python -m unittest tests.test_mos_cvae tests.test_compact tests.test_compact_bench -q` 執行 27 項，失敗 0、跳過 0。涵蓋資料切分、觀測隔離、微調續跑、遮罩與切片後值及偏導、混合梯度、守恆、源汲交換、Dense／Sparse Dual Number 與五點差分。電流偏導絕對容差 10 pS、電荷偏導 2×10⁻²² F，相對容差 5×10⁻⁶。無 PyTorch 時會跳過 7 項新測試。
- `python -m examples.mos_cvae.data --profile full --seed 137 --root /tmp/mos-study/data` 試產並讀回 271,360 個有限工作點。正式 `full` 預設改用獨立資料種子 20261229，未訓練。`pilot` 固定資料種子 137，訓練種子 17、18、19，兩次獨立 CPU 執行的結果摘要除計時外一致。Dense 與 Taylor 的三次 $I_D$ 曲線誤差中位數分別為 6.20% 和 9.25%。兩組皆有經差分確認的負輸出電導、生成分布過寬與反相器 DC 失敗。不能交付為電路元件。
- 本機 Jupyter `nbclient` 驗證筆記本 10 個程式格，`smoke` 和預設 `pilot` 都完成。從固定提交下載的 `pilot` 四個分割與本機產生的陣列逐值相同。兩個 ZIP 皆含 25 檔、6 張圖，解碼器權重可載入。尚未實際使用託管 Colab GPU、Drive 和瀏覽器下載。待確認完整訓練、跨種子數據及[草案](superpowers/specs/2026-12-27-mosfet-vae-design.md)多對反相器門檻。

### 緊湊模型教材合編

2026-12-27 · `compact-ml` 基準 `746ce39`。[合編 PDF](../參考用/other/MOSFET-compact-model-handbook.pdf) 主文 32 頁，式（M1–M70），另附原稿五冊 56 頁。由四端公式回推垂直靜電、漂移擴散、分離輸運、CLM、Ward–Dutton 和隱式偏導。第 17 頁重算 V1 本徵 NMOS，第 22–28 頁整理 [device-solver 的 PB 更新](https://github.com/sorrowful123/Electronic-device-X-circuit-Simulator/blob/bb9b2d08e3789fdd8de0977308f3e669edb0751f/docs/pb-channel.md)。兩條分支的模型均未修改。PB 的固定遷移率長通道對照和 V1 高汲壓 BSIM3 驗證各有適用條件。

- **重建教材**　安裝 XeLaTeX、TikZ、Noto Sans／Serif CJK TC、DejaVu Sans Mono 與 PyMuPDF（本次 1.26.6）。在根目錄執行 `python3 -B docs/build-mosfet-handbook.py`，從 [TeX 主文](mosfet-handbook.tex) 和五冊 PDF 合編。[建置程式](build-mosfet-handbook.py) 逐頁核對文字和渲染，重建書籤與連結。已確認 88 頁、94 個書籤、369 個內部跳轉及 30 個來源連結，另核對 23 個不同引用檔案在各自提交中存在。
- **重算 V1**　`python3 -B -W error -m unittest tests.test_compact tests.test_compact_bench -q` 通過 20 項。依 [V1 文件](compact-v1.md) 的四端範例，汲電流 3.336067 mA，輸出電導 171.307 μS。
- **重算 PB**　在 `device-solver@bb9b2d0` 的獨立副本執行 `python3 -B -W error -m unittest tests.test_pb_channel -q` 通過 11 項。`python3 -B -W error -m examples.pb_channel --out /tmp/pb-results` 讀取保存的 TCAD 值，重算 112 筆平衡與 54 筆電流資料。固定相同低場輸運和材料，L4 弱反轉六點電流絕對相對誤差中位數由對齊舊式的 25.36% 降至 PB 的 6.69%。此次未重解二維器件，L4 電導與表面散射數據引自該版本研究紀錄。尚未驗證 PB 的端電容精度、高場與短通道適用性。

### 方案 B 的本徵元件基準

2026-12-27 · `compact-ml`　基準 `a26222b`。已選定由全連接 VAE 解碼器直接計算四端電流與電荷。[式（483–488）與試驗設計](superpowers/specs/2026-12-27-mosfet-vae-design.md)仍是提案。以下使用現有緊湊模型，無網路訓練或推論結果。

- 從倉庫根目錄執行 `OPENBLAS_NUM_THREADS=1 python3 -B -W error -m unittest tests.test_compact tests.test_compact_bench`，20 項通過，無失敗或跳過。未重跑全套測試。
- 用 [`tests.test_compact.evaluate`](../tests/test_compact.py) 檢查 `MOS(extrinsic=None)`。兩種極性、260／300.15／380 K、寬長組合 (10, 1) 和 (20, 0.55) μm。端電位為 $s(g,d,-b,0)$ V，NMOS 取 $s=1$，PMOS 取 $s=-1$。令 $g$ 取 0、0.8、2、3.3，$d$ 取 0、0.05、1.81、3.3，$b$ 取 0、2，共 384 點。另固定 $b=0$，$d$ 改取 −0.1、−0.04、3.34、3.4，共 192 點。Dense 原向與 Sparse 源汲互換後，按 G、S、B、D 重排列與欄，電流及電荷最大差小於 $2.61\times10^{-18}$ A 與 $7.58\times10^{-29}$ C，偏導最大差小於 $5.21\times10^{-18}$ S 與 $7.74\times10^{-29}$ F。
- 10 μm 寬、1 μm 長的 NMOS，300.15 K，$V_G=2$ V、$V_B=-0.5$ V、$V_D=V_S=0$。本徵 $I_D=0$，$g_{ds}=1.274$ mS，$Q_D=Q_S=-18.01$ fC。用 `Extrinsic()` 在相同內部端電位重算，汲端總電流約 5 fA。零汲壓約束僅適用於通道電流。
- 用 [`inverter(extrinsic=None)`](../examples/bsim3_compare/bench.py) 及 [V1.1 的脈波與步長](compact-v1.md)重跑。以 `brentq` 在 1.3–1.9 V 求 $V_{\rm in}=V_{\rm out}$，得到 1.65748 V，該點零頻增益 −58.53 V/V。100、50、25 ps 三種步長的內部節點 KCL 殘差均低於 1 pA。25 ps 時輸出 −0.02382 至 3.34246 V，閾值 1.65 V 線性內插的下降、上升延遲為 626.76、583.69 ps。反相器過衝支持擴充汲壓取樣範圍。

### 全連接 VAE 與反相器試算

2026-12-27 · `compact-ml`　基準 `2097925`。[全連接 VAE 的研究目標](decisions/scientific/SDR-0003-variation.md#全連接-vae-與電路模擬)已確認。下表是手動指定參數後的 [V1.1 反相器](../examples/bsim3_compare/bench.py)直流結果。尚未訓練 VAE，參考閘壓偏移是靈敏度試例，無實測分布或老化意義。

| NMOS 標稱寬度 | 參考閘壓偏移 0 mV | 參考閘壓偏移 +10 mV | 切換電壓變化 |
| --- | ---: | ---: | ---: |
| 10 μm | 1.65857 V | 1.66335 V | +4.78 mV |
| 12 μm | 1.61790 V | 1.62295 V | +5.05 mV |

重跑時沿用 `inverter()` 的 PMOS、負載、300.15 K、3.3 V 電源和兩管的 1 μm 長度。只改 NMOS 的 `width` 和 `reference`，後者以 0.8405846781 V 為基準。在 1.3–1.9 V 間用 `scipy.optimize.brentq` 解 `Bench.dc` 的 $V_{\rm out}(V_{\rm in})-V_{\rm in}=0$。四點的輸出與輸入差均小於 2 pV，再將輸出也固定在該電壓，輸出節點電流絕對值均低於 4 fA。從倉庫根目錄執行 `OPENBLAS_NUM_THREADS=1 python3 -B -W error -m unittest tests.test_compact tests.test_compact_bench`，既有 20 項全數通過。

### 老化與神經網路研究方向

2026-12-27 · `compact-ml`　基準 `12657ae`。[已確認研究範圍與資料來源](decisions/scientific/SDR-0003-variation.md#老化研究與神經網路訓練資料)。MOSFET 老化理論和傳統等效電路獨立研究。初期神經網路採用未老化的緊湊模型資料。網路架構、參數分布及老化模型尚待決定。僅更新文件，可用 `git diff --check 12657ae HEAD -- docs` 核對格式。

### 緊湊模型 V1.0 與 V1.1

2026-12-27 · `compact-ml`　基準 `6665946`。[式（473–482）、波形與重跑方法](compact-v1.md)涵蓋 NMOS／PMOS 的 DC、守恆電荷、Dense／Sparse 端點偏導、溫度、寄生電阻電容、接面與漏電。[研究取捨](decisions/scientific/SDR-0003-variation.md#模型定位與比較方式)記錄 CLM 的選擇與限制。

從倉庫根目錄設 `OPENBLAS_NUM_THREADS=1`。`python3 -B -W error -m unittest tests.test_compact tests.test_compact_bench -v` 新增 20 項通過。`python3 -B -W error -m unittest discover -v` 共 248 項通過，無失敗或跳過。`python3 -B -W error -m examples.bsim3_compare.compact_report /tmp/compact-v1` 驗證 1536 個樣本和 CMOS 反相器，三種步長最大 KCL 殘差低於 1 pA。

另以 ngspice 44.2 比較 10 條選參數曲線及 32 條額外曲線。CLM 改善額外曲線的 $g_{ds}$，$g_{mb}$ 和閘汲電荷偏導仍待校準。[DEVSIM 兩套網格 12 點](compact-v1-mos2d.csv)的電流差距相對細網格最大 1.47%，和緊湊模型的電流差距仍大。尚未對照同製程量測或專案自身二維 MOSFET，也未串接共用電路求解器。

### 兩區域交界與端點光滑性

2026-12-27 · `compact-ml`　以 `2ca5962` 為基準。[離線算例](../examples/bsim3_compare/tail.py)指定末段長度與曲率，隱式求交界電荷，計算電流、四端電荷和 Dense／Sparse 一階偏導。見[式（461–472）、交界圖與重跑程式](compact-tail.md)及[研究取捨](decisions/scientific/SDR-0003-variation.md#通道長度調變與其他直流修正)。快速模型未改。

從倉庫根目錄設定 `OPENBLAS_NUM_THREADS=1`，執行 `python3 -B -W error -m unittest tests.test_bsim3_tail -v` 新增 9 項通過。`python3 -B -W error -m unittest discover -v` 共 228 項通過，無失敗或跳過。1340 組試算中 1279 組有解，61 組指定長度未夾住正向解。式（472）兩個負電導反例經五點差分確認。未測二維元件、完整電路或暫態。

### 汲端接面與夾止區

2026-12-26 · `compact-ml`　以 `b9bb8d2` 為基準。[離線算例](../examples/bsim3_compare/junction.py)比較原端點與兩端接面通量條件。以熱平衡一致的漂移擴散式求電流，保留四端電荷、移動電子量及端點偏導。見[式（450–460）、曲線和重跑程式](compact-junction.md)及[研究取捨](decisions/scientific/SDR-0003-variation.md#通道長度調變與其他直流修正)。原快速模型未改。

從根目錄設定 `OPENBLAS_NUM_THREADS=1`，執行 `python3 -B -W error -m unittest tests.test_bsim3_junction -v` 新增 9 項通過。`python3 -B -W error -m unittest discover -v` 共 219 項通過，無失敗或跳過。A、B、C 兩組主對照由 512 加密至 1024 格，輸出電導最大絕對變動低於 0.064 μS。另跑 1072 次偏壓及邊界掃描和 ngspice 44.2 的 20 條示範曲線。未驗證二維元件、完整電路或暫態。

### 通道橫向電通量與端點響應

2026-12-26 · `compact-ml`　以 `609c8a4` 為基準。[聯立式](../examples/bsim3_compare/lateral.py)以固定端點求解一維邊值問題，分開反轉電荷與位移通量，支援兩種 Dual Number 端點偏導及小幅汲端電位擾動。另做[電阻與遷移率對照](../examples/bsim3_compare/access.py)。見[推導、圖與重跑程式](compact-lateral.md)和[研究取捨](decisions/scientific/SDR-0003-variation.md#通道長度調變與其他直流修正)。原模型未改。

從根目錄執行 `python3 -B -W error -m unittest tests.test_bsim3_lateral -v`，新增 12 項通過。`python3 -B -W error -m unittest discover -v` 共 210 項通過，無失敗或跳過。348 個工作點調緊容差並交換源汲，電流與電荷偏導最大絕對差小於 $8.41\times10^{-12}$ S 和 $1.20\times10^{-21}$ F。另以 ngspice 44.2 比較 20 條示範曲線及其 `uc=0` 對照。尚未測完整電路、暫態或二維元件。

### 漸變通道近似與汲端曲率

2026-12-26 · `compact-ml`　以 `beeb682` 為基準。[獨立算例](../examples/bsim3_compare/gradual.py)由原局部輸運解重建耗盡區電位。[式（429–437）、截面圖與重跑程式](compact-gradual.md)比較局部與全域 Poisson 殘差，以及 20 條 BSIM3 示範曲線。沒有修改原電流、電荷或端點偏導。[研究取捨](decisions/scientific/SDR-0003-variation.md#通道長度調變與其他直流修正)仍待元件模擬驗證。

從根目錄執行 `python3 -B -W error -m unittest tests.test_bsim3_gradual -v`，新增 6 項通過。`python3 -B -W error -m unittest discover -v` 共 198 項通過，無失敗或跳過。三組高場擴散假設各 4,498 個工作點，位置積分的長度相對誤差小於 $9.6\times10^{-15}$，耗盡區平均殘差與邊界通量核對的絕對差小於 $1.8\times10^{-13}$。未進行二維元件求解、完整電路或暫態測試。

### 通道縮短和能障降低的電荷檢查

2026-12-26 · `compact-ml`　以 `7f71465` 為基準。[研究算例](../examples/bsim3_compare/clm.py)在固定實體長度下，分開改變輸運長度與等效閘壓。[式（420–428）與重跑程式](compact-clm.md)比較三個工作點、20 條 BSIM3 曲線及四端偏導。[三方比對方向](decisions/scientific/SDR-0003-variation.md#模型定位與比較方式)已確認。元件模擬尚未納入。

從倉庫根目錄執行 `python3 -B -W error -m unittest tests.test_bsim3_clm -v`，新增 9 項通過。`python3 -B -W error -m unittest discover -v` 共 192 項通過，無失敗或跳過。2,450 個偏壓點比較 32 點換元和 192 點原座標，電流與電荷的端點偏導最大絕對差分別在 $2.88\times10^{-16}$ S 和 $3.29\times10^{-27}$ F 以內。ngspice 44.2 示範卡的 1,200 點中，1,169 點可以用非負的局部修正同時解釋電導和電荷斜率。未驗證有限偏壓的 CLM 定律、電路或暫態。

### 局部高場擴散與汲端電場

2026-12-26 · `compact-ml`　以 `a83577d` 為基準。[局部斜率研究算例](../examples/bsim3_compare/local_slope.py)新增選用的場相依擴散，原預設不變。見[式（414–419）、電場圖及重跑程式](compact-diffusion.md)和[研究取捨](decisions/scientific/SDR-0003-variation.md#參考點與準靜態電荷)。

從倉庫根目錄執行 `python3 -B -W error -m unittest tests.test_bsim3_diffusion -v`，新增 8 項通過。`python3 -B -W error -m unittest discover -v` 共 183 項通過，無失敗或跳過。兩組場相依試算各掃描 2,450 組固定偏壓及 2,048 個 Sobol 點。48 點換元對 384 點原座標，電流偏導及電荷偏導最大絕對差約 $1.42\times10^{-16}$ S、$5.56\times10^{-27}$ F。各 360 次負載線求解皆收斂。完整電路及暫態未測，極短區段的場缺少獨立物理驗證。

### 局部斜率的積分成本

2026-12-26 · `compact-ml`　以 `481015f` 為基準。[局部斜率算例](../examples/bsim3_compare/local_slope.py)保留原 `evaluate`，新增 32 點換元 `reduced` 與純直流 `dc`。見[式（410–413）、誤差圖、計時與重跑方式](compact-quadrature.md)及[研究取捨](decisions/scientific/SDR-0003-variation.md#參考點與準靜態電荷)。

從倉庫根目錄執行 `python3 -B -W error -m unittest tests.test_bsim3_quadrature -v`，新增 6 項通過。`python3 -B -W error -m unittest discover -v` 共 175 項通過，無失敗或跳過。以原 192 點為對照，2,450 組固定偏壓及另取的 2,048 個 Sobol 點中，32 點換元的電流、電流偏導、電荷及電荷偏導最大絕對差依次約為 $1.02\times10^{-16}$ A、$2.87\times10^{-16}$ S、$2.22\times10^{-27}$ C、$3.28\times10^{-27}$ F。各 360 次電阻負載線求解皆收斂。兩輪單顆元件計時均見直流耗時下降，幅度隨微分模式而異。完整電路與暫態未測。

### 割線與局部耗盡斜率的電性比較

2026-12-26 · `compact-ml`　以 `cafc289` 為基準。[局部斜率算例](../examples/bsim3_compare/local_slope.py)與割線共用端點、D-Avg 與 $F=1$，另以相同積分節點重現割線結果。見[式（404–409）、圖及重跑程式](compact-local-slope.md)與[研究取捨](decisions/scientific/SDR-0003-variation.md#參考點與準靜態電荷)。未修改共用核心、GUI、跨模組介面或既有直流模型的預設行為。

從倉庫根目錄執行 `python3 -B -W error -m unittest tests.test_bsim3_local -v`，新增 8 項通過。`python3 -B -W error -m unittest discover -v` 共 169 項通過，無失敗或跳過。2,450 組偏壓中，局部式的 96 與 192 點積分所得電荷偏導最大差 $1.49\times10^{-24}$ F。兩種斜率的汲端電荷分配比例最大差 0.1544 個百分點，$g_{ds}$ 最大差 50.90 μS。各 360 次電阻負載線求解皆收斂，工作點最多差 18.78 mV。尚未驗證完整電路與暫態。

### 分離輸運與四端電荷

2026-12-26 · `compact-ml`　以 `1b806df` 為基準。[獨立研究算例](../examples/bsim3_compare/separated.py)實作均勻摻雜、割線與分離輸運的核心電流及準靜態 Ward–Dutton 電荷。固定既有參數，暫取 $F=1$。見[式（393–403）、圖與重現程式](compact-ward-dutton.md)及[研究限制](decisions/scientific/SDR-0003-variation.md#參考點與準靜態電荷)。既有直流模型、共用數學核心、GUI 與電路介面均未改動。

從倉庫根目錄執行 `python3 -B -W error -m unittest tests.test_bsim3_separated -v`，新增 8 項通過。執行 `python3 -B -W error -m unittest discover -v`，含新增項目共 161 項通過，無失敗或跳過。另跑[2,450 組掃描](compact-ward-dutton.md#重現工作點與掃描)，Dense 正向與 Sparse 換向的電荷偏導最大差 $4.04\times10^{-27}$ F。四組沿位置獨立積分的電荷最大差 $1.43\times10^{-25}$ C。360 次單節點電阻負載線 Newton 求解均收斂，最多 10 步。完整電路及暫態未測。

### 緊湊模型的選式與驗證

2026-12-26 · `compact-ml`　以 `91ea07d` 為基準，更新[選式原則](decisions/scientific/SDR-0003-variation.md#緊湊模型的選式原則)。物理可解釋性與數值可計算性兩者都要滿足。保留 BSIM3 比較及[轉折位移與基板跨導的已知差異](compact-vertical.md#二十條輸出曲線)。本次未變更模型、參數或測試門檻。

重跑[局部自動微分檢查](compact-saturation.md#可重跑的局部自動微分檢查)，式（353）的 Dense、Sparse 各 120 組通過。[既有回歸](#飽和交界的連續性)共 38 項通過。這些結果不能代表式（351）的完整四端自動微分、端點電荷守恆或電路收斂已通過。

### 垂直摻雜與轉折位移

2026-12-26 · `compact-ml`　以 `499a956` 為基準，更新[研究筆記與比較圖](compact-vertical.md)。長通道 $L=4.7$ μm、$V_{GS}=3.25$ V 的轉折位移由原割線近似的 −240.9 mV，變為局部耗盡近似的 −222.7 mV。匹配源端電荷的均勻對照與非均勻主例分別為 −182.3、−161.4 mV。BSIM3 示範卡為 +102.1 mV。20 條曲線的 $g_{mb}$ 相對誤差中位數從原均勻局部模型的 79.19% 降至主例的 47.94%，電流則從 6.12% 升至 10.35%。[暫留作對照](decisions/scientific/SDR-0003-variation.md#垂直摻雜與轉折位移)。

[數值核對及重跑片段](compact-vertical.md#數值檢查與重跑)涵蓋五個剖面各 2,450 點的零汲壓、換向與偏導，另以二分法和差分驗算三組長通道結果。重跑[飽和交界](#飽和交界的連續性)所列 38 項回歸，全數通過。既有測試未涵蓋新試算、完整四端 AD 或電路收斂。

### 汲端電荷與基板反偏下的飽和轉折

2026-12-26 · `compact-ml`　以 `6043c19` 為基準，更新文件與[比較圖](figures/compact-saturation.png)。[式（362–370）與試算](compact-saturation.md#汲端電荷與速度飽和能否解釋轉折)分解核心電導，給出調整常數飽和速度與非負輸出係數時的局部限制。五個長度、兩個閘壓各比較 $V_{SB}=0,2$ V，十組轉折位移在示範卡和分離輸運核心方向相反。只令示範卡 `KETA=0`，九組改變方向。未改動模型卡或採用新參數。

[反偏對照](compact-saturation.md#以相同判準追蹤基板反偏)與[下界求積](compact-saturation.md#只調飽和速度的限制)附 Python 驗算。三種速度各檢查 2,450 點。最低速度下原試算求根有 8 點未收斂，加入殘差保護後全數通過，[偏導與中央差分](compact-saturation.md#求根與偏導檢查)最大絕對差低於 $2.6\times10^{-11}$ S。重跑[飽和交界的連續性](#飽和交界的連續性)所列 38 項回歸，全部通過。既有測試未涵蓋這次試算或電路收斂。

### 高場擴散與輸出倍率

2026-12-26 · `compact-ml`　以 `64c2825` 為基準，僅更新文件。[固定核心試算與式（359–361）](compact-saturation.md#高場擴散與輸出修正的分離檢查)顯示，長通道轉折處的核心斜率已高於 BSIM3，現行非負輸出倍率參數無法把它降低。降低高場擴散使該點接近目標，兩組高汲壓輸出電導誤差中位數卻都上升。未採用新的擴散參數。

三種擴散假設各檢查 2,450 點，核對零偏壓、換向、偏導及積分。重跑下節所列 38 項回歸，全部通過。這些既有測試未涵蓋新試算或完整電路收斂。

### 飽和交界的連續性

2026-12-26 · `compact-ml`　以 `53e368f` 為基準，只更新文件。[SDR-0003](decisions/scientific/SDR-0003-variation.md#飽和交界與電路求解)確認優先研究連續輸運，式（344）留作參考。[試算筆記](compact-saturation.md)記錄式（351–358）、參數、數值檢查與失準案例。分離輸運與平滑對照各檢查 2,450 個偏壓和尺寸組合，兩者在原交界的左右曲率皆趨近有限值。舊式、平滑對照與分離輸運各自重新校準後，在 108 條曲線的高汲壓輸出電導誤差中位數分別為 20.10%、19.77%、20.56%，另 72 條為 21.75%、22.12%、22.92%。無一致改善。

重跑[局部 AD 檢查](compact-saturation.md#可重跑的局部自動微分檢查)時，Dense 和 Sparse 各 120 組通過。既有回歸用 `python3 -B -W error -m unittest tests.test_bsim3_body tests.test_bsim3_dc tests.test_bsim3_compare tests.test_auxiliary tests.test_flux_math`，38 項通過、無失敗或跳過。這些既有測試不含新候選式。完整四端 AD、端點電荷、多節點及暫態未測，正式算例不變。

### 通道長度與低電流偏差

2026-12-26 · `compact-ml`　[保留式（245）供後續比較](decisions/scientific/SDR-0003-variation.md#保留通道長度對基板效應的影響)。沿用下節 D-Avg 的參數與積分方式，在 $V_{GS}=0.6$ V、$V_{DS}=1.8$ V、$V_{SB}=0$、$W=20$ μm 核對。短通道（0.5 μm）的 BSIM3 與 D-Avg 分別為 8.53、26.36 nA，長通道（5 μm）為 14.43、2.31 nA。這些是原模型的比較結果，式（245）尚未校準或驗證。

另用 [body.channel](../examples/bsim3_compare/body.py) 核對現行參考點。前四個引數皆為零，取 $\psi_r=0.90$ V、300.15 K、電流比例因子 1，分別代入 $n=1,1.3,1.6$。三組的 $q_s$、$q_d$ 與 1 的絕對差均低於 $10^{-12}$。

### 平均與局部垂直場的直流試算

2026-12-26 · `compact-ml`　[選式原則與兩個候選式](decisions/scientific/SDR-0003-variation.md#平均與局部垂直場的取捨)。以 `0691787` 為基準，沿用[第 5 冊算例](bsim3-body.md)的 BSIM3v3.3.0 示範卡、六條校準曲線、七個可調參數與相同的損失函數。下表是 24 條保留曲線各自相對 BSIM3 的正規化 RMSE，再跨曲線取中位數。基板接地與反偏各 12 條。D 系列只做記憶體試算，未加入算例或更換預設模型。

| 候選式 | 汲極電流 | 閘極跨導 | 基板跨導 | 輸出電導 |
| --- | ---: | ---: | ---: | ---: |
| C | 8.59% | 13.06% | 29.07% | 10.00% |
| D-Avg | 12.07% | 13.04% | 25.08% | 14.18% |
| D-Local | 12.00% | 13.05% | 25.17% | 14.00% |

重算時以第 5 冊的 `--body` 命令產生 `body/curves.csv`，其中含 BSIM3、B、固定參數對照與 C。以 C 的端點解將 $h\,dv$ 換成 $[2yh+(2y+\gamma)U_T]\,dy$，在兩端之間用 Gauss–Legendre 積分。D-Avg 用 3 點，D-Local 用 12 點，每次更新 $\theta$ 時重算局部遷移率。分別依 [study.calibrate](../examples/bsim3_compare/study.py) 的 C 流程重新擬合，固定參考電位 0.90 V。D-Local 改用 32 點覆核各曲線電流和三種電導，最大絕對差除以各曲線相應峰值均低於 $2\times10^{-15}$。

可用 `short_out6` 的 $V_{DS}=1.8$ V 核對。$W=20$ μm、$L=0.5$ μm、$V_{GS}=0.6$ V、$V_{SB}=0$ 時，BSIM3、C、D-Avg、D-Local 的電流依序為 8.53、27.84、26.36、26.43 nA。下列是以 SI 單位列出的試算參數，僅供複核。

| 候選式 | $V_R$ | $n$ | $\mu_0$ | $\eta$ | $\lambda_{1\,\mu m}$ | $\theta$ | $v_{sat}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D-Avg | 0.834553671 | 1.337334923 | 0.0657816503 | 0.0007161202 | 0.050802754 | 0.664050857 | 40366.115 |
| D-Local | 0.834159532 | 1.337305004 | 0.0645469388 | 0.0007228272 | 0.050785522 | 0.638836609 | 40344.942 |

### 第 1 至 5 冊與直流基準

2026-12-26 · `compact-ml`　[第 5 冊](../參考用/other/MOSFET-compact-model-notes-05.pdf)式（149–164）與[非線性耗盡研究](bsim3-body.md)在第 4 冊 B 之外新增 C。改用平方根耗盡關係，重新積分電流與遷移率所用的平均電荷。保留 B 和固定參數換式的對照。電路檢查限定於獨立的單節點直流算例。

- `python3 -B -W error -m examples.bsim3_compare --body --output /tmp/bsim3-body`。新增 [30 條曲線的統計](figures/bsim3-body/metrics.json)及[圖](figures/bsim3-body/body.png)。12 條反偏曲線的電流正規化 RMSE 中位數由 14.75% 降至 6.45%，低電流由 2.394 降至 0.696 dec。另 12 條基板接地保留曲線的電流指標由 13.01% 升至 18.66%。未更換預設公式。
- [新增 9 項測試](../tests/test_bsim3_body.py)。以 1 μV 中央差分檢查 C 的 9,930 點四端偏導，相對容差 10⁻⁶ 加絕對容差 2 × 10⁻¹¹ S。電阻負載測試每個模型各有 180 組條件、兩種起點，均在 10 步內達到 1 nV 的電壓殘差要求。`python3 -B -W error -m unittest discover` 通過 153 項，`python3 -B -m unittest -v tests.compact_model_browser` 通過 5 項，無失敗或跳過。

2026-12-26 · `compact-ml`　記錄[選式原則](decisions/scientific/SDR-0003-variation.md#緊湊模型的選式原則)，沿用現行直流公式。取汲源電壓 $v=10^{-10}$ V、$\delta=0.025$ V，令 $h=\mathrm{hypot}(v,\delta)$。以 Python 雙精度直接算 $h-\delta$ 得 0，改算 $v(v/(h+\delta))$ 得約 $2\times10^{-19}$ V，與 60 位十進位參考值的相對誤差低於 $10^{-15}$。此例只檢查浮點相消。

2026-12-26 · `compact-ml`　[第 4 冊](../參考用/other/MOSFET-compact-model-notes-04.pdf)式（140–148）和[直流實驗](bsim3-dc.md)接回第 2 冊第 15 頁四項修正。保留第 3 冊全部輸出。新實驗以同組 1,926 個電流點和 298 個輸出電導點重估 A、B。B 的 λ 隨長度反比縮放，另保留兩組共用 λ 的對照，均屬[研究選項](decisions/scientific/SDR-0003-variation.md)。未加入修正後的動態電荷。

- `python3 -B -W error -m examples.bsim3_compare --output /tmp/bsim3-study`。第 3 冊 CSV、JSON 和三張圖與原輸出逐檔相同。新 `dc/curves.csv` 有 22 條曲線共 7,282 列，含固定 B 其餘參數逐一關閉四項修正的結果。另驗證 `--disable clm velocity`。見[逐條誤差](figures/bsim3-dc/metrics.json)、[電流及輸出電導](figures/bsim3-dc/dc_output.png)和[各項影響](figures/bsim3-dc/dc_effects.png)。
- 保留 16 條曲線，含所有 1 μm 曲線。A 到 B 的電流、跨導、輸出電導正規化 RMSE 中位數分別由 30.41%、43.81%、47.22% 降至 13.01%、21.43%、24.16%。8 條輸出曲線在汲壓高於 1.8 V 的電導 RMSE 均降低，中位數由 8.277 降至 2.501 μS。共用 λ 且納入電導的對照為 2.411 μS。示範卡結果無法確定最佳長度縮放律。
- `python3 -B -W error -m unittest discover` 通過 144 項，`python3 -B -m unittest -v tests.compact_model_browser` 通過 5 項，均無失敗或跳過。[新增 10 項](../tests/test_bsim3_dc.py)含第 2 冊 1.597252 μA、16 種開關 × 40 組偏壓的四端電流偏導、源汲交換、共同平移及零汲壓。1 μV 中央差分的相對及絕對容差為 10⁻⁷ 與 10⁻¹⁴ S。另核對 B 於 7,282 點的跨導和輸出電導，容差為 10⁻⁶ 與 2 × 10⁻¹¹ S。

2026-12-26 · `compact-ml`　[第 3 冊](../參考用/other/MOSFET-compact-model-notes-03.pdf)式（121–139）及 [BSIM3v3.3.0 對照](bsim3-comparison.md)從第 2 冊方法 A 比較通道電流、小訊號及內在電荷。第 3 頁圖 1 從等電流推得通道電荷的根號分布和理想 40/60 分配。第 5–7 頁是可重跑的模型試算。使用 ngspice 44.2 內建模型和[示範卡](../examples/bsim3_compare/demo.mod)，手冊和 Berkeley 程式碼用於核對，無量測精度結論。研究選項見 [SDR-0003](decisions/scientific/SDR-0003-variation.md)。

- `python3 -B -W error -m examples.bsim3_compare --output /tmp/bsim3-study`。需 NumPy、SciPy、Matplotlib、CJK 字型和 libngspice。18 條曲線共 59,418 個 1 mV 掃描點，46 組電流與電荷偏導對五點差分的最大偏差除以各組峰值，最大 2.332 × 10⁻⁵，低於 10⁻⁴。匯出 5,958 列 CSV，另標出 173 筆不宜計算汲端分配比的電荷資料。見[誤差](figures/bsim3/metrics.json)及[轉移](figures/bsim3/transfer.png)、[輸出](figures/bsim3/output.png)、[控制實驗](figures/bsim3/controls.png)圖。
- 僅用 5 μm、低汲壓的 109 個電流點擬合，對數 RMSE 為 0.02826 dec。15 條曲線保留驗證，另有兩條控制實驗。長通道在閘壓 1.2 V、汲壓 3.3 V、源與基板接地時，BSIM3 和候選式的電流為 51.374 和 50.591 μA，輸出電導分別為 1.131 μS 和近零。
- `python3 -B -W error -m unittest discover` 通過 134 項，含 [11 項本輪測試](../tests/test_bsim3_compare.py)。另跑 `python3 -B -m unittest -v tests.compact_model_browser` 通過 5 項，均無失敗、錯誤或跳過。未測電路暫態、跨製程精度或神經網路。

2026-12-26 · `compact-ml`　[第二冊互動圖解](../參考用/other/MOSFET-compact-model-interactive.html)可下載後在瀏覽器開啟，[預設工作點畫面](figures/compact-model.png)對應第 11 頁。圖解獨立運作，採方法 A，未接入 GUI、求解器或電路。輸出特性掃汲極電位，轉移特性掃閘極電位。橫軸是端點電位，工作點另標示相對源極的偏壓。CSV 依 10 mV 步長匯出，保留電流正負號，使用 SI 單位。

- 在根目錄執行 `python3 -B -m unittest -v tests.compact_model_browser`，5 項通過，無失敗或跳過。使用 Playwright、Chromium、NumPy 和 SciPy。受管瀏覽器限制 `file://` 導覽，測試以 `set_content` 離線載入單檔，檢查無網路請求或頁面錯誤。
- 對照第 11 頁的電流、導數、電荷及電荷分配，並按第 19 頁的 40 組偏壓核對正根、數值積分、交換源汲及共同平移。電流對積分容差 10⁻¹⁷ A，跨導及輸出電導對中央差分容差 10⁻¹³ S，四端電荷總和絕對值低於 10⁻²⁷ C。另核對 4 條通道分布各 161 點、滑桿、零汲源電壓、窄螢幕及兩種 CSV。未執行 BSIM3 比較。

2026-12-26 · `compact-ml`　[MOSFET 緊湊模型筆記第 2 冊](../參考用/other/MOSFET-compact-model-notes-02.pdf)接續第 1 冊式（48），補上由偏壓取得參考電位、端點電荷與電流的過程，推到四端電荷導數和準靜態電路方程。推導、假設和未決事項見 [SDR-0003](decisions/scientific/SDR-0003-variation.md)。僅更新文件，未改模擬器或訓練程式。

- 第 11–15 頁。主例採方法 A，端點 G、D、S、B 依序為 0.80、0.40、0、0 V，電流 1.486403 μA，跨導 9.20415 μS。只保留耗盡曲率得 1.495635 μA。另以相同長通道參數開啟第 15 頁的直流修正，得到 1.597252 μA，僅驗算代數。
- 第 19 頁。用第 11 頁參數與該頁的 40 組偏壓做雙精度驗算。以 Wright omega 解式（62），另以對數電荷求根對準費米電位積分，與式（67）的最大絕對差約 4.16 × 10⁻²¹ A。直接積分式（76）與式（79）的兩個矩最大絕對差約 3.55 × 10⁻¹⁵。交換源汲、四端同加 0.37 V、電荷總和與電荷導數各列各欄和均通過檢查。
- 依式（119）逐端作中央差分，步長 10⁻⁶ V。長通道電流偏導 160 項、電荷偏導 640 項、第 15 頁修正電流偏導 160 項，最大絕對差依序約 3.16 × 10⁻¹⁵ S、1.99 × 10⁻²³ F、2.41 × 10⁻¹⁵ S。上述 40 組均通過，無失敗或跳過。未做 BSIM3 對照、電路收斂、製程校準或網路訓練。
- 第 20 頁。用方法 B 重算參考組，在零汲源及基板偏壓下，依式（52）（55）（120）逐組重解表面電位。閘壓 0.30 V 時只固定等效厚度的電荷比熱平衡積分低 15.13%，再線性化耗盡電荷後低 16.81%。閘壓 0.80 V 時分別高 4.36% 與 3.72%。只適用此組參數和靜電假設。
- 以 PyMuPDF 逐頁渲染並讀回 21 頁、21 個書籤、連續式號（51）至（120）及 103 個內部連結，以 `pdffonts` 核對字型均已嵌入。可用 `pdfinfo 參考用/other/MOSFET-compact-model-notes-02.pdf` 核對頁數，以 `pdftotext -layout -f 19 -l 20 參考用/other/MOSFET-compact-model-notes-02.pdf -` 讀取驗算條件。

2026-12-24 · `compact-ml`　[MOSFET 緊湊模型筆記第 1 冊](../參考用/other/MOSFET-compact-model-notes-01.pdf)整理長通道假設、電荷分布及端點分配。已逐頁渲染，核對 15 頁書籤、50 個連續式號及 81 個內部連結。以下是研究算例，尚無正式 BSIM3 或量測對照。

- 第 10–11 頁。對均勻、平方根與三角形分布依式（38）積分，汲極電荷比例分別為 1/2、2/5、1/3。兩端相同時，式（36）給出均勻分布。
- 第 12 頁。以源端正規化電荷 0.001、熱電壓 25.9 mV 解式（42），10 mV 時汲端正根約為 0.000679920。依式（43–44）得到 32.02% 與 10.81 pA。以中心差分核對式（49）的固定參考電位輸出電導，0、10、50、100 mV 四點相對誤差均低於 10⁻⁷（步幅 10⁻⁷ V）。
- 第 13 頁。以頁內參數重算舊稿式（45–47），閘、汲極為 1.8 V 且源、基板接地時為 733.82 μA。固定閘極 1.2 V、基板接地，交換汲源 0.4 V 與 0 V 後得到 +286.12 與 −622.70 μA，顯示正向式直接延伸到負偏壓的限制。

2026-12-24 · `compact-ml`　[SDR-0003](decisions/scientific/SDR-0003-variation.md) 已確認可理解性、BSIM3 對照與電路及研究用途。尚未實作模型、執行 BSIM3 比較或訓練網路。執行 `git ls-tree -r --name-only c24481c -- 參考用/other` 可核對討論稿和 pyEDA 的 `Circuit/BSIM3v3.py`。兩者均為參考資料，正式比較用的模型卡及執行環境待選。

## 二維繪圖與靜電算例的收尾驗證

2026-12-23　在 `work@da9525c` 核對從 `69ff7e5` 接續的繪圖、網格匯出、平板與鏡像法算例。收尾僅整理文件。正式 GUI、M2 與 M3 進度不變。[窄間隙](decisions/technical/TDR-0003-mesh.md#窄間隙備忘)維持暫緩。

| 在倉庫根目錄執行 | 本次結果 |
| --- | --- |
| `python3 -B -W error -m unittest discover` | 123 項通過 |
| `python3 -B -m unittest tests.region_domain_browser` | 117 項中首次 109 項通過。7 項載入頁面、1 項點選「邊界條件」超過 3 秒。單獨重跑這 8 項全數通過 |
| `python3 -B -m unittest tests.function_editor_browser` | 5 項通過 |
| `python3 -B -W error -m unittest -v tests.image_lab_browser` | 10 項中首次 9 項通過。橘點位置測試等候頁面就緒超過 15 秒。單獨重跑整套 10 項全數通過 |
| `python3 -B -m tests.gui_browser` | 正式一維 Poisson 操作流程通過 |

四套 unittest 共 255 項。首次執行時兩套二維瀏覽器測試有重疊，合計 9 項逾時。分開複驗後，255 項均有通過紀錄，無未解決的失敗、錯誤或跳過。未修改逾時設定。正式 GUI 操作另計。瀏覽器僅驗 Chromium，未測實體手機。

數值複核沿用[雙層平板](#雙層平板的二維驗證)和[圓周比較](#固定網格的圓周比較)的參數。`python3 -B -W error -m examples.parallel_plate` 在 +20 μC/m² 得介面電位 0.856037 V，最大電位誤差 4.88 × 10⁻¹⁵ V。`python3 -B -W error -m examples.image_plane --circle` 的四對結果與下表相符。`python3 -B -W error -m examples.poisson_1d` 的三路正弦解末次收斂階均為 2.002087。

## 固定網格的圓周比較

2026-12-23　從 `work@4855665` 接手。`664bd6a` 在 [Python 算例](../examples/image_plane.py)和[單檔實驗室](../prototypes/Device-Lab-image-lab.html)加入[圓周交點對照](decisions/scientific/SDR-0005-rectangular-poisson.md#圓周交點對照)。同一對解共用所有頂點、自由度和外框，僅修正跨圓周格邊的電極距離。[二維加密的三種依據](decisions/technical/TDR-0003-mesh.md#二維加密的三種依據)列為研究方向。正式網格、CAD、四元樹與 GPU 均未變動。

執行 `python3 -B -W error -m examples.image_plane --circle`，或依[操作步驟](../README.md#在瀏覽器親手做實驗)另跑「圓周比較」。[畫面](figures/circle-comparison.png)中橘點標出套用電極電位的位置。8 × 4 μm，三側解析電位，底邊接地，V₀ = 1 V、εᵣ = 3.9。基準 C′ = 197.491657 pF/m，Eᵧ(0, 0.25 μm) = −1.94184368 V/μm。每欄為**階梯 → 交點**，百分比以（數值解 − 解析值）／解析值計算。

| 格距 (nm) | 圓外最大電位誤差 (mV) | 每米電容偏差 (%) | 間隙場偏差 (%) |
| ---: | ---: | ---: | ---: |
| 250 | 154.4724 → 6.3476 | −8.8464 → −0.2793 | +2.9949 → +2.9949 |
| 125 | 114.1011 → 2.2323 | −6.0273 → −0.0718 | −3.9054 → +0.7326 |
| 62.5 | 81.1241 → 0.7604 | −4.6624 → −0.0201 | −5.3794 → +0.1679 |
| 31.25 | 48.8315 → 0.2503 | −2.2703 → −0.0055 | −3.5890 → +0.0385 |

62.5 nm 時，交點解的最大電位誤差約為階梯解的 1/107。250 nm 時，中心差分取用兩個固定電位，兩解的間隙場同為 −2 V/μm。這組圓心與格線對齊，尚未測偏移圓心或一般曲面。

- `python3 -B -W error -m unittest discover` 通過 123 項。含[局部方程、矩形高斯面、基準保持及命令列](../tests/test_image_plane.py)。四對圓柱解最大電荷不平衡 6.10 × 10⁻²³ C/m，最大自由列殘差 3.11 × 10⁻²⁵ C/m 以內。獨立審查另解直線與圓的二次式重算通量，與反應電荷最大差小於 1.77 × 10⁻²³ C/m。審查後 `bec2dfd` 移除不使用的線電荷求解，計數確認 `--circle` 只呼叫 8 次 `spsolve`。
- `python3 -B -W error -m unittest -v tests.image_lab_browser` 通過 10 項。[離線 Chromium](../tests/image_lab_browser.py)核對原 28 次求解和 4 個交點解。對 Python 全域基準，逐格電位與圓外最大電位誤差的差值各在 10⁻⁹ V 內，間隙場在 10⁻⁸ V/μm 內，電荷在 10⁻⁶ pC/m 內。另查橘點位置、第二次求解中止時保留前一筆、成對匯出、切換與回看、共用色階、360 px 寬度。另在 5 V、εᵣ = 20 試遍 8 種格距，通過電荷收支與殘差檢查。
- 上述 133 項零失敗、錯誤或跳過。另以 `python3 -B -W error -m examples.image_plane --report image-plane.html` 與 `python3 -B -m tests.image_plane_browser image-plane.html` 重建並驗證舊報告的 28 次求解、圖表及四種視窗寬度。審查修正前後重建的報告逐位元組一致。未重跑未修改的 CAD 與函數編輯器瀏覽器套件，未驗實體手機或其他瀏覽器。

## 單檔靜電實驗室

2026-12-23　從 `work@adeeb6b` 接手。`443b421` 新增[離線 HTML](../prototypes/Device-Lab-image-lab.html)和[瀏覽器測試](../tests/image_lab_browser.py)。瀏覽器使用[對稱半域與迭代求解](decisions/scientific/SDR-0005-rectangular-poisson.md#瀏覽器半域對照)，不載入預先求解的資料。原有 Python 基準與 CAD 均保持原樣。見[操作說明](../README.md#在瀏覽器親手做實驗)、[實際畫面](figures/image-lab.png)與[操作流程的取捨](decisions/technical/TDR-0005-gui.md#單檔靜電實驗室)。

- 在根目錄執行 `python3 -B -W error -m unittest -v tests.image_lab_browser`，使用離線 Chromium、Playwright、NumPy 和 SciPy。逐一核對[原始 28 次求解](#鏡像法的兩組對照)。半域全體頂點電位與圓外最大電位誤差各在 10⁻⁹ V 內，間隙場差在 10⁻⁸ V/μm 內，電荷差在 10⁻⁶ pC/m 內。10R 圓柱的解析邊界和接地結果分別為 193.20493 與 198.92230 pF/m。
- 另驗 13R、電壓與介電常數縮放、源點奇異提示、讀取格點、手動與整組求解、停止、回看、CSV、輸入保護與窄畫面。原先 50 nm 格距時，(0.45, 1.85) μm 在圓周上卻算得 0.982736 V，改用整數格數判圓並補測，恢復 1 V。獨立審查後補驗取消第一筆與更正輸入時的提示狀態。
- 本輪執行上述 7 項、`python3 -B -W error -m unittest discover` 120 項及 `python3 -B -m unittest tests.function_editor_browser` 5 項，共 132 項通過，零失敗、錯誤或跳過。另驗 `python3 -B -m tests.gui_browser` 和 `python3 -B -m tests.image_plane_browser /workspace/Device-Lab-image-plane.html`。未重跑未修改的 CAD 瀏覽器套件，未驗實體手機或其他瀏覽器。

## 鏡像法的兩組對照

2026-12-23　從 `work@9955a32` 接手。`eda1a39` 在[平板](../examples/parallel_plate.py)和[鏡像法](../examples/image_plane.py)兩個 CPU 算例間共用[矩形 Box 組裝](../examples/_box.py)。`73e1747` 補強報告。新算例自行建網，限定[均勻介質與平移對稱剖面](decisions/scientific/SDR-0005-rectangular-poisson.md#鏡像法與有限畫布)。未變更 CAD 匯入契約、正式 GUI、M2 或 M3。

在根目錄執行下列指令。見[操作](../README.md#用鏡像法檢查畫布大小)與[實際畫面](figures/image-plane.png)。線電荷 λ = 197.491657 pC/m，另以圓柱 1 V 驗證每米電容，解析值 197.491657 pF/m。兩者在間隙中央的解析場均為 −1.94184368 V/μm。

```sh
python3 -B -W error -m unittest -v tests.test_image_plane tests.test_parallel_plate
python3 -B -W error -m examples.image_plane --report image-plane.html
python3 -B -m tests.image_plane_browser image-plane.html
```

**固定 8 × 4 μm，三側套用解析電位，底部接地。** 電位誤差取圓周及圓外的最大絕對值。

| 格距 (nm) | 線電荷誤差 (mV) | 圓柱誤差 (mV) | 線電荷 Eᵧ (V/μm) | 圓柱 Eᵧ (V/μm) | 圓柱電容偏差 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 22.2123 | 154.4724 | −2.044425 | −2.000000 | −8.8464% |
| 125 | 5.0981 | 114.1011 | −1.964025 | −1.866006 | −6.0273% |
| 62.5 | 1.0965 | 81.1241 | −1.947050 | −1.837384 | −4.6624% |
| 31.25 | 0.2657 | 48.8315 | −1.943129 | −1.872151 | −2.2703% |

圓柱的局部場誤差從 125 nm 到 62.5 nm 增大。獨立五點差分得到同一結果。診斷時保持相同自由格點，將階梯邊緣的 1 V 改為該格點的解析電位，兩組 Eᵧ 變成 −1.957707、−1.945932 V/μm。這是檢查幾何近似影響的輔助試算，原始圓柱仍採等電位。

**固定 6 × 3 μm 觀察窗內的 31.25 nm 格距，擴大求解域。** L 為半寬和高度，R = 0.75 μm。每個尺寸都在完全相同的網格計算接地與解析邊界兩組。外框影響以接地解減解析邊界解，除以無界解析值。

| L | 接地 C′ (pF/m) | 解析邊界 C′ (pF/m) | 接地電容總偏差 | 電容外框影響 | 線電荷 Eᵧ 外框影響 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5R | 220.21572 | 192.96599 | +11.5063% | +13.7979% | −5.774714% |
| 10R | 198.92230 | 193.20493 | +0.7244% | +2.8950% | −1.435545% |
| 20R | 194.63229 | 193.25607 | −1.4478% | +0.6969% | −0.358519% |
| 50R | 193.48810 | 193.27011 | −2.0272% | +0.1104% | −0.057358% |
| 100R | 193.32643 | 193.27200 | −2.1091% | +0.0276% | −0.014340% |

10R 時解析邊界下的電容偏差 −2.1706% 與接地影響 +2.8950% 部分抵消。20R 是這五組中第一個外框影響低於 1% 的尺寸。更換幾何、介質、觀測量或容差需重新檢查。28 次求解的最大電荷不平衡 7.42 × 10⁻²³ C/m，最大自由列殘差 6.20 × 10⁻²⁵ C/m。

- [單元測試](../tests/test_image_plane.py) 9 項涵蓋源點通量、反應電荷、邊界、近場格距和取樣、報告與錯誤處理。獨立審查以 Kronecker 組裝重算 28 組，電荷與 Eᵧ 最大差各為 4.47 × 10⁻¹¹ pC/m、3.50 × 10⁻¹³ V/μm。審查後修正不完整報告和偏差分解文字。
- [Chromium 驗收](../tests/image_plane_browser.py)在 320、390、768、1280 px 檢查電位圖、圓周位置、滑桿、兩種模型及邊界、表格與偏差，無外部請求。未測實體手機。
- `python3 -B -W error -m unittest discover` 120 項，`python3 -B -m unittest tests.region_domain_browser` 117 項，`python3 -B -m unittest tests.function_editor_browser` 5 項，共 242 項通過，零失敗、錯誤或跳過。另跑 `python3 -B -m tests.gui_browser`、`python3 -B -W error -m examples.poisson_1d` 和 `python3 -B -W error -m examples.parallel_plate` 均通過。三路正弦收斂階均為 2.002087，雙層平板介面電位 0.856037 V。

## 雙層平板的二維驗證

2026-12-23　從 `work@026dfe4` 接手。`dabcc2d` 的[獨立 CPU 算例](../examples/parallel_plate.py)讀取[二維原型](../prototypes/Device-Lab-regions.html)實際匯出的[矩形網格](../examples/parallel_plate.json)。[操作與重跑指令](../README.md#用雙層介電質平板驗證二維網格)可產生離線互動報告，見[實際畫面](figures/parallel-plate.png)。使用 [Box 法與解析解](decisions/scientific/SDR-0005-rectangular-poisson.md#雙層平板的介面電荷)驗證平板限定條件，未變更正式 M2、M3 或二維繪圖工具。

在 3 × 2 μm 畫布，以 y = 0 分出下層 SiO₂、上層 Si₃N₄，各厚 1 μm。下方 0 V、上方 1 V，法向 +y。執行 `python3 -B -W error -m examples.parallel_plate --report plate.html`，24 × 16 格共 425 頂點。表中 E 取介面兩側法向邊，誤差為所有頂點中的最大絕對差。

| σₛ（μC/m²） | 介面電位（V） | 下層 E（V/μm） | 上層 E（V/μm） | 電位誤差（V） |
| ---: | ---: | ---: | ---: | ---: |
| −20 | 0.459753 | −0.459753 | −0.540247 | 3.55 × 10⁻¹⁵ |
| 0 | 0.657895 | −0.657895 | −0.342105 | 4.11 × 10⁻¹⁵ |
| +20 | 0.856037 | −0.856037 | −0.143963 | 4.88 × 10⁻¹⁵ |

+20 μC/m² 時，最大法向場誤差 1.34 × 10⁻⁸ V/m，最大切向場 7.99 × 10⁻⁹ V/m，D₂ − D₁ 的最大誤差 3.83 × 10⁻¹⁹ C/m²。兩電極與介面電荷合計的絕對值 1.31 × 10⁻²⁴ C/m，最大內點殘差 1.03 × 10⁻²⁵ C/m。此算例預期分段線性，未驗證一般二維收斂階。

- `python3 -B -W error -m unittest -v tests.test_parallel_plate` 的 [8 項檢查](../tests/test_parallel_plate.py)涵蓋帶符號面電荷、雙軸耦合、端點半權重、無面電荷的 5 nm 薄層、非均勻格、旋轉與反向畫線、錯誤網格或單位及報告輸出。獨立審查發現薄層兩極同為 10 V 時產生 1.21 × 10⁻⁵ V/m 假電場，改以相對電位求解後為零。另修正布林端點驗證及旋轉後的報告格數。
- `python3 -B -m unittest -v tests.region_domain_browser -k test_plate_` 從畫線、填色、設電極與面電荷到匯出，核對整份 JSON、電荷與改變格距後的介面電位。另用 Chromium 驗證離線報告的三組切換、頂點讀值與電荷收支，320 至 1400 px 共 10 個視窗寬度無水平溢出。
- 完整執行 `python3 -B -m unittest -v tests.region_domain_browser` 和[其餘四條驗證指令](#一維函數編輯器原型)。二維瀏覽器 117 項、單元測試 111 項（含新增 8 項）、一維 v4 的 5 項共 233 項通過，無失敗、錯誤或跳過。正式 GUI 通過，正弦範例三路收斂階均為 2.002087。

## 二維區域拖曳碰撞修正

2026-12-23　從 `work@b30a09e` 接手。[二維原型](../prototypes/Device-Lab-regions.html)與[測試](../tests/region_domain_browser.py)基準 `dad5101`。原先碰撞時套用拖曳前的快照，導致材料和跟隨源項一起跳回。改為檢查路徑，限制實際位移，仍可沿邊滑動。見[操作](../README.md#比較材料移動前後的源項)及[技術選擇](decisions/technical/TDR-0005-gui.md#拖曳時的區域接觸)。

以 `python3 -B -m unittest -v tests.region_domain_browser -k test_contact_` 重跑 7 項新增案例。

- 兩個半徑 2 μm 的圓，圓心 (4, 4)、(9, 4) μm。向右拖第一個到 (8, 4) 時，圓心與跟隨高斯中心都停在 (5, 4)，相對強度為 1。接著向上滑至 y = 5 μm，圓心距離仍為 4 μm，允差 10⁻¹⁰ μm。反向拖動、取消、完全受阻時保留重做、一次復原及跟隨的 x 下限都有檢查。
- 一次滑鼠事件把 1 μm 寬的實心矩形拖越 x = 4.003–4.008 μm 的直立薄層，左緣停在 3.003 μm，仍可上下移動。兩個 2 × 3 μm 的 CAD 填色矩形貼齊、滑動、分離後面積各為 6 μm²，0.7 V 標記隨原邊移動。手繪另外核對最後可用的取樣欄與整張區域編號圖。
- 獨立審查重現三種情況並修正。沿弧滑動跨過 45° 時維持原接觸方向。從覆畫形成的切口移出時，另一編號的阻擋線仍有效。x 起點為 100000 μm 時，接觸容差考慮浮點捨入，兩個相切的圓可再次拖開。
- 額外在 Chromium 模擬 390 px 寬的觸控拖曳，範例 A 停在 x = 5 μm。另在 64 倍下將 0.01 × 0.02 μm 的 A 拖向 x = 6.003–6.008 μm、長 8 μm 的 C。縮回全圖後建網，兩區面積分別為 0.0002、0.04 μm²，絕對誤差均小於 10⁻¹² μm²。未測實體觸控裝置。

重跑 `python3 -B -m unittest -v tests.region_domain_browser` 和[一維驗證四條指令](#一維函數編輯器原型)。二維 116 項、正式版 103 項、一維 v4 的 5 項共 224 項通過，無失敗、錯誤或跳過。正式 GUI 通過，正弦範例解析偏導、DenseAD、SparseAD 收斂階均為 2.002087。

## 二維畫布縮放與平移

2026-12-23　從 `work@0259763` 接手。[二維原型](../prototypes/Device-Lab-regions.html)和[瀏覽器測試](../tests/region_domain_browser.py)基準 `c701530`。可在 CAD 兩次點選間縮放、平移，將範例集中到同一選單。見[手勢與 5 nm 操作](../README.md#放大畫布描繪細節)、[128 倍畫面](figures/canvas-zoom.png)和[技術選擇](decisions/technical/TDR-0005-gui.md#縮放與平移視野)。

以 `python3 -B -m unittest -v tests.region_domain_browser -k test_zoom_` 重跑新增 14 項測試。

- 在 12 × 8 μm 畫布以 64 倍畫矩形和填色。參考寬 0.09375 μm，厚 0.005 μm，預期面積 0.00046875 μm²，允差 0.000015 μm²。上邊指定 1.2 V，y = 4.008 μm，允差 0.00011 μm。縮回全圖，匯出的網格 JSON 內容相同。擦除下邊會撤回填色，上邊條件仍在。
- 滾輪保持指向座標，空白鍵拖曳與中鍵平移不增加筆跡，切換全圖不清空重做。測過負座標、自訂範圍、雙指手勢中途保留 CAD 起點，以及底圖、候選線、CAD 線和網格的對齊。以 1800 × 1200 px 的合成圖確認 32 倍下可分辨單像素黑線，自動提取仍用 900 px 寬的分析圖。
- 獨立審查後重現並修正三項問題。拖曳 5 nm 材料時維持幾何預覽。點過縮放按鈕後按空白鍵平移，不再重複觸發按鈕。在 0.001 μm 寬的畫布放大 256 倍，矩形寬度 3.90625 × 10⁻⁷ μm 不再捨入為零，允差 2 × 10⁻⁹ μm。此例只檢查座標運算。
- 另用 Chromium 在 320–1360 px 共 15 種視窗寬度，放大至 256 倍切換繪圖工具，未見水平溢出。在圖 12.21 的 3:1 畫布固定同一個整數螢幕像素，連續滾輪放大八次至 256 倍。該位置的反投影座標在各倍率相同，點選後讀值的最大軸向捨入差為 1.08 × 10⁻⁷ μm 以內。5 nm 範例在全圖、128 倍平移後、再回全圖匯出的三份 JSON 逐位元組相同。雙指操作為 Chromium 觸控模擬，尚未測實體觸控裝置和實測顯微剖面。

完整重跑 `python3 -B -m unittest -v tests.region_domain_browser` 和[一維驗證四條指令](#一維函數編輯器原型)。二維 109 項、正式版 103 項、一維 v4 的 5 項共 217 項通過，無失敗、錯誤或跳過。正式 GUI 通過。正弦範例的解析偏導、DenseAD、SparseAD 收斂階均為 2.002087。

## 剖面影像與自訂畫布

2026-12-23　由 `work@060d64f` 接手。[二維原型](../prototypes/Device-Lab-regions.html)可[設定畫布與擦除 CAD 邊](../README.md#自訂畫布與擦除-cad)，也能[從剖面影像提取線段](../README.md#從剖面影像提取界線)。見[技術選擇及限制](decisions/technical/TDR-0005-gui.md#剖面提取與畫布範圍)、[3:1 畫布](figures/section-domain.png)和[合成影像提取預覽](figures/section-trace.png)。

以 `python3 -B -m unittest -v tests.region_domain_browser -k test_section_` 重跑 [16 項新增測試](../tests/region_domain_browser.py)。瀏覽器直接載入 HTML，讀取影像期間也檢查沒有外部請求。

- 在 x = 0–6、y = −2–0 μm 上沿 y = −1 μm 畫線，填滿上半後面積 6 μm²。0 V 條件落在 y = −1 的格線，復原能回到舊畫布。另測縱向畫布、負 x、取樣建網、無效範圍及切換歷史。發現兩軸全負時，關閉加密會嘗試讀取空源項，已改以該軸下界限制加密區間。
- 獨立審查重現擦除孔洞一邊時外圈材料由 52 擴至 60 μm²。現會核對扣除孔洞後的面積，撤回受影響的填色，復原後仍為 52 μm²。另修正小數相加超過外框的捨入、不同尺度的端點吸附與數值顯示，以及大座標上緣的取樣。
- 用合成 PNG 檢查矩形提取、補接 T 形邊界、雜訊分層、模糊低反差、底圖透明疊合、空白與損壞檔、同批轉入去重、手動擦除與復原。6 × 2 μm 的三層圖中段面積 4.5 μm²，允差 0.18 μm²。T 形案例上方兩塊分開，左上面積 16 μm²，允差 0.5 μm²。這些容差只用於合成樣本。

額外核對未納入套件。以 Chromium 將 1800 × 1200 px 白底深色矩形（左上 300、300，寬 1200、高 600 px）分別編成 PNG、JPEG、WebP，後兩者品質 0.88。畫布 12 × 8 μm，使用預設提取參數、h = 0.5 μm、m = 1，三者填色建網後面積依序為 31.8612、31.8604、31.7572 μm²，參考值 32 μm²。另一張含雜訊的合成截面有 78 段候選線，將 m 降至 1 後得到 92 × 85 格。尚未用實際顯微照片驗證，未測實體手機。

另以 Python `Random(42)` 產生 60 張畫布。下界取 −20000 至 20000 的整數、寬高取 1001 至 10000 的整數，各除以 1000 換成 μm。矩形左下在畫布寬的 1/4、高的 1/3，寬為畫布一半、高為 1/3。取 h = 0.35 μm、m = 3，分別關閉加密及在畫布中心放 σ = 0.125 μm 的單位高斯、以矩形左邊為 x 下限。120 張網格皆保留四端的座標，對畫布面積 1/6 的最大絕對差約 3.28 × 10⁻¹² μm²。

在 `f2128e6` 的[原型與測試](../tests/region_domain_browser.py)執行 `python3 -B -m unittest -v tests.region_domain_browser` 以及[一維驗證四條指令](#一維函數編輯器原型)。二維 95 項、正式版 103 項、一維 v4 的 5 項共 203 項通過，無失敗、錯誤或跳過。正式 GUI 通過，正弦範例解析偏導、DenseAD、SparseAD 收斂階均為 2.002087。另測 320 至 1360 px 的 15 種視窗寬度，未發現水平溢出。將合成矩形的一條提取線擦除、吸附兩端補回、重新填色後，1.25 V 的指定電位可對應到補線所在的格線。

## CAD 點選與邊界條件

2026-12-23　從 `work@a34b577` 接手，`b5c67af` 在[二維原型](../prototypes/Device-Lab-regions.html)加入[點選建圖與邊界標記](decisions/technical/TDR-0005-gui.md#cad-邊界與填色)、油漆桶按面填色和[依源項加密](decisions/technical/TDR-0003-mesh.md#幾何填色與源項加密)。見[操作](../README.md#沿著邊指定條件)與[實際截面](figures/cad-boundaries.png)。尚未把電位和面電荷組裝進二維方程。

執行 `python3 -B -m unittest -v tests.region_domain_browser -k test_cad_` 可重跑 [19 項 CAD 測試](../tests/region_domain_browser.py)。先確認舊版缺少點選與填色建網，再核對下列案例。

- 填色矩形改成 x = 6–11、y = 4.003–4.008 μm，面積保持 0.025 μm²，與手算值差小於 10⁻⁷ μm²。直接點放大圖也能填入主畫布取樣不到的 5 nm 薄層。交叉分隔線可分出 15 和 27 μm²。圓環半徑 1、3 μm，以 0.05 μm 最大間距建網，面積與 8π μm² 相差不超過 0.12 μm²。
- 高斯中心 x = 3.7、σ = 0.1 μm，保留 x = 3.6 μm 下限。中心右側格距 ≤ 0.025000001 μm，關閉熱圖前後匯出相同。只選 C 而引用 A 的空域不再引入多餘的格線。
- 上邊 0 V、左邊 −0.00015 C/m² 對應正確的格線、端點與單位。獨立審查後補驗條件隨圖形平移、重疊拒絕、圓角邊的索引、圓周交點的浮點誤差及數值建線。另重現填色矩形碰牆後跳回原位，重合處保留圖形邊的身分，修正後面積仍為 12 μm²。

執行 `python3 -B -m unittest -v tests.region_domain_browser` 及[一維驗證四條指令](#一維函數編輯器原型)。二維 79 項、正式版 103 項、一維 v4 的 5 項共 187 項通過，無失敗、錯誤或跳過。正式 GUI 通過，正弦例的解析偏導、DenseAD、SparseAD 收斂階皆為 2.002087。觸控只在 Chromium 模擬。

額外檢查未納入套件。以 (6, 4) μm 為圓心、半徑 3 μm，取 θ = kπ/1000（k = 0…999）產生直徑端點，座標捨入至 0.01 μm 再吸附。每次均分出兩個內部面，h = 0.5 μm、m = 5 皆可建網。兩面折線面積和與 9π μm² 的最大絕對差約 0.003125 μm²，此值未計格心分類誤差。另查 320 至 1360 px 的 15 種視窗寬度，10 種工具和邊界面板均無水平溢出。

## 二維實心材料網格

2026-12-23　由 `work@9e0d074` 接手，`4abd5b3` 在[二維原型](../prototypes/Device-Lab-regions.html)新增矩形網格、按區間放大、格心取樣與 JSON 匯出。見[操作範例](../README.md#檢查-5-nm-氧化層)、[實際截圖](figures/interface-mesh.png)與[演算法及限制](decisions/technical/TDR-0003-mesh.md#實心圖形與二維網格預覽)。只驗證幾何，未變更正式求解器。

以 `python3 -B -m unittest -v tests.region_domain_browser -k test_mesh_` 重跑 [15 項網格測試](../tests/region_domain_browser.py)。先重現 5 nm 層落在畫布兩排取樣之間時無法套用，改為保留尺寸。對 h = 1 μm、m = 2 和 h = 0.3 μm、m = 5，逐格核對 4.003 至 4.008 μm 內編號都是 C，格高與預期 2.5 或 1 nm 的差不超過 10⁻¹² μm。各區面積對[手算值](decisions/technical/TDR-0003-mesh.md#實心圖形與二維網格預覽)的絕對誤差小於 10⁻¹⁰ μm²。另驗直立薄層、同色區域、曲邊、超限、空白與匯出座標順序。

獨立審查重現三項問題。網格面板收起使拖曳中的畫布上移 179 px，移動遭拒後匯出持續停用，同區未取樣的薄層可能在貼牆後被另一區蓋住。已修正，測試確認拖曳不再改變畫布位置，取消時恢復網格，兩片材料平移後保持間距 8.003 μm、總面積 1.04 μm²。另修正微小圓形的判斷容差與貼牆後復原源項的捨入誤差。

完整執行 `python3 -B -m unittest -v tests.region_domain_browser` 及[一維驗證四條指令](#一維函數編輯器原型)。二維 60 項、正式版 103 項、一維 v4 的 5 項共 168 項通過，無失敗、錯誤或跳過。正式 GUI 檢查通過，Poisson 正弦範例解析、DenseAD、SparseAD 的收斂階皆為 2.002087。Chromium 直接載入 HTML 並模擬觸控，未驗實體手機。

額外檢查未納入測試套件。圖形參數與網格面板同時展開，10 種工具在 15 種視窗寬度（320 至 1360 px）無水平溢出。以 Python 隨機種子 42 產生 40 組各六個矩形，分別用整數 nm 切分覆畫面積作參考，對照 (h, m) = (1, 1)、(0.5, 3)、(0.22, 5)，h 單位 μm。120 張網格共 331,334 格，矩形邊界均保留，含空白各區面積最大絕對差約 1.54 × 10⁻¹² μm²。

## 圖形尺寸與貼邊操作

2026-12-23　從 `work@35a793f` 接手。[二維原型](../prototypes/Device-Lab-regions.html)在 `cffc450` 支援碰牆滑動、靠邊吸附與油漆桶貼邊填色。`7683afb` 新增五種圖形的數值建立與修改，封閉圖形可選實心。見[截面示例](figures/precision-geometry.png)、[操作設定](decisions/technical/TDR-0005-gui.md#圖形參數與畫布邊緣)與[求解域說明](decisions/scientific/SDR-0005-rectangular-poisson.md#畫布與求解域)。

以 `python3 -B -m unittest -v tests.region_domain_browser` 跑 Chromium。加上 `-k test_wall_` 可單跑貼邊的 5 項，`-k precise_` 驗證尺寸與薄層共 5 項。間距約 16.7 nm 的預覽對 5 nm 薄層會提示可能失真，沒有取樣點則拒絕套用。

獨立審查發現的 5 個問題先以 `-k reedit_` 重現，再於 `0077bc5` 修正並重跑通過。涵蓋貼牆後改位置被裁短、貼邊座標超界、分隔線移動造成填色換邊、輪廓加粗蓋住填色起點，以及縮小圖形後缺少同區重疊筆跡。

二維 46 項全數通過。重跑[一維驗證四條指令](#一維函數編輯器原型)，正式版 103 項與 v4 的 5 項均通過，共 154 項，無失敗、錯誤或跳過。正式 GUI 檢查通過，Poisson 正弦範例的解析、DenseAD、SparseAD 收斂階皆為 2.002087。另在圖形參數展開時檢查 10 種工具 × 13 種視窗寬度（320 至 1360 px），均無水平溢出。瀏覽器測試直接載入原型 HTML，觸控以 Chromium 模擬，尚未驗實體手機。

## 二維材料平移

2026-12-23　從 `work@0d561b7` 接手，依[設計](superpowers/specs/2026-12-23-region-motion-design.md)與[計畫](superpowers/plans/2026-12-23-region-motion.md)擴充[二維原型](../prototypes/Device-Lab-regions.html)。`5cb1ba2` 支援拖曳整區、即時預覽、越界與重疊保護。`fb4d09e` 加入「固定位置」與「跟隨區域」。[對照圖](figures/region-motion.png)取自兩次實際操作，見[座標與取值約定](decisions/scientific/SDR-0008-function-domains.md#整區平移的取樣基準)。

審查前分別以 `python3 -B -m unittest -v tests.region_domain_browser -k move_fixed` 和 `-k move_follow` 驗證。兩組各 4 項均在實作前失敗，實作後通過。涵蓋同色區分、孔洞、分離筆跡、觸控方向、預覽取消、參數修改與復原、切換引用、x 閉端點和畫布外中心。

獨立審查發現按下時就切換畫筆區域，會使放棄拖曳後的下一筆畫進同色的另一區。以 `-k aborted_drag` 重現 Esc 取消、重疊、越界、原地點按四種情形。`3cd6565` 改為移動成功才切換。重跑 `python3 -B -m unittest -v tests.region_domain_browser` 共 31 項及[一維驗證四條指令](#一維函數編輯器原型)，正式版 103 項、v4 的 5 項、GUI 操作及正弦收斂範例皆通過。無失敗、錯誤或跳過。

另以 Chromium 測試 10 種工具在 13 種視窗寬度（320 到 1360 px）均無水平溢出，未驗實體手機。在初始 A 上各自平移 (−0.3, 1)、(0.4, −1.1)、(0.1, 1.9)、(−1.9, 1.9) μm，兩種座標模式各跑不限 x 與初始 x ≥ 5 μm。以 0.1 μm 間距核對 121 × 81 × 4 × 2 × 2 共 156,816 個取樣點。和整數判斷圓內外及直接代入高斯式比較，未作用判定全部一致，最大相對誤差小於 10⁻¹²。這兩組額外檢查未納入自動測試。

## 二維繪圖工具

2026-12-23　從 `work@0f8eff2` 接手，在 `c2f7b94` 擴充[二維單檔原型](../prototypes/Device-Lab-regions.html)和[瀏覽器測試](../tests/region_domain_browser.py)。A–F 各區可指定材料並獨立引用。新增直線、曲線、矩形、圓角矩形、圓形、油漆桶、可調線寬、清空及對應的復原與重做。材料和繪製語義見 [TDR-0005](decisions/technical/TDR-0005-gui.md#二維繪圖工具與材料色票)。

獨立審查後以兩個失敗測試重現問題，在 `bba3aed` 修正。瀏覽器可能把畫布外的點按送給畫布，現在先檢查起點座標，避免油漆桶誤填另一側或清除重做紀錄。區域標籤依可用空間顯示，使用油漆桶時隱藏取樣標記，讓小圓內部保持可見。

執行 `python3 -B -m unittest -v tests.region_domain_browser` 共 22 項通過。涵蓋圖形預覽與取消、反向拖曳、內孔、缺口防漏、色票及復原、曲線預覽復原、線寬獨立調整、320 與 390 px 觸控模擬。重跑[一維驗證四條指令](#一維函數編輯器原型)，正式版 103 項、v4 的 5 項、GUI 操作及收斂範例皆通過。無失敗、錯誤或跳過。未驗實體手機。

額外在 Chromium 核對 9 種工具 × 8 種視窗寬度（320 至 1360 px）無水平溢出。以 0.05 μm 線寬及 25 組拖曳終點畫圓，填滿後圓心均屬於指定區域，外側取樣保持空白。[示意截圖](figures/region-tools.png)由滑鼠操作繪製，僅為幾何示例。畫布沿用 721 × 481 的取樣點，尚無解析幾何、儲存或物理求解。

## 手繪區域作為函數定義域

2026-12-23　依[設計](superpowers/specs/2026-12-23-region-domain-design.md)與[計畫](superpowers/plans/2026-12-23-region-domain.md)完成[獨立範例](../prototypes/Device-Lab-regions.html)及[測試](../tests/region_domain_browser.py)，基準 `ecab1ef`。區域編號和顏色分開，畫布用 721 × 481 個取樣點表示 12 × 8 μm，指標座標取至 0.01 μm。手繪與擦除會更新所選作用範圍。筆刷直徑為 1 μm，可復原最近 24 筆繪製。重整即重設。

用 `python3 -B -m unittest -v tests.region_domain_browser` 跑 Chromium，先確認缺頁時原 6 項失敗。另重現並修正窄面板公式溢出、點選 x = 5 μm 時浮點誤差排除閉端點的問題。審查前 8 項全數通過，含[同色區分與高斯值](decisions/scientific/SDR-0008-function-domains.md#手繪區域與公式條件)、孔洞、復原、重做、零值、條件交集、連續畫筆、參數與 390 px 觸控模擬。直接載入 HTML 內容，沒有外部請求。另重跑下節四條指令，結果不變。

獨立審查 `f2f710f` 後，`441e7cf` 修正兩個有失敗測試可重現的問題。筆跡移出畫布再移入時，沿實際路徑裁切以免在邊緣留下多餘材料。方向鍵每次只改動指定軸 0.10 μm，另一軸保留至 0.01 μm，以免跨過 x 下限。修正後二維 10 項、v4 的 5 項、正式版 103 項均通過，無失敗、錯誤或跳過。正式 GUI 及 Poisson 正弦範例也通過。

另以預設兩圓及高斯公式在 12 × 8 μm 畫布每隔 0.25 μm 含端點取樣，三種區域選擇各跑不限 x 與 x ≥ 5 μm，49 × 33 × 3 × 2 共 9,702 筆。未作用判定皆一致，有效值相對誤差不超過 10⁻¹²。另查振幅 0 的像素與模擬觸控三個非整數座標，這些額外檢查未納入自動測試。

預覽採無因次相對強度，只提供可調高斯與 x 下限，尚無任意二維公式、物理積分或二維求解。未驗實體手機。雲端 Chromium 的 `file://` 受到管理政策限制。

## 一維函數編輯器原型

2026-12-23　從 `work@f815e7b` 接手，在 `e287ddc` 保存[單檔原型 v4](../prototypes/Device-Lab-v4.html)與[獨立檢查](../tests/function_editor_browser.py)。可編輯多條函數、求和、連乘、區間、參數和引用關係。技術範圍見 [TDR-0005](decisions/technical/TDR-0005-gui.md#函數編輯與二維材料)，定義域與手算基準見 [SDR-0008](decisions/scientific/SDR-0008-function-domains.md)。

在倉庫根目錄重跑。兩個瀏覽器流程需要 Playwright 和 Chromium，本次使用 Playwright 1.62.0、Chromium 156。四條命令均退出 0。

| 指令 | 結果 |
| --- | --- |
| `python3 -B -m unittest -v tests.function_editor_browser` | 5 項通過，無失敗、錯誤或跳過。核對區間比較、缺值與零、共用端點及平移、按鍵與滑桿、窄螢幕引用與刪除保護。載入過程無網路請求 |
| `python3 -B -W error -m unittest discover -v` | 正式版 103 項通過，無失敗、錯誤或跳過。上述 5 項另跑 |
| `python3 -B -m tests.gui_browser` | 正式版 Chromium 操作流程通過，含網格預覽、著色、求解、JSON 和 CSV |
| `python3 -B -W error -m examples.poisson_1d` | 解析偏導、DenseAD、SparseAD 由 16 加密至 32 段的收斂階均為 2.002087 |

v4 使用 μm 座標與相對強度，單次求和或連乘最多 256 項。重整即重設。試用不涉及電荷離散、求解器整合或二維求解，這些項目尚未驗證。

## 一維 Poisson 操作介面

程式與測試基準 `b30a7a8`。在倉庫根目錄執行 `python3 -B -m gui`，本機瀏覽器開啟 [http://127.0.0.1:3000/](http://127.0.0.1:3000/)。[操作說明與截圖](../README.md#用顏色設定一維-poisson)。

```sh
python3 -B -W error -m unittest discover -v
python3 -B -m tests.gui_browser
```

- 第一行執行 84 項，全部通過，無失敗、錯誤或跳過。含原有 75 項、[7 項輸入與數值測試](../tests/test_gui_poisson.py)、[2 項 HTTP 測試](../tests/test_gui_server.py)。另跑 M2 的正弦範例，三路 16→32 段收斂階仍為 2.002087。
- 三種微分模式均驗證[著色交界](decisions/scientific/SDR-0007-poisson-charge.md#著色線段的固定電荷)與交換端點。內點電位依序為 3、2 V，兩端都用 0 V 色票時為 1 V。單段只有兩個定電位列，介面不報內點殘差。數值模式驗證三頂點電位、分段電場與 m、mm、μm、nm 的換算。
- 第二行是獨立[瀏覽器操作測試](../tests/gui_browser.py)，本次 Chromium 156 通過。此項才需要 Playwright 和 Chromium，可用 `python3 -m pip install playwright` 及 `python3 -m playwright install chromium` 準備。覆蓋非均勻選段、拖曳、段號範圍、復原、端點、色帶、JSON 重載、CSV、錯誤後保留紀錄、疊圖、常數電場、分頁及窄螢幕。一般使用者啟動 GUI 不需要 Playwright。
- 另以瀏覽器選 16,384 段，重新分段後把第 8,193 至 16,384 段塗 B，沿用預設雙區的其餘設定。DenseAD 回傳 16,385 個頂點，畫面顯示最高電位 0.24642 V、最大內點殘差約 1.35×10⁻¹⁶ C/m²。此為操作試跑，未做精度或速度比較。

首版只支援一維固定電荷、線段 ε、兩端 Dirichlet。色票 A–H 最多八組，端點色票為 P、Q。改變段數需要明確重設著色。尚無自適應轉移、內部接觸或 PN 模型。其他瀏覽器、實體手機與外網部署未驗證。

## 三種網格模式

2026-12-22　依[設計](superpowers/specs/2026-12-22-m2-mesh-modes-design.md)及[計畫](superpowers/plans/2026-12-22-m2-mesh-modes.md)，從 `work@fa890f2` 完成[手動 XMESH、規則式與自適應](../README.md#三種網格模式)。舊模式保留逐段色票和頂點取樣。新模式在實體區間上著色，預覽初始網格，重算時重新積分固定源。相鄰倍率限制可不啟用。尚未提供一般函數輸入、粗化、載子轉移或二維自適應。

| 在倉庫根目錄重跑 | 核對結果 |
| --- | --- |
| `python3 -B -W error -m unittest discover -v` | 103 項通過。含等比配置、浮點極端、間距上限、電荷積分、三路微分、非均勻交界與預覽不求解 |
| `python3 -B -m tests.gui_browser` | Chromium 驗證參數與舊模式切換、預覽、JSON、最終色帶、超限保留紀錄、窄螢幕及既有操作 |
| 逐一載入三個新範例並執行 | 手動 12 / 12 段，三區薄層 50 / 5 / 50 段。高斯自適應 8 → 16 → 30 → 60 段，最大加密指標約 0.00946039 V，門檻 0.01 V |

## 函數源項與離散方式

2026-12-22　已確認[方案 A](decisions/technical/TDR-0005-gui.md#獨立函數源項)，獨立函數源項與材料背景電荷相加。[短設計](superpowers/specs/2026-12-22-m2-additive-sources-design.md)待審閱，尚未實作。此選擇未定案 M2.2 的求積方法或集中電荷模型。

在 `work@5b55383` 用既有逐點輸入重跑[窄峰比較](decisions/scientific/SDR-0007-poisson-charge.md#窄峰與控制體積)，兩個峰心位置 × 四種網格 × 兩種離散 × 三種微分模式共 48 次求解。三路電位吻合。兩段網格下兩個位置的積分電荷相同，控制體積平均所得中央電位均為 1/6 V，連續解卻不同。此為獨立數值實驗，未新增自動測試或 GUI 功能。

## 初始網格密度

2026-12-22　[設計方向已確認](decisions/technical/TDR-0003-mesh.md#初始網格與使用者調整)。依源項分布與二維邊界分布安排初始密度，使用者可調整。早期只有均勻網格與自訂座標，後續實作見[三種網格模式](#三種網格模式)。參數名稱、預設值與求積方式待定。

以 `work@efa4c36` 的 M2 做[同段數比較](decisions/scientific/SDR-0007-poisson-charge.md#固定段數調整窄峰附近的初始間距)，3 種段數 × 2 種布點 × 3 種微分模式共 18 次求解。32 段局部加密的最大取樣電位誤差約 150.50 μV，均勻為 903.49 μV。[二維邊界例](decisions/scientific/SDR-0005-rectangular-poisson.md#二維邊界與初始布點)只核對邊界取樣。另查 GSS 手冊及原始碼，未執行 GSS。

### 三區薄層試驗

2026-12-22　以 `work@38aed2d` 試算[可調指數與每區下限](decisions/technical/TDR-0003-mesh.md#薄層密度與最低段數)。[657 次 M2 求解與連續解比較](decisions/scientific/SDR-0007-poisson-charge.md#薄層分配試驗)涵蓋 73 種網格。檢查段數合計、下限、交界座標、電荷積分及三種微分模式的一致性。提高下限可能同時降低薄層誤差並提高全域誤差。

在獨立試驗頁測試桌面與窄螢幕，將 40 nm 與 1 nm 案例匯出的 JSON 載入現有 GUI 重算。兩次 CSV 的 76 個頂點座標、電位與各段標記均與 Python 相符。以 `python3 -B -W error -m unittest discover -v` 重跑 84 項既有測試，全部通過。試驗頁、腳本及掃描資料在本次雲端工作區，未納入版控。正式 GUI 和求解器未變更。

### 多條布點規則

2026-12-22　從 `work@38c3847` 依[目標段數與最大段數](decisions/scientific/SDR-0007-poisson-charge.md#目標段數與最大段數)的條件掃描 396 組設定，去重後 85 組網格以解析偏導、DenseAD、SparseAD 共求解 255 次。三路電位、電場一致，總電荷和中點插值誤差通過解析核對，SparseAD 最大頂點電位誤差低於 7.1×10⁻¹³ V。試驗頁在上限 110 段時阻止匯出 113 段的候選網格。Chromium 匯出四組可行設定，在現有 GUI 重算後，CSV 座標、電荷密度、電位、電場均與 Python 一致。`python3 -B -W error -m unittest discover -v` 通過 84 項。獨立試驗包留在雲端工作區，自動布點尚未整合。

2026-12-22　從 `work@dcb483f` 用[四組手算網格](decisions/scientific/SDR-0007-poisson-charge.md#三區間距限制)比較交界平滑、源項解析度與固定預算。解析偏導、DenseAD、SparseAD 共 12 次求解，電位與電場三路一致。四份設定在 Chromium 載入現有 GUI 重算，CSV 的座標、密度、電位及分段電場均與 Python 吻合。既有 84 項測試通過。[協調規則](decisions/technical/TDR-0003-mesh.md#多條布點規則如何協調)在這輪提出。

### 雙峰布點試驗

2026-12-22　從 `work@cae9e93` 依[雙高斯峰的混合布點](decisions/scientific/SDR-0007-poisson-charge.md#雙高斯峰的混合布點)比較五種規則。405 組設定得到 195 組相異網格與源項組合。每組用解析偏導、DenseAD、SparseAD 求兩峰合成解，再以解析偏導單解弱峰，共 780 次。核對電荷、三路電位與電場、解析參考解及誤差分解。105 段算例中，混合規則保留弱峰 12 段，最大電位誤差約 0.925 μV。對數限制改善頂點值但增大全域誤差。

獨立試驗頁在 Chromium 驗證段數上限、匯出與窄螢幕顯示。五份 105 段及一份 88 段設定在現有 GUI 重算，CSV 座標、控制體積密度、電位和分段電場均與 Python 相符。`python3 -B -W error -m unittest discover -v` 通過 84 項。試驗包 `M2-Two-Peaks.zip` 在雲端工作區。尚未將源項布點或積分平均整合至正式 GUI 的高斯輸入。

## 材料定義域與集中電荷

2026-12-22　已確認[求解前定義材料範圍，啟動求解才建網](decisions/technical/TDR-0003-mesh.md#材料定義域與建網時機)。舊模式按段號著色，[新模式](#三種網格模式)可按實體區間著色。[座標著色及舊檔相容](decisions/technical/TDR-0005-gui.md#依實體座標著色)、集中電荷的輸入方式及二維範圍仍屬提案。

在 `work@0bab4f2` 用既有 M2 重跑[雙材料解析驗證](decisions/scientific/SDR-0007-poisson-charge.md#雙材料解析驗證)。材料內部或交界 × 正負電荷 × 粗細網格 × 三種微分模式，共 24 次求解。最大頂點電位誤差低於 5.56×10⁻¹⁷ V，最大電通量密度跳躍誤差低於 4.07×10⁻²⁰ C/m²。位置及等效密度由求解器外指定。另以 `python3 -B -W error -m unittest discover -v` 重跑既有 84 項測試，全部通過。這次僅更新文件，未新增自動測試。

## M2 後續研究提案

以下是討論用暫編號。範圍與順序尚未核准，可與 M3 交錯安排。一維固定電荷已實作初步自適應細分，載子轉移與二維工作仍待設計。

| 暫編號 | 研究方向 | 第一個可檢查的結果 |
| --- | --- | --- |
| M2.1 | 解析參考解與[效能測試](decisions/technical/TDR-0002-math.md#m2-效能試跑) | 同一網格比較解析偏導、DenseAD、SparseAD 的誤差、分段耗時與記憶體 |
| M2.2 | [源項積分與集中電荷](decisions/scientific/SDR-0007-poisson-charge.md) | 固定網格切換取樣方法，核對積分電荷、峰值位置及通量跳躍 |
| M2.3 | [可調的初始網格密度](#初始網格密度)，方向已確認 | 已有密度指數、每區下限、間距與特徵尺度設定。待查達到同一精度的成本 |
| M2.4 | 一維自適應細分與[場轉移](decisions/scientific/SDR-0006-control-volume-transfer.md) | 細分及粗化後核對總量、局部峰值與重新編號 |
| M2.5 | [分區、Ghost Cell 與 GPU](decisions/technical/TDR-0003-mesh.md) | 確認交界歸屬，與未分區結果逐段比較通量、殘差、Jacobian 及電位 |

**2026-12-22 研究核對**　以 `work@d8b5f2e` 的既有 M2 在記憶體重跑 [SDR-0007](decisions/scientific/SDR-0007-poisson-charge.md) 三組算例。高斯電荷 4,096 段的五組種子均觀察到積分平均降低誤差。指數衰減的五種段數及兩種集中源配置皆核對三路解。這些數值實驗未加入 75 項測試，未新增求解器功能。初步計時另見 TDR-0002。

## M2 一維驗證

從 `work@59e749a` 依[實作計畫](superpowers/plans/2026-12-22-m2-assembly-poisson-1d.md)先跑各組失敗測試，再實作及回歸。程式與範例基準 `efde66d`。Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0。根目錄全套 M0 25 項、M1 20 項、M2 30 項，共 75 項通過，無失敗、錯誤或跳過，退出碼 0。[README](../README.md) 三個 Python 範例均可獨立執行。

```sh
python3 -B -W error -m unittest discover -v
python3 -B -W error -m examples.poisson_1d
```

| 測試 | 項數 | 已驗證 |
| --- | ---: | --- |
| [數值組裝](../tests/test_assembly.py) | 8 | 2×3 重複索引得 R₀=5、J₀=(7,0,14)。跨塊反序、空欄、快照、拒絕部分寫入與溢位 |
| [AD 轉換](../tests/test_assembly_ad.py) | 4 | Dense 重複欄相加，Sparse 全域鍵 2 和 10000，空導數、非法映射 |
| [方程](../tests/test_poisson.py) | 7 | x=(0,1,3) m、ε=1 F/m、ρ=−2 C/m³，φ=(0,1,9) V 時內列為 (−1,1.5,−0.5) F/m²，將內點改為 1.25 V 得殘差 0.375 C/m²。另驗端點替換前抵消、單位與異常輸入 |
| [求解](../tests/test_poisson_solve.py) | 9 | 初值 (2,0,4) V 經一次修正 (−2,1,5) V 得 (0,1,9) V。ε=(1,4) F/m、ρ=0、端點 (0,3) V 得 (0,2,3) V，兩段通量均 −2 C/m²。另驗單段、100 nm 尺度、逐列容差，模擬奇異警告和不合格更新時原場不變 |
| [正弦解](../tests/test_poisson_convergence.py) | 2 | 三路誤差皆逐次降低，符合 [SDR-0001](decisions/scientific/SDR-0001-discretization.md) 正弦特徵值公式，絕對差 ≤ 10⁻¹² V |

獨立審查後補測兩種輸入。傳入字典 `{0: 2, 1: 9}` 曾將鍵 0、1 當成兩端電位，現拒絕字典和集合。形狀 (0,1) 的空索引陣列曾被當成合法空欄，現要求一維。兩者均在寫入前拒絕。SparseAD 自身的導數字典仍由轉換層按鍵值配對擷取。

非解狀態 φ=(2,0.25,4) V、ε=(1,4) F/m、ρ=−2 C/m³，方向 v=(0.5,−1.5,2) V。各列以 1 V 或 1 C/m² 為基準，三路皆得 Jv=(0.5,−9,2)。步長 10⁻⁶ 的中心差分正規化最大差約 4.11×10⁻¹¹，低於 10⁻⁵。

[CPU 範例](../examples/poisson_1d.py)的解析偏導、DenseAD、SparseAD 在下列精度一致。計算誤差使用控制長度加權。此處只比正確性，尚無耗時或加速比。

| 等長段數 | RMS 電位誤差 (V) | log₂(E粗 / E細) |
| ---: | ---: | ---: |
| 8 | 9.1575608285×10⁻³ | — |
| 16 | 2.2761515840×10⁻³ | 2.008367 |
| 32 | 5.6821522629×10⁻⁴ | 2.002087 |

### M2 獨立核對

以下兩組額外檢查未計入 unittest。第一組用有理數直接累加通量，避開三路共用的矩陣組裝。設 zₑ = hₑ/εₑ，d₀ = 0，dₑ 為從內點 1 到 e 的 ρᵢℓᵢ 累計。由兩端電位求 F₀ = (V左 − V右 − Σₑ zₑdₑ)/Σₑ zₑ，再逐段取 φₑ₊₁ = φₑ − zₑ(F₀ + dₑ)。70 組網格各跑三路，共 210 次，與有理數參考解轉成 float64 後的最大電位差約 2.70×10⁻¹³ V。

- 重現資料使用 Python `random.Random(20261222)`。段數依序取 1、2、3、5、8、16、32，各十組，起點 0。每組依序用 `randint` 抽完各段 h、各段 ε、各點 ρ、各點初始 φ、左與右電位。含端點的整數區間及除數依序為 [1,9]/8、[1,12]/4、[−10,10]/8、[−16,16]/4、[−16,16]/4。沿用上述 SI 單位。
- 第二組用 1 μm 等分 1,024 段，ε = 1.035×10⁻¹⁰ F/m、ρ = 0。令 ξ = x/(1 μm)，初值 cos(ξ) V，端點 (0,0.7) V。三路相對解析直線 0.7ξ V 的最大絕對電位差均約 8.04×10⁻¹³ V，端點殘差為 0 V，內點最大絕對殘差約 3.63×10⁻¹⁷ C/m²。

## M1 一維驗證

依 [M1 計畫](superpowers/plans/2026-12-22-m1-mesh-1d.md)逐項先跑失敗測試，再實作。程式基準為 `work@b987b73`。從倉庫根目錄執行下列指令，M1 共 20 項，全套含 M0 共 45 項。兩次均全數通過，無失敗、錯誤或跳過，退出碼 0。另驗 [README](../README.md) 兩個範例與舊版入口範例均可執行。

```sh
python3 -B -W error -m unittest tests.test_mesh tests.test_field tests.test_dof -v
python3 -B -W error -m unittest discover -v
```

| 測試 | 項數 | 已驗證 |
| --- | ---: | --- |
| [Mesh1D](../tests/test_mesh.py) · `fa3461c` | 9 | x=(0,1,3) m 的控制長度為 (0.5,1.5,1) m。另驗單段、總長、區域與接觸標記、非法幾何及索引 |
| [Field](../tests/test_field.py) · `baf66dc` | 5 | 頂點與線段場、資料複製、唯讀檢視、更新失敗時原值不變 |
| [DofMap](../tests/test_dof.py) · `f407ee0` | 6 | 保留端點、跳過參數和衍生量、正反查與局部順序。兩段的 Dense AD 電位斜率為 1、4 V/m，對左右電位的偏導分別為 (−1,1)、(−0.5,0.5) m⁻¹ |

計數包含審查後在 `b987b73` 補強的測試。拒絕遮罩缺值、誤作數值或索引的時間差，以及無法精確折半的極小段長。若 u 是最小正雙精度數，3u 折半會捨入至 2u，兩半合計將多出 u。

另以獨立檢查列舉從 0 m 開始、1 到 6 段、每段長度取 1、2 或 5 m 的 1,092 組網格。由相鄰頂點的中點及兩個端點求各控制區間長度，與實作逐項及總長比較，差值均為 0 m。各配一個頂點與線段未知場，反序查欄號和逐欄反查也都吻合。此檢查未列入 45 項，未驗全域組裝或求解。

## 改網研究核對

2026-12-22 從 `work@7efe102` 收尾，以 Python `fractions.Fraction` 獨立核對下列無因次算例。條件與手算基準見各連結，臨時檢查未加入 45 項測試。此次僅補文件，未實作改網或求解器。

- [控制體積轉移](decisions/scientific/SDR-0006-control-volume-transfer.md)　按中點建立區間，與 `Mesh1D.control_lengths` 吻合。交集表的列和、欄和及常數場均通過。粗化與再細分的總量誤差均為 0，峰值由 5 變 3。只保留原頂點值則總量由 7 變 3。
- [三角形與葉格](decisions/scientific/SDR-0001-discretization.md#合併中點後的跨格反例)　重算 ADM 面積 1，重心 (2/3,1) 恰在格線。以 y=1 切開後面積各 1/2，格線兩側的兩個測試點均在 ADM 內。
- [矩形粗細介面](decisions/scientific/SDR-0005-rectangular-poisson.md)　重算下節 72 組。24 組切向線性場各有兩個子面出錯，其餘 48 組子面正確。出錯時每單位長度的通量誤差絕對值固定為 1/3。

## 二維研究驗證

2026-12-22 核對 [SDR-0005](decisions/scientific/SDR-0005-rectangular-poisson.md) 的矩形粗細介面反例。把座標和子面長度同乘 h=2⁻ᵏ（k=0…5），測四個法向與 φ=1、1+x、1+y。以有理數比較直接格心差分與精確通量，72 組的整面總量皆吻合，但 144 個子面中有 48 個出現 ±h/3 的誤差。這是候選公式的反例，未執行 Poisson 求解。

同日的[三角形接縫研究與重現條件](decisions/scientific/SDR-0001-discretization.md)分為以下三組。獨立實驗未計入 M1 或二維 Poisson 驗收，版本庫保留模板表、幾何與數值基準，未納入實驗腳本。

- 熱平衡製造解比較三種接法、五種解析度及四種電位分布。
- 兩種過渡模板各驗 16 種遮罩。3×3 根格的 512 種單層細分各跑兩種模板，1,024 組通過幾何與線性場檢查。
- 細側合併與粗側重切各取五種解析度，十組均通過逐格、逐片面積核對。最小案例另查兩種接法各六個點。參考[跨格示意圖](decisions/technical/figures/quadtree-stitching.svg)。

## M0 驗證基準

從倉庫根目錄執行，實測 Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0。尚未鎖定依賴或建立 CI。以 `git log -1 -- ADEngine` 查引擎實作版本。

```sh
python3 -B -W error -m unittest discover -v
python3 -B -W error ADEngine/ADEngine.py
```

2026-12-21 在 `work@33775d2` 重跑，兩條指令退出碼均為 0。共 25 項通過，無失敗、錯誤或跳過。以下以測試方法計數，含兩種模式及多個子案例。

| 測試 | 項數 | 驗證內容 |
| --- | ---: | --- |
| [入口](../tests/test_engine.py) | 7 | 兩種匯入路徑、無副作用、獨立設定、拒絕未知模式、多項式值與偏導為 (10, 7, 2) |
| [導數](../tests/test_derivatives.py) | 10 | 零值、大常數、逐分量誤差、純量及 Dense 維度、解析導數 |
| [輔助函數](../tests/test_auxiliary.py) | 4 | aux1、aux2 值與斜率，含零點、切換點以及 ±400、±710、±744 到 ±752.449 的次正規數案例與 ±1000 |
| [通量數學](../tests/test_flux_math.py) | 4 | Bernoulli、expm1、非單位種子、局部方向導數 |

兩種 AD 的方向導數均為 −1.5563578227225277，中心差分為 −1.5563578227295594，正規化誤差約 4.52 × 10⁻¹²，低於 10⁻⁵。[SDR-0004](decisions/scientific/SDR-0004-ad-numerics.md) 記錄無因次測試式與數值界限。M0 僅驗局部導數，一維 Poisson 全域 Jacobian 見 M2。PN 接面仍待驗證。

獨立審查後已補測 Dense 直接建構的二維 size、可變 mode 與布林 size。另對兩模式補測 aux1(750.5) 和 B(747.9) 等案例。這些位置若用捨入後的函數值計算斜率，結果會相差一個最小浮點刻度，現已分開捨入。

## 修正前的基準

`work@3cf0bba` 尚無正式測試，探索結果為 0 項、退出碼 5。在記憶體中執行 9 個 unittest 測試方法，多項式一項通過，其餘 8 項合計 14 個失敗（含子案例），退出碼 1。下表僅記錄修正前的行為。

| 條件 | 觀察結果 | 失敗數 |
| --- | --- | --- |
| 根目錄與模組目錄分別匯入，新變數應採 Sparse | 根目錄找不到依賴，模組目錄得到 Dense | 2 |
| `initialize('typo')` | 接受未知模式，回退到 Sparse | 1 |
| 兩模式的零值自比，以及 `z + 1e12` 與 `2*z + 1e12` 比較，z 為值 0、導數 1 | 拒絕相等零值，卻接受不同斜率 | 4 |
| Dense 長度 1 與 2 相加 | 發生廣播 | 1 |
| 兩模式的 aux1、aux2 在 400 的導數，溢位警告視為失敗 | Dense 觸發 RuntimeWarning，Sparse 發生 OverflowError | 4 |
| 兩模式查找 bernoulli、expm1 | 各缺兩個新介面，每模式計一次 | 2 |

BUG-002、003 是匯入問題，BUG-004 是輔助函數溢位，BUG-005 是近似比較，BUG-006 是維度廣播。以上均有回歸測試。

## 尚未處理

- 雙精度下溢（交接時另行重現，未計入上述 25 項）　令 `z = ctx.Var(0., 0)`，Dense 與 Sparse 的 `aux2(746 + 3*z).getDeriv(0)` 均得 `-0.0`。純量斜率先捨入為零，再乘種子 3。以 80 位 Decimal 計算 `t = exp(−746)` 和 `−3t/(1+t)²`，最後才轉成雙精度則得 `-5e-324`。兩者相差一個最小次正規數。
- BUG-001、007　[舊版 ADVar.py](../ADEngine/ADVar.py) 含 Python 2 的 `print a`，舊純量 cos 分支呼叫 sin。現行入口未載入它。
- 一般次方的定義域與模式差異尚未統一。`mapADVar` 多對一採覆寫，不能用於累加相鄰元素。尚未定義跨模式運算。
