# 最新交接

**2027-01-02 · compact-ml · 移除獨立重建網路的聯合訓練**

從 cbe576a 接續，實驗程式 f4e465b。[第 35 輪](mos-process-joint.md) · [七頁圖集](figures/process-joint/Direct35.pdf) · [Colab](../examples/mos_cvae/MOS_Process_Joint.ipynb) · [驗證](DEVELOPMENT_STATUS.md#移除獨立重建網路的聯合訓練)。只在 compact-ml 提交和推送。變更共用數學核心、GUI 或跨模組介面前先討論。

依要求省去獨立重建兩條曲線的 Decoder。三維隨機 Encoder 直接連到 30 × 5 電流 ANN。完成 P2、P4、P7 各三個種子的聯合訓練及第 33 輪凍結 Encoder 對照。P7 四條掃描的電導 RMSE 從 17.34 降到 13.53 µS，1.8 V 高閘壓區卻從 13.74 增到 17.25 µS，三個種子中兩個預測錯下降方向。未更改模型預設。

51 項相關測試通過，離線解壓重算結果一致。無其他已知變更或阻塞。權重、完整陣列與大型互動頁不提交，可用上方指令重建。未跑全專案、GPU、實測或電路收斂。下一步可固定 P7 的網路、更新次數與抽樣預算，在轉折區補相鄰汲壓的訓練點，用新的留測掃描檢查平均誤差、變異與負電導。

## 先前的同製程尺寸與編碼軌跡

**2027-01-02 · compact-ml · 同製程的尺寸與編碼軌跡**

從 92f86a1 接續。[第 34 輪](mos-encoder-path.md) · [互動圖](figures/encoder-path/Path34.html) · [圖集](figures/encoder-path/Path34.pdf) · [驗證](DEVELOPMENT_STATUS.md#同製程的尺寸與編碼軌跡)。僅在 compact-ml 提交和推送，修改共用數學核心、GUI 或跨模組介面前先討論。

凍結第 33 輪 P7 三份 VAE，固定第一顆留測元件七項相對偏差。設計尺寸從 10 × 0.55 到 20 × 1.00 µm，同步走到中點時已累積約 84% 至 87% 的後驗路程。終點電流全部超出訓練範圍。固定 W/L 的小幅對照也有位移。僅調整實驗用 DC 程式以支援設計尺寸，未重訓或修改預設。

33 項測試通過，離線重算兩份 CSV 一致，已檢查互動圖。無其他已知變更或阻塞。未跑全專案、GPU、實測或電路收斂。下一步可在多組製程下比較同尺寸跨製程與同製程跨尺寸的距離，再評估 Encoder 加入已知 W、L 條件的效益。

## 先前的受限製程變異

**2027-01-02 · compact-ml · 受限製程變異與 30 × 5**

從 04a6661 接續，程式及測試 59697f3。[第 33 輪](mos-process.md) · [六頁圖集](figures/process/Variation33.pdf) · [Colab](../examples/mos_cvae/MOS_Process.ipynb) · [驗證](DEVELOPMENT_STATUS.md#受限製程變異)。提交和推送限 compact-ml，修改共用數學核心、GUI 或跨模組介面前先討論。

截斷常態以 ±5% 為上限，逐顆固定。P2 為參考電壓殘差、遷移率，P4 加寬度、長度，P7 加厚度、相對摻雜與飽和速度。三種子各自重訓 VAE 和 30 × 5 ANN，64 顆留測元件的四條掃描電導 RMSE 依序 8.46、13.35、17.34 µS。P7 電流的中心化 R² 為 0.965，轉折降幅仍偏小。未改模型預設，只有實驗用 DC 路徑。

29 項測試通過，已驗證離線重跑、本機 CPU 筆記本小規模執行及續跑。沒有其他已知變更或阻塞。未跑全專案、GPU、實測與電路收斂。下一步可固定 P7 與更新預算，比較汲壓 0.7 V 高閘壓區及 1.8 V 轉折區的取樣，另留新元件和偏壓驗證。現有抽樣尺度及物理近似待量測校準。

## 先前的固定零向量與標稱元件

**2027-01-01 · compact-ml · 固定零向量的標稱元件**

從 13d4497 接續。[第 32 輪](mos-zero-latent.md) · [1.8 V 轉折](figures/zero-latent/nominal.png) · [圖集](figures/zero-latent/Zero32.pdf) · [驗證](DEVELOPMENT_STATUS.md#固定零向量的標稱元件)。僅在 compact-ml 提交和推送。共用數學核心、GUI 或跨模組介面修改前先討論。

凍結第 31 輪固定編碼組的 3 份 VAE 及 12 份電流 ANN。單一尺寸 V1.1 NMOS 的 30 × 5 原始零向量在四條掃描的電流 NRMSE 為 0.216%，輸出電導 RMSE 為 9.14 µS。直接把縮放後輸入填零會偏到訓練範圍角落。64 顆有變異元件仍需逐顆編碼。兩條標稱轉移曲線的編碼能降低電流誤差，但高閘壓轉折仍有偏差。

24 項相關測試通過，核對 AD、基準評分、三頁圖與離線重跑。沒有重訓或改預設。未跑全專案測試、實測資料或電路收斂，無其他已知變更或阻塞。下一步可固定 30 × 5，在同一批偏壓對照原始零和標稱編碼的負電導分布，再決定是否需改局部訓練取樣。

## 先前的小型電流 ANN 的寬深與泛化

**2027-01-01 · compact-ml · 小型電流 ANN 的寬深與泛化**

從 fbfd4ae 接續，程式與測試 78dccab，繪圖 c6e4a67。[第 31 輪](mos-small-ann.md) · [尺寸泛化](figures/small-ann/generalization.png) · [六頁圖集](figures/small-ann/Small31.pdf) · [Colab](../examples/mos_cvae/MOS_Small_ANN.ipynb) · [驗證](DEVELOPMENT_STATUS.md#小型電流-ann-的寬深與泛化)。提交與推送只限 compact-ml。修改共用數學核心、GUI 或跨模組介面前先討論。

本輪起點是第 20 輪的 30 → 30 Tanh 電流 ANN。三個種子均重現當時的八條曲線、mS 初始化、電導監督係數 25 的最佳權重與全程 Loss。另做四輸入純 ANN 的 W、L 內插。加深至 30 × 5，20 組未見尺寸的四條掃描電導 RMSE 從 33.89 降至 13.86 µS，固定 VAE 編碼的 64 顆未見元件從 51.41 降至 9.95 µS。60 × 5 在已見尺寸更準，未見尺寸退步，固定編碼組另有兩個種子明顯失準。

三個種子共 24 份 ANN，33 項相關測試通過。核對偏導、4,464 條曲線、離線重算與本機 CPU 筆記本 smoke 及重跑。未跑全專案測試、Colab GPU、量測資料或電路收斂。此組僅有電流，沒有端電荷輸出。未改預設，沒有其他已知變更或阻塞。後續建議保留 30 × 5 作為電導比較基準，並以 60 × 2 比對高閘壓轉折。兩者分別在整體電導與局部形狀有優勢，還需新資料驗證。

## 先前的寬深網路與低比例 Asinh

**2027-01-01 · compact-ml · 寬深網路與低比例 Asinh**

從 1b0ca69 接續，程式與測試 9a92304。[第 30 輪](mos-ann-capacity.md) · [六頁圖集](figures/ann-capacity/Capacity30.pdf) · [分種子電荷](figures/ann-capacity/charge.png) · [Colab](../examples/mos_cvae/MOS_ANN_Capacity.ipynb) · [驗證](DEVELOPMENT_STATUS.md#寬深網路與低比例-asinh)。僅在 compact-ml 提交及推送。共用數學核心、GUI 或跨模組介面修改請先討論。

V1.1 標稱 NMOS 純 ANN。重載第 29 輪六份權重，另訓練 30 份。128 × 9 的 F4（1% Asinh 加相鄰差值）在四組新尺寸的全域與 1.8 V 掃描誤差為 4.47、4.79 µS。F6 的小電導誤差最低。28 組未見尺寸的轉折方向吻合數為 B-P1 8、B-F4 5、W-P1 9。192 × 9 和 128 × 19 各在 P1、F5 做配對，12 份大網路中 6 份的基體電荷接近零。固定訓練排程下沒有充足證據更換預設。

全專案 411 項與相關 16 項測試通過，核對 3,996 條掃描、本機 CPU 筆記本執行及續跑。尚未驗證 Colab GPU、實測資料、尺寸外插或實際電路。無其他已知變更或阻塞。建議保留原架構的 P1、F4、F6 對照，若繼續研究容量，固定批次後分開測試初始學習率和殘差分支縮放，追蹤基體電荷進入 Softplus 前的數值。

## 先前的電導損失與激活函數

**2027-01-01 · compact-ml · 電導損失與激活函數**

接續 8c5b8bb，程式與測試 0cb439f。[第 29 輪](mos-ann-shape.md) · [五頁圖集](figures/ann-shape/Shape29.pdf) · [SELU 跳變](figures/ann-shape/jumps.png) · [Colab](../examples/mos_cvae/MOS_ANN_Shape.ipynb) · [驗證](DEVELOPMENT_STATUS.md#電導損失與激活函數)。提交和推送只限 compact-ml，共用數學核心、GUI、跨模組介面請先討論。

沿用第 28 輪資料與三份 A 模型，另完成 27 份訓練。新增四組尺寸的全域輸出電導以純線性 A 最好。AC1 混入 25% Asinh，小電導誤差降低 22.9%，低於 −1 µS 的點由 182 降至 1，但全域誤差增加 22.5%。P1 加入相鄰差值，24 個留測尺寸中重現先降後升的從 A 的 1 組升至 7 組，負電導超標增加。SELU-A 三個種子都有電導跳變，保留為研究選項。未更動預設模型。

全專案測試啟動時的 402 項與補測後的 46 項相關測試均通過。驗證本機 CPU 筆記本小規模執行及續跑、封存重算與數值偏導。未跑 Colab GPU、真實量測、電路收斂及所有激活函數與損失的交叉組合。無其他已知變更或阻塞。下一步可固定 Tanh，先測更小的 Asinh 比例，再以配對批次控制差值項，檢查負值、電荷與轉折的取捨。

## 先前的固定訓練預算混合取樣

**2027-01-01 · compact-ml · 固定訓練預算的混合取樣**

從 28db9bb 接續。取樣和對照 5c9dd7f，相鄰訓練線檢查 ce94766。[第二十八輪](mos-ann-mixed.md) · [1.8 V 轉折](figures/ann-mixed/turn.png) · [相鄰訓練線](figures/ann-mixed/neighbors.png) · [六頁圖集](figures/ann-mixed/Mixed28.pdf) · [Colab](../examples/mos_cvae/MOS_ANN_Mixed.ipynb) · [驗證](DEVELOPMENT_STATUS.md#固定訓練預算的混合取樣)。提交與推送限 compact-ml，動到共用數學核心、GUI 或跨模組介面須先討論。

重載第 27 輪六份純 ANN，另訓練六份混合取樣模型。每尺寸保留 3,072 個三維偏壓，加入 1,024 個基板零偏壓掃描點。汲端偏導權重為 25 時，原 16 組留測尺寸的 1.8 V 電導 RMSE 從 6.67 降至 5.57 µS，新 4 組從 6.63 降至 5.47 µS。兩種取樣都只有 1/20 組能先降再升。相鄰的訓練線也低估降幅，原留測尺寸全範圍電流誤差和負電導超標率上升。未改預設模型。

37 項相關測試通過，核對 AD、守恆、原實驗數值與本機 CPU 筆記本小規模執行及續跑。未跑全專案測試、Colab GPU、真實製程、外插或電路收斂。無其他已知變更或阻塞。下一步可固定混合偏壓和更新次數，單獨比較加入相鄰閘壓的電導差值損失，另取新尺寸及偏壓驗證。

## 先前的純 ANN 寬度與長度插值

**2027-01-01 · compact-ml · 純 ANN 的寬度與長度插值**

從 08ce7e8 接續，訓練、評估與測試 059c400。[第二十七輪](mos-ann-geometry.md) · [1.8 V 轉折](figures/ann-geometry/turn.png) · [尺寸誤差](figures/ann-geometry/errors.png) · [五頁圖集](figures/ann-geometry/Geometry27.pdf) · [Colab](../examples/mos_cvae/MOS_ANN_Geometry.ipynb) · [驗證](DEVELOPMENT_STATUS.md#純-ann-的寬度與長度插值)。提交與推送限 compact-ml，動到共用數學核心、GUI 或跨模組介面須先討論。

第 22 輪純 ANN 加入實際變動的 W 和 L。固定 V1.1 標稱 NMOS、300.15 K，9 個尺寸訓練，16 個尺寸留測。三個配對種子、兩個汲端電導權重，共六次訓練。權重由 1 改為 25 後，未見尺寸 gds RMSE 從 6.68 降至 4.38 µS，電流和電容矩陣誤差上升。兩組逐點中位數曲線都低估全部 16 個尺寸的高閘壓電導降幅。未改預設模型。

30 項相關測試通過，已核對 AD、守恆、筆記本小規模執行與續跑，以及離線封存重算。未跑全專案測試、Colab GPU、尺寸外插、真實製程與電路收斂。無其他已知變更或阻塞。原區域每個尺寸只抽到一個鄰近偏壓，後續可在相同網路、點數與步數下比較均勻抽樣和局部配對抽樣，用新的測試尺寸和偏壓判讀效果。

## 先前的聯合訓練與輸出電導轉折

**2027-01-01 · compact-ml · 聯合訓練與輸出電導轉折**

從 305b5d7 接續，模型與測試 235c57e。[第二十六輪](mos-curve-joint.md) · [1.8 V 疊圖](figures/curve-joint/gds18.png) · [五頁圖集](figures/curve-joint/Joint26.pdf) · [逐次轉折](figures/curve-joint/turns.csv) · [Colab](../examples/mos_cvae/MOS_Curve_Joint.ipynb) · [驗證](DEVELOPMENT_STATUS.md#聯合訓練與輸出電導轉折)。提交與推送限本分支，修改共用數學核心、GUI 或跨模組介面前須先討論。

兩條轉移曲線編碼後直接用 30 × 2 電流 ANN 解碼。六次聯合訓練與上輪密集組使用相同的 4,744 點和電流網路初始值。四條掃描的電導 RMSE 中位數，無 Mono 從 24.46 降至 22.46 µS，有 Mono 從 24.58 降至 21.84 µS。固定汲壓 1.8 V，閘壓 2.90 到 3.20 V 的 V1.1 下降 39.09 µS，兩組各僅種子 22 淨下降，幅度都太小。保留原版作對照，未改預設模型。下一步可同點數、同步數對照均勻隨機點與部分相鄰汲壓點對，用新抽樣的元件及偏壓檢查轉折與負電導。

相關 33 項通過。筆記本已在本機 CPU 小規模執行與續跑，解壓離線重算六份 CSV 一致。未跑全專案測試、Colab GPU、先驗生成、實測與電路收斂。無其他已知變更或阻塞。

## 先前的曲線 VAE 密集取樣

**2027-01-01 · compact-ml · 曲線 VAE 的密集取樣與 Mono Loss**

從 6f4a29c 接續，訓練與比較 3044feb，負電導診斷 d212ab1。[第二十五輪](mos-curve-dense.md) · [五頁圖集](figures/curve-dense/Curve25.pdf) · [逐次誤差](figures/curve-dense/scores.csv) · [Colab](../examples/mos_cvae/MOS_Curve_Dense.ipynb) · [驗證](DEVELOPMENT_STATUS.md#曲線-vae-的密集取樣與-mono-loss)。提交與推送限本分支，修改共用數學核心、GUI 或跨模組介面前須先討論。

已重現第 20 輪 mS 初始化與 25 倍電導監督的八條曲線基準。固定三份兩條曲線 VAE，重訓 12 個 ANN。原八條、單加 Mono、單加隨機點和合用的四條測試掃描電導 RMSE 為 51.41、53.51、24.46、24.58 µS。合用時負電導幅度較小，隨機測試負值比例仍略高於原八條。閘壓 1.2 V、汲壓 0.7 V 的 V1.1 為正，所有網路和測試元件都預測為負。保留兩個密集組做後續研究，未改預設模型。下一步可固定每顆總點數與更新步數，以部分汲壓相鄰點對取代均勻點，另抽測試資料。

全專案 374 項通過，新增負值幅度診斷後本輪 6 項另行通過。Colab 筆記本已用本機 CPU 小規模跑完及續跑，離線重載可重現五份表格。未測 GPU、實測資料、先驗生成和電路收斂。無其他已知變更或阻塞。

## 先前的對數斜率與輸出電導

**2027-01-01 · compact-ml · 對數斜率與輸出電導**

從 85c36c0 接續，實驗與測試 872b64f，圖表 5a0a949。[第二十四輪](mos-ann-log-slope.md) · [五頁圖集](figures/ann-log-slope/Gds.pdf) · [曲線資料](figures/ann-log-slope/curves.csv) · [Colab](../examples/mos_cvae/MOS_ANN_Log_Slope.ipynb) · [驗證](DEVELOPMENT_STATUS.md#對數斜率與輸出電導)。提交與推送限本分支，修改共用數學核心、GUI 或跨模組介面前須先討論。

固定原版權重後，對數中心差分仍在先前的工作點反號。重新訓練時，B 改用平滑對數斜率，C 對電導取 asinh，BC 取兩個誤差項各半。B 改善指定點附近兩段曲線，整體電導誤差增加。C 在 1 至 50 µS 小電導區的 RMSE 最低，三維整體 RMSE 最高。保留原版 A 作基準，未改預設模型。下一步可固定總權重對照 A 和 C 混合，需另抽未用於設計的偏壓測試。

全專案 369 項通過。筆記本已通過本機 CPU 小規模首次執行及續跑，ZIP 含 12 份權重及標籤，離線重算四份 CSV 一致。未實測 GPU、真實量測、多元件泛化或電路收斂。無其他已知變更或阻塞。

## 先前的隱藏層比較

**2027-01-01 · compact-ml · 單顆 NMOS 的 Tanh 與 SiLU 配對**

從 e803e32 接續，程式與測試 985a68b。[第二十三輪](mos-ann-coverage-silu.md) · [六頁圖集](figures/ann-coverage-silu/ANN-Tanh-SiLU.pdf) · [配對資料](figures/ann-coverage-silu/paired.csv) · [Colab](../examples/mos_cvae/MOS_ANN_Coverage_SiLU.ipynb) · [驗證](DEVELOPMENT_STATUS.md#單顆元件的隱藏層比較)。提交和推送限本分支，共用數學核心、GUI 或跨模組介面修改前須先討論。

沿用第二十二輪的 12 個 Tanh 網路，另訓練 12 個 SiLU 網路。僅替換九個隱藏層的激活函數，保留 25 倍單調性懲罰。SiLU 在 48 點組改善整體擬合，在密集隨機組的輸出電導 RMSE 卻從 5.34 增至 7.00 µS。密集隨機種子 22 的局部輸出電導仍為負。保留 Tanh 基準，未改預設模型。後續可在相同點數和更新預算下比較小電導區相鄰汲壓取樣，另抽獨立測試集。

全專案 364 項及含新增圖表檢查的相關 19 項測試通過，兩次有重疊。筆記本已在本機 CPU 小規模執行及續跑，ZIP 保存兩種權重、資料與重跑程式，離線重算可重現統計表。未測 Colab GPU、多元件泛化、實際量測或電路收斂。無其他已知變更或阻塞。

## 先前的偏壓覆蓋實驗

**2027-01-01 · compact-ml · 單顆標稱 NMOS 的擬合能力**

從 519a56c 接續，程式與測試 dea600a。[第二十二輪](mos-ann-coverage.md) · [六頁圖集](figures/ann-coverage/ANN-Coverage.pdf) · [Colab](../examples/mos_cvae/MOS_ANN_Coverage.ipynb) · [驗證紀錄](DEVELOPMENT_STATUS.md#單顆標稱元件的偏壓覆蓋)。提交與推送限本分支，共用數學核心、GUI 或跨模組介面修改前須先討論。

先隔離偏壓覆蓋的影響。固定一顆 V1.1 NMOS，單獨訓練第十四輪 D 的 Decoder，四維潛在向量固定為零。四組各三個種子，更新預算相同。從 48 個隨機點增至 4,096 個，獨立測試的電流、跨導與輸出電導 RMSE 中位數降低 74%、67%、54%。汲壓 0.7 V 附近仍有負斜率，Sobol 種子 21 未學好基板電荷。未改預設模型，未進行多元件 CVAE 的標稱監督。

全專案檢查 360 項通過，增補診斷後本輪 7 項通過，兩次有重疊。本機 CPU 筆記本小規模執行及續跑通過。ZIP 內權重可重現六份統計表，Git 保存程式、圖表及數據摘要。未測 GPU、實測資料或電路收斂。可先在相同點數下比較密集隨機與小電導區的相鄰汲壓取樣，保留新的獨立測試集，逐次核對電荷及電容。無其他已知變更或阻塞。

## 先前的標稱元件提案

**2027-01-01 · compact-ml · CVAE 的標稱元件**

從 56e28ca 接續。已用第二十一輪原版權重[檢查潛在向量原點](mos-cvae-d16-ratio.md#潛在向量原點與標稱元件)，兩種載入方式的結果一致。現有模型在原點的標稱電性誤差偏大。下一步可比較原版與加入標稱監督的版本，同時驗證個體差異與電導。見[訓練提案](decisions/scientific/SDR-0003-variation.md#cvae-的標稱元件)。僅更新文件，未改訓練流程或權重。無其他已知變更或阻塞。提交與推送限本分支，共用數學核心、GUI 或跨模組介面修改前須先討論。

## Golden Sample

從 b64b56e 接續。[共享製程參數假設](decisions/scientific/SDR-0003-variation.md#golden-sample-的共享製程參數) 限同一份 Golden Sample 內的 I–V 與 C–V。跨樣本平均只為萃取代表性緊湊模型參數，具體平均步驟待確認。若用各份原始曲線訓練 CVAE，下一步先核對選樣方式與涵蓋範圍，界定可驗證的製程變異。僅更新文件並檢查格式與連結，未更動模型或重訓。無其他已知變更或阻塞。提交與推送限本分支，共用數學核心、GUI 或跨模組介面修改前須先討論。

## 先前的電導權重實驗

**2026-12-31 · compact-ml · 原 CVAE 的三項電導權重**

從 8f31a93 接續。訓練與檢查 ad7b88c，局部電導分解及圖表 3da0bbc。[第二十一輪](mos-cvae-d16-ratio.md) · [七頁圖表](figures/cvae-d16-ratio/CVAE-Weights.pdf) · [反相器迭代](figures/cvae-d16-ratio/newton.png) · [Colab](../examples/mos_cvae/MOS_CVAE_D16_Ratio.ipynb) · [驗證紀錄](DEVELOPMENT_STATUS.md#原-cvae-的三項電導權重)。所有提交與推送限本分支，共用數學核心、GUI 與跨模組介面修改前須先討論。

延續第十三輪 D16 E0 Tanh 60，保留單調性、電荷與電容。固定比例及各極性重算均降低整體跨導與輸出電導誤差，但在汲壓大小 0.7 V、閘壓大小 1.375 V 出現系統性負電導。反相器 99 次求解分別失敗 3、5 次，權重和降至 1 仍有 1 次失敗。原版 0 次，未改預設。可先補三端等權且相同總強度的對照，再檢查小斜率的損失尺度和新的元件抽樣。未選定正式模型。

106 項 MOS 測試及 7 項 Bench 測試通過。CPU 筆記本小規模續跑及封存檢查完成。完整權重、陣列及歷程隨 ZIP 交付，Git 保存程式、數據摘要和圖表。尚未實測 GPU、實際製程或跨電路收斂。無其他已知工作區變更或阻塞。

## 先前的輸出電導監督

**2026-12-31 · compact-ml · 輸出電導監督**

從 0dbe1af 接續，程式及測試 40eeb0b。[第二十輪](mos-curve-gds.md) · [七頁圖表](figures/curve-gds/MOS-gds25.pdf) · [Colab](../examples/mos_cvae/MOS_Curve_gds25.ipynb) · [驗證](DEVELOPMENT_STATUS.md#輸出電導損失權重-25)。提交推送限本分支，修改共用數學核心、GUI 或跨模組介面前須先討論。

固定第十九輪 VAE。原始初始化直接加權會退步。將輸出層初始偏置減 3 後，八條組配對比較權重 0 和 25，未見掃描電導 RMSE 從 103.30 降到 51.41 µS。仍有 10.05% 負電導，集中於汲壓 0.7 V。可先檢查該區域的標籤尺度與取樣，再決定是否調整損失或改用單調輸出。尚未選定部署架構。

76 項測試通過，本機 CPU 筆記本 smoke 完成。權重及陣列附交付 ZIP，Git 保存資料表與重跑流程。未測 GPU、實測或電路收斂。無其他已知變更或阻塞。

## 先前的兩階段架構

**2026-12-31 · `compact-ml` · 兩條轉移曲線、三維 VAE 與獨立 ANN**

從 `7997cfd` 接續，程式與測試 `24676b9`。[第十九輪](mos-curve-vae.md) · [六頁圖表](figures/curve-vae/MOS-Curve-VAE.pdf) · [Colab](../examples/mos_cvae/MOS_Curve_VAE.ipynb) · [驗證紀錄](DEVELOPMENT_STATUS.md#兩條轉移曲線與獨立-ann)。提交推送限本分支，涉及共用數學核心、GUI 或跨模組介面須先討論。

以 V1.1 多顆合成 NMOS 測試 Choi 等人的兩階段架構。兩條轉移曲線足以辨識本批元件的大部分變異，獨立 ANN 則需要更多汲壓資料。八條組在新偏壓的電流誤差較小，仍有負電導與生成偏差。可固定兩條曲線的 Encoder 與八條曲線的 ANN 訓練資料，比較原公式和第十七輪 E 的單調輸出，另查源汲交換。未決定部署架構。

70 項測試通過。本機 CPU 筆記本 smoke 完成。完整三種子權重及陣列在交付 ZIP，Git 保存重跑方式與各項數值。未驗證實測、GPU 或電路模擬，無其他已知變更或阻塞。

## 先前的隱藏層比較

**2026-12-31 · `compact-ml` · 單顆 NMOS 的 Tanh 與 SiLU 對照**

從 `ee654c0` 接續，程式與測試 `bf65829`。[第十八輪](mos-ann-silu.md) · [10 頁圖表](figures/ann-silu/ANN-SiLU.pdf) · [Colab](../examples/mos_cvae/MOS_ANN_SiLU.ipynb) · [驗證紀錄](DEVELOPMENT_STATUS.md#單顆-ann-的-silu-對照)。提交推送限本分支。共用數學核心、GUI 與跨模組介面修改須先討論。

只替換 C、E 九層隱藏層激活，維持 V1.1、輸出公式及損失。重用 24 個 Tanh 對照，新訓練 24 個 SiLU 模型。整體精度保留 C Tanh 作基準，要求汲壓單調時可研究 E SiLU。E 尚有源汲交換誤差，兩組在高閘壓的局部電導均偏高。尚未選定部署架構。可先固定這兩個組合，單獨檢查 asinh 電導損失對小電導與轉折區的影響，保留僅電流對照。

62 項測試通過，本機 CPU 跑完筆記本 smoke。未測真實量測、GPU 或 ANN 電路。48 組權重和原始陣列附在本次工作區下載包，版本庫保存資料表、圖與重跑方式。無其他已知變更或阻塞。

## 先前的電流輸出函數比較

**2026-12-31 · `compact-ml` · 單顆 NMOS 的五種 ANN 電流輸出**

從 `144e950` 接續，程式與測試 `6342e36`。[第十七輪](mos-ann-heads.md) · [13 頁報告](figures/ann-heads/ANN-Heads.pdf) · [Colab](../examples/mos_cvae/MOS_ANN_Heads.ipynb) · [重跑與檢查](DEVELOPMENT_STATUS.md#單顆-ann-輸出函數)。先研究電流及偏導擬合，維持原 V1.1。共用數學核心、GUI 及跨模組介面修改須先討論。提交推送限本分支。

完成兩種標籤、兩種取樣密度各五組三種子。C 的平面電導誤差較小，但有負值。D、E 保證汲壓方向單調，未保持源汲交換對稱。未選定部署模型。建議下一輪以 C 和 E 比較只用電流、相鄰電流差與帶噪聲的電導監督，保留獨立偏壓線，另查 E 的源汲對稱。尚未使用實測、GPU 或 ANN 電路。56 項測試通過，本機 CPU 筆記本 smoke 完成。60 組權重和原始預測在當次工作區下載包，未提交大型權重。無其他已知變更或阻塞。

## 先前的偏壓殘差與校準

**2026-12-31 · `compact-ml` · CVAE 偏壓殘差圖與局部斜率校準**

基準 `9b0383b`。[第十六輪方法與重跑](mos-cvae-bias-maps.md)、[中文導讀與圖集](figures/cvae-bias-maps/CVAE-Bias-Maps.pdf)、[驗證](DEVELOPMENT_STATUS.md#偏壓殘差圖與局部斜率校準)。使用第十五輪 12 組權重，全程固定每顆元件的後驗平均。僅新增分析、測試和文件。提交與推送限 `compact-ml`。共用數學核心、GUI 及跨模組介面修改前先討論。

在固定設計與溫度，兩個 Decoder 都出現輸出電導高估、低估相鄰的區域。八顆驗證元件的電流殘差做五點局部二次擬合後，九層同點跨導組的內部網格電導 RMSE 中位數從 24.69 降至 14.63 µS。仍有負值。可從版本庫的彙整陣列重建互動網頁。40 項測試通過，無其他已知未提交變更或阻塞。

建議下一步在新元件及其他基板偏壓檢查高估區是否移動，再考慮平滑的全域電流修正。逐點斜率試算尚未接入模型或電路，未測修正後的收斂、實測、GPU 或 PMOS。先驗散布仍過大，應與後驗的偏壓校準分開處理。

## 先前的單點電流與跨導

**2026-12-31 · `compact-ml` · CVAE 單一觀測點加入跨導**

基準 `5544e67`，程式 `f514d16`。[第十五輪方法與重跑](mos-cvae-anchor-gm.md)、[九頁報告](figures/cvae-anchor-gm/CVAE-ID-gm.pdf)、[訓練偏壓](figures/cvae-anchor-gm/train-bias.csv)、[Colab](../examples/mos_cvae/MOS_CVAE_ID_GM.ipynb) 及[驗證](DEVELOPMENT_STATUS.md#單點電流與跨導)。提交、推送僅限 `compact-ml`。只改神經網路實驗、文件及測試。未動共用數學核心、GUI、V1.1、求解器或跨模組介面，涉及共用部分先討論。

觀測 A 為 `V`，B 為 `Vgm`，分別使用同點的電流、電流加跨導。Decoder 代號沿用上輪 B、D。新 64 顆的電流差異分數分別由 0.8814、0.8786 提高至 0.8985、0.9141。高壓輸出電導誤差上升，仍低估個體差異。訓練各分量 VGS、VDS、VSB 取樣於 0 至 3.3 V，VGB 和 VDB 可超過 6 V。這些合成條件的實際適用範圍未定。

33 項測試及本機筆記本 `smoke` 通過，另附的 12 組權重重新計算後 12 份 CSV 一致。雲端 Colab、GPU、PMOS、實測與電路收斂未驗證。建議下一輪先檢查觀測跨導的量測誤差對辨識的影響，再評估第二筆電流。未實作 C 組，部署方案未定。無其他已知殘留變更或阻塞。

## 先前的單顆 NMOS 與 Sigmoid

**2026-12-31 · `compact-ml` · 單顆 NMOS 擬合與 Sigmoid 對照**

基準 `446bcee`，程式 `4f207d7`。[第十四輪報告](mos-ann-sigmoid.md)、[21 頁圖集](figures/ann-sigmoid/ANN-Sigmoid.pdf)、[Colab](../examples/mos_cvae/MOS_ANN_Sigmoid.ipynb) 和[驗證紀錄](DEVELOPMENT_STATUS.md#單顆-nmos-與-sigmoid)。提交與推送僅限 `compact-ml`。改動限神經網路實驗、測試與文件。未改動 V1.1、共用數學核心、GUI、求解器或跨模組介面，涉及共用部分先討論。

固定一顆 V1.1 內在 NMOS 對照三層與九層、殘差、Sigmoid 及導數監督。三種子 108 組含多顆對照。電流、電導、電荷及電容一起訓練時，原本的 128 × 9 殘差 Tanh 綜合電流誤差 0.20%，256 × 3 Tanh 為 0.31%，同權重初值的 Sigmoid 為 1.35%。已驗證三層 Tanh 可等價換算成 Sigmoid。另構造兩顆同觀測電流但跨導不同的元件。多顆單點 CVAE 的三種架構對元件差異幅度均低估約 22%。

現有 D16 基準未改。建議下一步固定 B、D 兩組 Decoder，配對比較單點與增加一筆獨立量測，確認同款差異分數和局部導數。觀測選擇與部署皆未決。79 項不同測試及本機 Jupyter `smoke` 通過，從下載包重算九份表格相同。未測雲端 Colab、GPU、其他幾何、溫度、PMOS、電路收斂及實測資料。權重與資料另行打包。無其他已知待提交變更或阻塞。

## 先前的 D16 延長微調與 SIREN

**2026-12-31 · `compact-ml` · D16 × 2 保留 mono、延長第二階段與更換 Decoder 隱藏層**

基準 `573ec3b`，程式 `a80275c`。[第十三輪報告](mos-cvae-d16-siren.md)、[十八頁圖集](figures/cvae-d16-siren/D16-SIREN.pdf)、[Colab](../examples/mos_cvae/MOS_CVAE_D16_SIREN.ipynb) 及[驗證紀錄](DEVELOPMENT_STATUS.md#d16-延長微調與-siren)。所有提交與推送僅限 `compact-ml`。這次僅涉及神經網路實驗和文件。共用數學核心、GUI、求解器和跨模組介面均未變更，涉及共用部分先討論。

三組保留 mono 25、電導權重 1、無 L2。Tanh 只改第二階段 20 → 60 輪，12 對末段驗證損失均降低。長版 SIREN 的九個隱藏層採正弦及配套初始化，維持線性輸出層、電流電荷轉換與殘差。新卡 `20270331` 已用過。E0 SIREN 低壓跨導誤差最低，但新卡反相器失敗 109/792。E0 Tanh 60 在兩批均為 0/792，1.8 V 負電導點卻增至 490/4800。

建議下一輪先用 E0 Tanh 60 搭配未用過的訓練種子複查高偏壓負電導和反相器，保留 Tanh 20 對照。若要繼續 SIREN，可單獨降低首層頻率。部署組合未定。全專案 299 項測試與本機 Jupyter `smoke` 通過。Colab 雲端、GPU、Drive、`full`、暫態及實測元件未驗證。權重、資料和續訓狀態另行打包。無其他已知待提交變更或阻塞。

## 先前的 D16 單調性與 L2

**2026-12-31 · `compact-ml` · D16 × 2 移除 mono、加入 L2 與延長微調**

基準 `14835cc`，程式 `ff55a32`。[第十二輪實驗及重跑方式](mos-cvae-d16-l2.md)、[十二頁圖集](figures/cvae-d16-l2/D16-L2.pdf)、[Colab](../examples/mos_cvae/MOS_CVAE_D16_L2.ipynb) 及[驗證紀錄](DEVELOPMENT_STATUS.md#d16-單調性與-l2)。提交與推送只限 `compact-ml`。未修改 V1.1、求解器、共用數學核心、GUI 或跨模組介面，涉及共用部分先討論。

沿用 E0、E2 和電導權重 1，依序比較原版、移除 mono、再加 0.00005 倍權重 L2 範數、再延長第二階段至 60 輪。12 對長短版的最終驗證損失都下降。本輪新卡 `20270321` 已用過。E2 長版低壓跨導誤差降至 9.62%，同設計電流差異分數降至 0.7014，新卡反相器失敗 67/792 次，均屬種子 18。原版 E0 和原版 E2 NMOS 搭 E0 PMOS 的兩批反相器全數收斂。

保留原版 E0 作基準，三個新組供研究。建議下一輪保留 mono，只改微調排程，加未用過的訓練種子檢查局部負電導與收斂。尚未決定部署組合。全專案 296 項測試及本機 Jupyter `smoke` 通過。雲端 Colab、GPU、Drive、`full`、暫態及實測元件未驗證。資料和權重另行打包。未見其他待提交變更或阻塞。

## 先前的 D16 Encoder 加寬

**2026-12-31 · `compact-ml` · D16 × 2 加寬 Encoder**

基準 `ff8ae7b`，程式 `e37afea`。[第十一輪實驗、圖表與重跑方式](mos-cvae-d16-encoder.md)、[九頁圖集](figures/cvae-d16-encoder/D16-encoder.pdf)、[Colab](../examples/mos_cvae/MOS_CVAE_D16_Encoder.ipynb)及[驗證紀錄](DEVELOPMENT_STATUS.md#d16-加寬-encoder)。僅在 `compact-ml` 提交及推送。V1.1、求解器、共用數學核心、GUI 和跨模組介面未改動，涉及共用部分先討論。

單點輸入、四維 z、128 × 9 殘差 Decoder、電導權重 1、120 / 20 / 60 輪均沿用第十輪。E0 為 32 → 32，E2 為 128 → 64。原卡 20270211 與新卡 20270311 均已用過。新卡同設計電流差異分數 0.8104 → 0.8112，低壓跨導改善，高壓輸出電導退步。兩批各自的 792 次反相器測試中，兩側 E2 失敗 8 次，只有 PMOS 為 E2 失敗 7 次。失敗均涉及訓練種子 17 的 E2 PMOS。E0 與只加寬 NMOS 兩組都全數收斂。

保留 E0 作基準，E2 NMOS 搭 E0 PMOS 供後續比較。建議在新訓練種子檢查 0.7 V 的負電導與 1.65 V 反相器工作區，尚未決定部署組合。全專案 292 項測試通過，完整包解壓重評與本機 Jupyter `smoke` 通過。雲端 Colab、GPU、Drive、`full`、暫態及實測元件未驗證。訓練資料及權重另行打包。未見其他待提交變更或阻塞。

## 先前的 D16 電導擬合權重

**2026-12-31 · `compact-ml` · D16 × 2 電導擬合權重 1**

基準 `023a9d7`，程式 `c883666`。[第十輪報告](mos-cvae-d16-weight.md)、[八頁圖集](figures/cvae-d16-weight/D16-weight.pdf)、[Colab](../examples/mos_cvae/MOS_CVAE_D16_Weight.ipynb)及[驗證紀錄](DEVELOPMENT_STATUS.md#d16-電導擬合權重)。僅於 `compact-ml` 提交與推送。V1.1、求解器、共用數學核心、GUI、跨模組介面未改動，涉及共用部分先討論。

使用 `python -m examples.mos_cvae.d16_weight --root /tmp/d16-weight --seeds 17 18 19 --device cpu` 可重跑。新入口比較 D16 × 2 的 0.25 和 1，其他實驗維持原設定。各種子的新權重及評估資料另存 `wg1/`。三個種子、兩種極性均跑完 200 輪。原卡 1.8 V 輸出電導誤差中位數由 43.16% 降至 29.00%，新卡由 42.42% 降至 28.87%。原卡反相器未收斂從 3/792 降至 0/792。

原卡 0.7 V 轉移曲線的負輸出電導點從 201 增至 283 個，電容驗證損失中位數上升 7.03%。可先檢視 0.6875 至 1.375 V 閘極偏壓的負電導，再比較兩組的 C–V 曲線。尚未決定部署模型。20270211、20270221、20270301 測試資料均已使用。全專案 289 項測試通過，已驗證函數、導數、守恆、壓縮包重評及本機 Jupyter `smoke`。雲端 Colab、GPU、Drive、`full` 與暫態電路未驗證。權重及訓練資料另行打包，未見其他待提交變更或阻塞。

## 先前的 D16 三階段訓練加倍

**2026-12-31 · `compact-ml` · D16 三階段訓練加倍**

基準 `0b67e51`，程式 `96bf31f`。[第九輪報告](mos-cvae-d16-epochs.md)、[六頁圖集](figures/cvae-d16-epochs/D16-epochs.pdf)、[Colab](../examples/mos_cvae/MOS_CVAE_D16_Epochs.ipynb)及[驗證紀錄](DEVELOPMENT_STATUS.md#d16-三階段訓練加倍)。僅在 `compact-ml` 提交與推送。V1.1、共用數學核心、求解器、GUI 及跨模組介面均未變更，涉及共用部分先討論。

保留 D16、M16，另訓練 `device16x2`。CPU `pilot` 種子 17、18、19 分極性共六個網路，120 / 20 / 60 輪，末段最佳驗證損失中位數由 0.05823 降至 0.01912。原卡與新卡電流誤差均約減半，八對反相器未收斂由 384 降至 3 次。固定汲極偏壓 1.8 V 的輸出電導誤差中位數仍超過 40%。兩批測試種子 20270211、20270221 都已用過，後續調參另留新卡。

目前尚未證實資料異質性是主因。若要判別分批影響，下一步可用相同 1,200 次更新對照 M16。若優先處理電性，先檢視 1.8 V 的輸出電導和 0.05 V 的跨導。尚未選定部署版。權重與訓練資料另打包，倉庫只收錄程式、圖表、紀錄和重跑方法。41 項 MOS 測試通過，已核對壓縮包重新評估結果、30 組導數與守恆及本機 Jupyter `smoke`。雲端 Colab、GPU、Drive、`full` 及正式電路整合未驗證。未見其他待提交變更或阻塞。

## 先前的 CVAE 同顆元件分批

**2026-12-31 · `compact-ml` · 同一顆元件的 16 個工作點**

基準 `d8cf70a`，程式 `dc7be4f`。[第八輪報告](mos-cvae-device-batch.md)、[圖集](figures/cvae-device-batch/report.pdf)、[Colab](../examples/mos_cvae/MOS_CVAE_Device_Batch.ipynb)及[驗證紀錄](DEVELOPMENT_STATUS.md#cvae-同顆元件的-16-個工作點)。CPU `pilot` 三個種子、38 項 MOS 測試、108 組導數與守恆檢查、本機 Jupyter `smoke` 完成。僅在 `compact-ml` 提交與推送。保持 V1.1、共用數學核心、GUI、求解器與跨模組介面原狀，涉及共用部分先討論。

每批 16 筆各自編碼，未知製程參數未供訓練。寬域監督下，混合 16 顆 M16 和同一顆 16 點 D16 的掃描電流誤差為 2.14%、4.36%，掃描差異分數為 0.597、0.348，八對反相器各 792 次失敗 51、384 次。同點重建由 M1 的 10.04% 降至 D1 的 8.50%。保留混合元件配寬域監督作研究基準，未決定部署模型。

建議下一步凍結 M16，比較單點和同顆多點的後驗估計，並看同顆波動和元件間差異能否同時改善。本輪未共用 z，未做跨列一致性訓練。測試種子 20270211 已看過，後續調整另留新卡。原始圖集與 Colab 預設只計第一對，八對見 `pair_trials.csv`。未重跑全專案測試，雲端 Colab、GPU、Drive、`full`、真實製程及正式電路整合未驗證。未見其他待提交變更或阻塞。

## 先前的 CVAE 五種訓練方法

**2026-12-30 · `compact-ml` · 五種 E 訓練方法比較**

基準 `5a8b644`，程式 `4a0e720`。[第七輪報告](mos-cvae-variation.md)、[圖集](figures/cvae-variation/report.pdf)、[Colab](../examples/mos_cvae/MOS_CVAE_Variation.ipynb)及[驗證紀錄](DEVELOPMENT_STATUS.md#cvae-五種方法與組內變異損失)。CPU `pilot` 三個種子完成，34 項 MOS 測試、90 組導數與守恆、本機 Jupyter `smoke` 通過。V1.1、求解器、GUI、共用數學核心及跨模組介面保持原狀。未見其他待提交變更或阻塞。提交推送限 `compact-ml`，涉及共用核心、GUI 或跨模組介面先討論。

建議保留原版 E 及同批共用偏壓的 E_batch，兩者監督 16 筆異點。八對反相器失敗 67/792、12/792，原版失敗集中種子 19。共用同點重建額外加入組內電流偏差損失後，掃描變異分數由 0.405 降為 0.040，失敗由 0 增至 198 次，暫不採用。未加入混合監督，未決定部署模型。

下一步可比較切換區局部斜率和初始點敏感性。新測試種子 20270201 已看過，後續調整另留新卡。先讀 `pairing.json`、`seeds.csv` 和 `pair_trials.csv`，圖集與 Colab 預設只報第一對。未重跑全專案測試，雲端 Colab、GPU、Drive、`full`、真實製程與實際電路整合未驗證。

## 先前的 CVAE 同批共用觀測偏壓

**2026-12-30 · `compact-ml` · 每批 16 顆共用觀測偏壓**

基準 `e44aa5f`，程式 `c7918d0`。[第六輪報告](mos-cvae-batch-bias.md)、[圖集](figures/cvae-batch-bias/report.pdf)、[Colab](../examples/mos_cvae/MOS_CVAE_Batch_Bias.ipynb)及[驗證紀錄](DEVELOPMENT_STATUS.md#cvae-同批共用觀測偏壓)。三種子 CPU `pilot`、277 項測試、144 組導數與守恆檢查、本機 Jupyter `smoke` 完成。保留 V1.1、共用數學核心、GUI、求解器及跨模組介面。未見其他待提交變更或阻塞。提交推送限 `compact-ml`，共用數學核心、GUI 或跨模組介面先討論。

同極性元件先洗牌，每批隨機抽一個偏壓，各顆用自己的電流。原版 16 筆異點監督的 E16 從逐顆改成同批抽點，掃描差異分數中位數由 0.520 降到 0.417。E1 同點重建的差異分數由 0.313 升到 0.371，但電流誤差也變大。兩者從單次隨機 z 讀回電流的分數在三個種子都下降。未加入混合損失，未決定部署模型。GPU、雲端 Colab、Drive、`full`、真實製程及多對反相器仍待驗證。

建議保留逐顆 E16 作對照。若下一步檢驗模型有沒有直接利用批內差異，可固定抽樣方式，單獨比較是否加入同尺寸、同偏壓的中心化電流偏差損失。尚未實作。測試種子 20270121 已看過，新設計需另留測試卡。收到 ZIP 可讀 `revision.txt`、`pairing.json`、`first_batch.csv`、`seeds.csv`、`readouts.csv` 及 `dc_trials.csv`。

## 先前的 CVAE 同點與異點訓練

**2026-12-30 · `compact-ml` · Decoder 在同一個工作點重建**

基準 `f936508`，程式 `4dccf8c`。[第五輪報告](mos-cvae-same-bias.md)、[圖集](figures/cvae-same-bias/report.pdf)、[Colab](../examples/mos_cvae/MOS_CVAE_Same_Bias.ipynb)與[驗證紀錄](DEVELOPMENT_STATUS.md#cvae-同點與異點訓練)。完成三種子 CPU `pilot`、273 項測試、108 組導數與守恆檢查、本機 Jupyter `smoke`。未修改 V1.1、共用數學核心、GUI、求解器或跨模組介面。未見其他待提交變更或執行阻塞。提交推送限 `compact-ml`，共用核心、GUI 或跨模組介面需先討論。

Encoder 對每顆每輪抽一筆電流與條件。Decoder 在同點或另一點學習，兩組更新次數及監督點數一致。E 採用訓練族群的標準化，同點的原點差異分數中位數 0.370，異點為 0.092。固定後驗掃描電流誤差為 11.43%、10.46%，原版 E 每次監督 16 筆達 2.65%。負電導、先驗散布與種子間差異仍大。尚未決定部署方案。雲端 Colab、GPU、Drive、`full`、真實製程與本輪多對電路未驗證。

建議保留原版 E 對照，下一步可測同點 1 筆加原有異點 15 筆，共用相同的 15 筆及觀測。測試種子 20270111 已看過，後續調整使用訓練／驗證集，另留新卡做驗收。收到新結果時先查 `revision.txt`、`pairing.json`、`seeds.csv`、`grid.csv` 與 `dc_trials.csv`。

## 先前的 CVAE 單點與多點觀測

**2026-12-30 · `compact-ml` · CVAE 的單點與多點觀測**

基準 `a36fe45`，程式 `6bd6bf6`。[第四輪報告](mos-cvae-observation.md)、[七頁圖集](figures/cvae-observation/report.pdf)、[Colab](../examples/mos_cvae/MOS_CVAE_Observation.ipynb)和[驗證紀錄](DEVELOPMENT_STATUS.md#cvae-單點與多點觀測)已整理。CPU 三種子 `pilot`，269 項測試與本機 Jupyter `smoke` 通過。未修改 V1.1、共用數學核心、GUI、元件求解器或跨模組介面。未見其他待提交變更。提交推送限 `compact-ml`，涉及共用數學核心、GUI 或跨模組介面先討論。

同設計未知變異不輸入模型。C 使用 16 筆電流，電流 NRMSE 2.34%，同尺寸差異分數 0.506。看到首個種子結果後追加的 E 用族群標準化的一筆電流和偏壓達 0.481，種子 19 反相器有 9 個輸入未收斂。C 和 D 在單一對元件上皆收斂，仍有負電導、高閘壓跨導趨勢偏差、先驗散布過大。尚未選定部署架構。GPU、Drive、雲端 Colab、`full`、真實量測和多對電路未驗證。

建議延續 C 作對照，在訓練與驗證卡比較一點與互補的兩點量測。測試種子 20270103 已看過，只作診斷。凍結設定後另取新卡，分開看同尺寸差異及先驗生成。收到 ZIP 優先看 `revision.txt`、`observation.json`、`seeds.csv`、`anchors.csv` 與 `dc_trials.csv`。

## 先前的 CVAE 深度與殘差實驗

**2026-12-29 · `compact-ml` · G1–G6 深度與殘差實驗**

基準 `0754061`，實驗程式 `089f30f`。[第三輪報告](mos-cvae-depth.md)、[八頁圖集](figures/cvae-depth/report.pdf)、[Colab](../examples/mos_cvae/MOS_CVAE_Depth.ipynb)及[驗證紀錄](DEVELOPMENT_STATUS.md#cvae-深度與殘差連接)已整理。共 36 項測試、三種子 CPU `pilot` 和本機 Jupyter `smoke`。未修改緊湊模型、共用數學核心、GUI、求解器或跨模組介面。未見其他待提交變更。提交與推送限 `compact-ml`，涉及共用核心、GUI 或跨模組介面先討論。

G1（128 × 5）為指定對照。G6（128 × 9 殘差）整體電性較佳，但高閘壓端 $g_m$ 趨勢仍可能錯誤，反相器 DC 有 3/99 失敗。G5 在同一對元件 0/99 失敗。全部仍有負電導與先驗散布偏大，尚未選定部署模型。下一步可先在訓練與驗證卡測 $|V_{GS}|$ 從 2.2 到 3.3 V 的斜率，另檢查基板短接的切換區。若調整抽樣或損失，請使用新保留資料驗收。尚未實測 GPU、Drive、`full` 或本輪多對電路驗收。收到 ZIP 可先讀 `revision.txt`、`seeds.csv`、`depth.json` 和 `dc_trials.csv`。

## 先前的分極性與單調性實驗

**2026-12-29 · `compact-ml` · 分開訓練與反相器收斂**

基準 `5219306`，第二輪實驗程式 `f1ba537`。[報告](mos-cvae-split.md)與[新版 Colab](../examples/mos_cvae/MOS_CVAE_Split.ipynb)比較混合 A、分開 B、加電導約束 C、再剪枝 D。[31 項測試與三種子 CPU 結果](DEVELOPMENT_STATUS.md#分開訓練與單調性約束)已核實。原始 V1.1 保留。Newton 追蹤只使用獨立測試台的元件與節點量，沒有修改求解器、共用核心、GUI 或跨模組介面。未見其他待提交變更。

目前以 C 作研究對照。三種子、八對反相器、33 點共 792 次 DC 求解，C 仍有 32 次失敗。種子 18、第 0 對、輸入索引 16 可重現兩點往返。未達部署條件。下一步在訓練與驗證集檢查基板短接時的切換區、斜率、電荷與先驗散布，保留獨立資料作評估。尚未實測 Colab GPU、Drive 或 `full`，完整電路驗收與參數選擇未定。若收到訓練 ZIP，先查 `study.json`、`by_polarity.csv`、`pair_trials.csv` 及失敗點的 `newton.csv`。提交推送仍限 `compact-ml`，涉及共用數學核心、GUI 或跨模組介面先討論。

## 先前的 CVAE 首輪評估

**2026-12-29 · `compact-ml` · MOSFET CVAE 首輪評估**

基準 `f0e2987`，實驗程式 `0c86d92`。[Colab](../examples/mos_cvae/MOS_CVAE.ipynb)固定從這個版本下載必要檔案。[使用說明與結果](mos-cvae.md)整理參數、條件、端點、損失、剪枝和圖表。現有 V1.1 本徵卡產生資料，Dense 和 Taylor 共用起點。沒有修改 GUI、共用數學核心、求解器或跨模組介面。未見其他待併入變更。提交和推送限 `compact-ml`。

[27 項測試、三組 CPU pilot 與筆記本](DEVELOPMENT_STATUS.md#cvae-和-taylor-gate-首輪試驗)已執行。兩組都有負電導、先驗散布過寬及反相器不收斂案例。電路使用仍受阻，未定案模型或製程參數。尚未跑實體 GPU、Drive 續訓、full 訓練及多對電路驗收。使用者預計自行在 Colab 訓練。收到 ZIP 後，先核對 `config.json`、`history.csv` 的分設計後驗統計、`prior_errors.csv`、`screen.csv` 和 `inverter.csv`。建議先以 Dense 排查先驗與後驗錯位及弱反轉斜率，再試剪枝。使用新的獨立資料驗證修改。

## 先前的教材合編

**2026-12-27 · `compact-ml` · 緊湊模型與神經網路**

以 `746ce39` 為基準。完成[緊湊模型教材合編](../參考用/other/MOSFET-compact-model-handbook.pdf)，主文 32 頁由四端公式推回物理假設與數值方法，另附五冊原稿。第 22–28 頁收錄 `device-solver@bb9b2d0` 自洽 PB 候選模型與長通道對照，V1.1 基準保持原式。已核對 [PDF、V1 的 20 項測試、PB 的 11 項測試與保存資料重算](DEVELOPMENT_STATUS.md#緊湊模型教材合編)。僅交付教材、建置工具與文件。未改求解器、共用核心、GUI 或跨模組介面。未見其他待併入變更或環境阻塞。

下一步仍可審閱方案 B 首輪範圍。若要採用 PB，先區分固定遷移率與含表面散射的資料，另驗證端電荷偏導及適用偏壓，再討論是否換用新電荷式。尚未決定替換預設模型或調整訓練資料。提交與推送限 `compact-ml`，共用數學核心、GUI 或跨模組介面修改前先與專案負責人討論。

## 先前的方案 B 設計

以 `a26222b` 為基準。[方案 B 已選定](decisions/scientific/SDR-0003-variation.md#全連接-vae-與電路模擬)。由全連接 VAE 的解碼器直接求端電流與電荷，緊湊模型提供未老化的訓練資料和比較基準。保留[老化理論與傳統等效電路](decisions/scientific/SDR-0003-variation.md#老化研究與神經網路訓練資料)研究，待初期驗證後再修改與重新訓練網路。

本次僅修改文件。[設計草案](superpowers/specs/2026-12-27-mosfet-vae-design.md)提議先驗證本徵通道，用固定的元件潛在向量與源汲對稱的守恆輸出層。已核對[576 個緊湊模型工作點、反相器及 20 項測試](DEVELOPMENT_STATUS.md#方案-b-的本徵元件基準)。下一步審閱首輪範圍和驗收條件，再規劃實作。尚未產生訓練集、訓練網路或串接共用電路。實際製程分布仍需獨立資料。無其他待併入變更或已知環境阻塞。提交與推送限 `compact-ml`，共用數學核心、GUI 和跨模組介面若需修改，先與專案負責人討論。

## 先前的緊湊模型進度

以 `6665946` 為基準。依本次範圍完成 [V1.0 與 V1.1 研究版](compact-v1.md)。[四端 MOS](../examples/bsim3_compare/compact.py)整合局部輸運、平滑有效長度、Ward–Dutton、PMOS、溫度及寄生支路。[獨立電路算例](../examples/bsim3_compare/bench.py)用同一組電流與電荷驗證 DC、AC 和後向 Euler。[248 項回歸、BSIM3、二維 NMOS 及反相器結果](DEVELOPMENT_STATUS.md#緊湊模型-v10-與-v11)已核對。無其他待併入變更或已知環境阻塞。

V1.0 與 V1.1 交付時未改共用核心、GUI、元件求解器或跨模組介面。專案共用電路與四端 MOS 的串接須先討論，二維結果目前來自獨立 DEVSIM 算例。

`clm=50e-9` m/V 是依輸出電導選出的示範值。基板跨導和閘汲電荷偏導仍有明顯落差，溫度及漏電未校準。若接續校準，先在相同邊界及輸運假設下比對 $L=0.55$ μm 二維低汲壓電流，再查 $L=1.8$ μm、$V_{SB}=2$ V 的 $g_{mb}$ 和分布電荷。先前兩區域算例保留給物理對照。

以 `2ca5962` 為基準。[兩區域交界](compact-tail.md)完成指定末段長度下的電流、四端電荷、隱式偏導、零長度極限及斜率反例。[228 項回歸與偏壓掃描](DEVELOPMENT_STATUS.md#兩區域交界與端點光滑性)已驗證。快速模型、共用核心、GUI、元件求解器和跨模組介面未改。無其他待併入變更或已知環境阻塞。

保留 `local_slope` 和原有 DIBL、D-Avg、`rho_d=1`、$F=1$。`tail` 是離線試算。平方根啟動會造成偏導跳變，式（472）光滑長度仍有兩個負電導點。下一步查這兩點固定偏壓下電流對長度的負偏導，分開檢查末段曲率與擴散假設。待二維電流分布可用再辨認收集區。CLM 和交界條件未定，未測完整電路與暫態。

以 `b9bb8d2` 為基準。[汲端接面與夾止區](compact-junction.md)已完成接面通量條件、熱平衡輸運對照、四端電荷及一階偏導，並和 BSIM3 比較。[219 項回歸與網格及偏壓掃描](DEVELOPMENT_STATUS.md#汲端接面與夾止區)通過。原快速模型、元件求解器、共用核心、GUI 和跨模組介面未改。無其他待併入變更或已知阻塞。

保留 `local_slope`、D-Avg、`rho_d=1`、既有 DIBL 和 $F=1$。`junction` 只供離線研究。接面耦合讓 C 的電導對汲壓恢復敏感，仍無法解釋反偏下的轉折位移。式（459–460）指出單靠表面反轉電荷解讀汲端電流的限制。下一步分開檢查閘下與接面收集區，待二維元件結果可用，先對照 C 最後 10–20 nm 的電流隨深度分布和超額電子量。接面參數、CLM 和高場擴散未定，完整電路與暫態未測。

以 `609c8a4` 為基準。[通道橫向電通量](compact-lateral.md)已完成一維聯立試算、端點偏導與電荷、獨立汲端擾動、基板遷移率與源汲電阻對照。[210 項回歸和正反向掃描](DEVELOPMENT_STATUS.md#通道橫向電通量與端點響應)通過。未改原模型、共用核心、GUI、跨模組介面或元件求解器。沒有其他待併入變更或已知阻塞。

保留 `local_slope`、D-Avg、`rho_d=1`、既有 DIBL 和 $F=1$ 作基準。`lateral` 只作離線對照。固定原端點時 C 的 $g_{ds}$ 仍受限，單改通道內部無法補足。下一步先以式（445–447）檢查汲端接面至閘下的電位傳遞，避免把逐點反解值當成參數。待元件模擬可用時，分開比對電子準費米電位、表面電位、反轉電荷與端點通量。未定正式 CLM、接面邊界或製程參數，完整電路與暫態未測。

以 `beeb682` 為基準。[漸變通道近似檢查](compact-gradual.md)完成二維 Poisson 殘差推導、汲端截面圖及 20 條 BSIM3 曲線比較。[198 項回歸及三組掃描](DEVELOPMENT_STATUS.md#漸變通道近似與汲端曲率)通過。未修改原輸運式、元件求解器、共用核心、GUI 或跨模組介面。無已知阻塞或其他待併入變更。

維持 `rho_d=1`、D-Avg、既有 DIBL 和 $F=1$。曲率比限於檢查一維假設，不能直接當作 CLM 開關或電流誤差。下一步可在 C 所在曲線的 0.412 V 前後及低汲壓，分開檢查基板偏壓對遷移率、源汲串聯電阻和 $g_{mb}/g_m$ 的影響。待元件模擬可用時比對 A、B、C 的局部電通量、反轉電荷斜率與源端能障。尚未選定有限偏壓的 CLM 公式或製程參數，完整電路與暫態未測。

以 `7f71465` 為基準。[通道縮短與能障降低](compact-clm.md)完成一階推導、四端電荷檢查和 20 條 BSIM3 示範曲線比較。[192 項回歸及偏壓掃描](DEVELOPMENT_STATUS.md#通道縮短和能障降低的電荷檢查)通過。只改緊湊模型研究算例、測試及文件，未動共用數學核心、GUI、跨模組介面或元件求解器。無已知阻塞或其他待併入變更。

沿用 `rho_d=1`、D-Avg、既有 DIBL 和 $F=1$。逐點解僅供診斷，沒有選定有限偏壓的 CLM 公式或製程參數。下一步可檢查長通道 A、B 之間的轉折與沿程靜電假設。待 MOSFET 元件模擬可用，依[三方比對規劃](compact-clm.md#日後用-mosfet-元件模擬做三方比對)先檢查短通道 C 的反轉電荷斜率與源端能障，再回看未採用的推導。尚無元件模擬結果，完整電路與暫態未測。

以 `a83577d` 為基準。[高場擴散試算](compact-diffusion.md)完成三組 $\rho_D$ 的電流、電荷、偏導與局部電場比較。[183 項回歸、偏壓掃描及負載線](DEVELOPMENT_STATUS.md#局部高場擴散與汲端電場)通過。未改動共用數學核心、GUI 或跨模組介面。無已知阻塞或待併入的其他變更。

維持 `rho_d=1` 作基準，0.5 和 0.25 作對照，三組均缺製程校準。場相依對照用 48 點換元與 384 點原座標。仍取 $F=1$。下一步可分開檢查 CLM 與能障修正對局部場、電流及儲存電荷的影響，先核對零汲壓、源汲互換和四端偏導。式（419）的跨距僅作診斷。正式選式、完整電路及暫態未定。

以 `481015f` 為基準。[局部式積分成本](compact-quadrature.md)已比較原座標、32 點換元和純直流路徑。[175 項測試、固定偏壓與 Sobol 掃描及負載線](DEVELOPMENT_STATUS.md#局部斜率的積分成本)通過。共用數學核心、GUI 與跨模組介面未改動。無已知阻塞或待併入的其他變更。

[研究建議](decisions/scientific/SDR-0003-variation.md#參考點與準靜態電荷)用 `local_slope.reduced` 算電流和準靜態電荷，用 `local_slope.dc` 算直流，保留 `evaluate(order=192)` 作數值對照。仍採 $F=1$。下次可在相同局部靜電下，依[式（359）](compact-saturation.md#只改高場擴散)分開檢查高場擴散對電流、電荷和端點偏導的影響，換物理方程後重驗求積誤差。CLM、能障修正與暫態仍未定案。

以 `cafc289` 為基準。[割線與局部耗盡斜率比較](compact-local-slope.md)已涵蓋電流、準靜態四端電荷、端點偏導、單節點負載線與計算成本。[169 項測試](DEVELOPMENT_STATUS.md#割線與局部耗盡斜率的電性比較)通過。兩個研究算例固定 $F=1$，未修改正式介面或共用核心。無已知阻塞或待併入的其他變更。

局部式消除割線與局部表面電位的落差，轉折區 $g_{ds}$ 的變化比電流明顯。[目前建議](decisions/scientific/SDR-0003-variation.md#參考點與準靜態電荷)用局部式作物理對照，保留割線作直流成本基準，正式模型未定。下一步可固定局部靜電，以 192 點為數值對照，檢查減少積分節點後的端點偏導與純直流成本。高場擴散、CLM 與能障的自洽處理、電路暫態仍待研究。

以 `1b806df` 為基準。[獨立研究算例](../examples/bsim3_compare/separated.py)和[式（393–403）](compact-ward-dutton.md)完成分離輸運核心電流與 Ward–Dutton 準靜態電荷的首輪驗證。[161 項測試、2,450 組換向掃描與 360 次直流負載線求解](DEVELOPMENT_STATUS.md#分離輸運與四端電荷)通過。未替換原模型，未動共用核心、GUI 或跨模組介面。無已知阻塞或待併入的其他變更。

本輪先取 $F=1$。割線與局部表面電位在長通道 2.1 V 的例子最多相差 23.50 mV。下次可固定端點與 D-Avg，比較割線和局部耗盡斜率的四端電荷與偏導，先看 $V_{DS}=0$、1.81、2.1 V。高場擴散的物理依據、輸出修正與通道分布的關係及電路暫態仍待驗證。依[選式原則](decisions/scientific/SDR-0003-variation.md#緊湊模型的選式原則)保留 BSIM3 對照，正式模型未定。

以 `91ea07d` 為基準，僅更新文件。已確認[緊湊模型的兩項選式原則](decisions/scientific/SDR-0003-variation.md#緊湊模型的選式原則)。BSIM3 用來比較電性，無須逐點吻合。[局部自動微分和既有回歸](DEVELOPMENT_STATUS.md#緊湊模型的選式與驗證)通過。未選定正式模型，無待併入的程式變更。

下次可先用[均勻摻雜與分離輸運](compact-saturation.md#分開漂移與擴散)作候選，固定參數，核對零汲壓、源汲換向和飽和交界的四端電流偏導，並記錄內部求根成本。端點電荷守恆與電路收斂仍待驗證。保留轉折位移差異及遷移率對反偏的影響作為研究問題。

以 `499a956` 為基準，僅更新文件與圖。[式（371–392）](compact-vertical.md)比較局部耗盡斜率、垂直非均勻摻雜與源端電荷匹配的均勻對照。非均勻主例改善 $g_{mb}$，卻增大電流誤差，十組高閘壓曲線的轉折位移方向仍與 BSIM3 相反。見[驗證紀錄](DEVELOPMENT_STATUS.md#垂直摻雜與轉折位移)與[研究取捨](decisions/scientific/SDR-0003-variation.md#垂直摻雜與轉折位移)。38 項回歸通過，無待併入的程式變更。

若重啟遷移率研究，可先在小而非零的 $V_{DS}$ 比較固定遷移率和 D-Avg 的 $g_{mb}/g_m$，另看零汲壓電導。將同一組端點電荷帶回[高場比較](compact-vertical.md#二十條輸出曲線)，再判斷遷移率對反偏的影響。式（385）的方向判準只適用隔離靜電的條件。

以 `289fef2` 為基準，本次只更新文件。已核對[短、長通道低電流偏差](DEVELOPMENT_STATUS.md#通道長度與低電流偏差)，並[保留基板效應係數隨長度變化的式（245）](decisions/scientific/SDR-0003-variation.md#保留通道長度對基板效應的影響)。若重啟此題，先釐清正規化電荷參考點與閘壓的關係，再與直接調整參考閘壓的式（234）分開比較。式（234）、（245）均未納入程式，無待併入的程式變更。

[選式原則](decisions/scientific/SDR-0003-variation.md#緊湊模型的選式原則)以簡單形式取得接近 BSIM3 的端點電性為目標，誤差門檻與正式模型待定。[平均與局部垂直場試算](DEVELOPMENT_STATUS.md#平均與局部垂直場的直流試算)各自重估參數後，兩式的直流表現接近，尚未加入程式。

接續 `b524ee9` 的[選式原則](decisions/scientific/SDR-0003-variation.md#緊湊模型的選式原則)。先讀[第 5 冊](../參考用/other/MOSFET-compact-model-notes-05.pdf)第 2、5、6 頁與[實驗報告](bsim3-body.md)。保留[長通道 A](bsim3-comparison.md)及[四項直流修正 B](bsim3-dc.md)，新增可選的非線性耗盡模型 C，含四端電流偏導。以 `python3 -B -W error -m examples.bsim3_compare --body --output /tmp/bsim3-body` 重跑。新資料在 `body/`，原輸出及 `dc/` 保留。第 3 冊的電荷分配比仍要篩選 `bsim_partition_resolved`。測試 153 項及互動圖 5 項通過，詳見[進度](DEVELOPMENT_STATUS.md#緊湊模型與神經網路)。無已知待併入變更，提交與推送狀態以 Git 為準。

C 對大反偏較準，但基板接地時多數保留曲線的電流誤差增加。建議下一步用第二冊第 20 頁的垂直靜電基準，分開檢查等效厚度與參考表面電位，保留小反偏和基板接地曲線以衡量代價。B 的 CLM 長度縮放與 DIBL 可辨識性仍待驗證。現有比較限 ngspice 44.2 內建 BSIM3v3.3.0 示範卡，缺少對應量測。負載線是單節點直流檢查。C 限正表面電位，修正後的動態電荷、多節點及暫態尚未驗證。[SDR-0003](decisions/scientific/SDR-0003-variation.md) 尚未選定正式模型、VAE 或 PINN 架構。非平衡電荷的準費米電位假設及「偏電荷」原意仍待釐清。

只在 `compact-ml` 提交及推送。元件求解器由 `device-solver` 另行開發，修改共用數學核心、GUI 或跨模組介面前先與負責人討論。以下為原開發線的歷史交接。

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
