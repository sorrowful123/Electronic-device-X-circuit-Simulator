# Electronic-device-X-circuit-Simulator

研究半導體元件、電路與製程變異的耦合模擬。目前可在 CPU 上執行[二維 nMOS](#二維-nmos)、[二維 MOS 電容](#二維-mos-電容)、[一維 MOS 電容](#一維-mos-電容)、[二維矽 PN 接面](#二維矽-pn-接面)、[二維靜電與 CAD](#二維靜電與-cad)、[電路 DC 與暫態](#電路-dc-與暫態)、[一維矽 PN 接面](#一維矽-pn-接面)及一維 Poisson 求解。各路徑共用稀疏線性求解入口。[嵌套式 DC 實驗](#nmos-串聯電阻的嵌套式-dc-實驗)已能求解單顆 nMOS 與電阻的工作點。

開發元件與電路模擬器請選擇 `device-solver` 分支，從 [AGENTS.md](AGENTS.md) 開始。外部 Skill 可替換，沒有外掛也可直接讀取文件。

- [最新交接](docs/DEVELOPMENT_HANDOFF.md) · [里程碑](docs/DEVELOPMENT_STATUS.md#里程碑) · [M2 後續研究提案](docs/DEVELOPMENT_STATUS.md#m2-後續研究提案) · [進度與驗證指令](docs/DEVELOPMENT_STATUS.md)
- [專案概觀](docs/PROJECT_OVERVIEW.md) · [架構](docs/ARCHITECTURE.md) · [技術與學術決策](docs/decisions/README.md)
- [半導體元件求解流程與方法表](docs/DEVICE_SOLVER_GUIDE.md) · [注意事項與驗證紀錄](docs/decisions/scientific/SDR-0012-device-checks.md)
- [參考用資料夾](參考用/)　上傳程式或文件時，在 GitHub 的 `work` 分支選擇主題資料夾，再點 **Add file → Upload files**。

[雙層平板範例](#用雙層介電質平板驗證二維網格)可讀取二維繪圖匯出的網格，驗證電場與介面電荷。[鏡像法範例](#用鏡像法檢查畫布大小)可比較網格間距和接地外框對電容、電場的影響。

## 二維 nMOS

以 NumPy、SciPy 求解平面四端 nMOS。閘長 0.5 或 1 µm，源極與基板接地，汲壓 0 或 50 mV。先重跑 32 個代表點，核對[已保存的基準](tests/data/nmos-v1.json)。以下指令在專案根目錄執行，輸出請選新目錄。

```sh
python3 -B -m examples.nmos /tmp/nmos-quick --quick --jobs 2
python3 -B -m examples.nmos_compare tests/data/nmos-v1.json /tmp/nmos-quick/nmos.json --quick
```

完整掃描含兩級網格共 200 點。開啟 `/tmp/nmos/nmos.html` 可切換閘壓、查看通道剖面，並載入另一份結果 JSON 逐點比較。HTML 使用預先求出的資料。比對工具另檢查接觸電流、中央截面、電位、載子和守恆條件，失敗傳回非零退出碼。

```sh
python3 -B -m examples.nmos /tmp/nmos --jobs 2
python3 -B -m examples.nmos_compare tests/data/nmos-v1.json /tmp/nmos/nmos.json
python3 -B -m examples.nmos_report /tmp/nmos
```

[如何替換線性解法](docs/ARCHITECTURE.md#二維-nmos) · [網格與電流結果](docs/DEVELOPMENT_STATUS.md#二維-nmos) · [模型與驗證限制](docs/decisions/scientific/SDR-0015-nmos.md)

### 四端直流微分電導

在同一網格與收斂工作點比較[四種導數算法](docs/decisions/scientific/SDR-0015-nmos.md#四端直流微分電導)。每次呼叫 `solve` 都用絕對電壓，省略的源極和基板預設接地。

```python
from device.nmos import NMOS
from device.nmos_dc import TERMINALS, conductance

d = NMOS(length_um=.5, level=2)
p = d.solve(d.equilibrium(.9), gate=.9, drain=.025, source=0., body=0.)
print(TERMINALS, p.currents)  # D, S, B, G，流入為正，A/m
for method, h in (("direct", None), ("adjoint", None),
                  ("central", 5e-5), ("polynomial", 5e-4)):
    G = conductance(p, method=method, step=h)  # S/m，h 用 V
    print(method, G[0])  # 汲電流對四個端電壓的偏導
```

矩陣每列是電流輸出，每欄是電壓擾動。`G[0,0]`、`G[0,3]`、`G[0,2]` 分別為 gds、gm、gmb。乘上垂直剖面的元件寬度（m）後得到 A 與 S。這是低汲壓 DC 實驗，尚未提供端點電荷及電容。

### 5 µm 長通道與緊湊模型對照

用[共用參數和換算表](docs/nmos-long.md)建立獨立的 5 µm × 20 µm 長通道算例。比較固定遷移率和由二維電荷估計的垂直場退化，保留原本兩種閘長的 v1 基準。參考數據已隨附，無須切換分支。

```sh
python3 -B -m examples.nmos_long --single
python3 -B -m examples.nmos_long --level 2 > long.csv
```

### nMOS 串聯電阻的嵌套式 DC 實驗

50 mV 電源經電阻接到汲極，閘壓固定，源極與基板接地。下列指令用 0.5 µm 閘長、1 µm 寬度與 20 kΩ 負載，從兩個起點各求一次工作點。寬度用 m，電阻用 Ω，偏壓用 V。

```sh
python3 -B -m examples.nmos_load --level 2 --gate .9 --load 20000 --width 1e-6
python3 -B -m examples.nmos_load --level 2 --gate .9 --initial .05 --method adjoint
```

[範例](examples/nmos_load.py)列出每次試算的汲壓、汲電流、電導、KCL 殘差與下一步修正。電路先用 MNA 計算給定電流下的負載電壓，外層 Newton 再以 `1 + R gds` 更新汲壓。另從平衡態獨立重算電流，用 Brent 法驗證交點。兩條路徑的汲壓相差超過 10 pV 時，程式會回報失敗。此例只處理單一自由汲極，無需載入其他分支。

`--initial` 指外層電路的起始汲壓。`--seed previous` 預設沿用前次 TCAD 解，`--seed equilibrium` 每次從平衡態重算。極高阻抗下可比較兩種策略，例如 `python3 -B -m examples.nmos_load --gate 1.2 --load 1e12 --initial .05 --seed equilibrium`。[實驗紀錄](docs/DEVELOPMENT_STATUS.md#嵌套式-dc-負載線)包含未收斂案例。替換模型時用雙精度回傳 A、S，並檢查導數與電流一致。負載與元件斜率近乎抵銷時，單靠殘差無法保證電壓精度。

## 二維 MOS 電容

### 在瀏覽器內逐步求解

```sh
python3 -B -m examples.mos_live /tmp/MOS-Solver.html
```

只要把輸出的 `MOS-Solver.html` 傳給對方，下載後用允許 JavaScript 的瀏覽器開啟即可。頁面可離線計算，使用者不需安裝 Python。閘壓可用方向鍵每次調整 1 mV，另可切換閘長與網格。點剖面取樣，從「組裝方程」查看節點殘差，切到「矩陣係數」核對 Jacobian 的一列。點「回溯示範」直接查看縮小步長的過程，或用「平帶 0 V」驗證零電荷時的微分電容。各步都能展開實際執行的程式碼。

首次載入會計算當前解並在標準網格上掃描 35 點。切換幾何或網格後，按「掃描 35 點」重建曲線。精細網格所需時間與裝置效能有關。右上角可下載當前解、收斂歷程和已完成的掃描數據。見[計算原理](docs/ARCHITECTURE.md#瀏覽器內的-mos-求解展示)與[跨語言驗證](docs/DEVELOPMENT_STATUS.md#瀏覽器內的-mos-求解展示)。

### 比較三種閘長的既有掃描結果

執行[有限閘極實驗](examples/mos2d.py)，用瀏覽器開啟輸出目錄中的 `mos2d.html`。在同一張網格切換 2、1、0.5 µm 的閘極，拖動閘壓，點剖面選垂直取樣位置。建議先選 0.5 µm，再比較 +0.675 V 與 +0.900 V 的面電容。「右端放大」可查看金屬末端和矽表面的橫向電場。

```sh
python3 -B -m examples.mos2d /tmp/mos2d --refine
```

HTML 可單獨離線使用。`mos2d.json` 保存網格、各偏壓的電荷、電容與一維對照，`profiles.npz` 保存完整精度的二維電位。`--refine` 會加跑三個層級的閘極端點實驗。每個掃描點需二維與一維都成功。任一路失敗時記錄來源，同一閘長同方向後續點跳過，程式以非零狀態退出。詳見[場值與座標](docs/ARCHITECTURE.md#二維-mos-電容)與[驗證數據](docs/DEVELOPMENT_STATUS.md#二維-mos-電容)。

## 一維 MOS 電容

在倉庫根目錄執行[準靜態掃描](examples/mos.py)，用瀏覽器開啟輸出目錄的 `mos.html`。可單獨複製 HTML 離線使用。拖動閘壓或點選曲線，查看表面電位、電荷、電容、載子與電場。從 0 V 分向 −0.5 和 +1.2 V 掃描，共 69 點。

```sh
python3 -B -m examples.mos /tmp/mos
```

`mos.json` 的 `rows` 保留 512 段矽的主解與兩組對照，`refinement` 記錄四級網格的最大誤差。失敗點記錄原因，同向後續點跳過，程式以非零狀態退出。這個理想 P 型矽電容讓少數載子有時間達到平衡，只適合準靜態分析。見[模型與場值](docs/ARCHITECTURE.md#一維-mos-電容)和[交叉驗證](docs/DEVELOPMENT_STATUS.md#一維-mos-電容)。

## 二維矽 PN 接面

在倉庫根目錄執行[二維漂移擴散範例](examples/pn2d.py)。4 × 1 µm 矽片左 P 右 N，左端分別使用整邊和下半邊歐姆接觸，右端整邊接地。從熱平衡分開掃描到 −0.2 V 與 +0.4 V。預設開啟 SRH，可加 `--no-srh` 關閉。

```sh
python3 -B -m examples.pn2d --nx 40 --ny 10 > pn2d-rect.json
python3 -B -m examples.pn2d --nx 40 --ny 10 --triangles > pn2d-tri.json
```

兩個分段數都用正偶數。交錯三角網格要求 Δx ≥ Δy/2。讀取 `cases.full`、`cases.lower_half` 的 `status`。成功列的 `anode_A_m`、`cathode_A_m` 以流入元件為正，乘上出平面厚度（m）得到 A。接面截面電流 `cut_A_m` 沿 +x 為正。失敗列記錄原因，同方向後續點略過，程式以非零狀態退出。

這版是 Python 的固定網格、等溫穩態模型，尚未接上 CAD 操作介面。[求解與讀取場值](docs/ARCHITECTURE.md#二維矽漂移擴散) · [驗證數據](docs/DEVELOPMENT_STATUS.md#二維矽漂移擴散)

用 `python3 -B -W error -m tests.pn2d_convergence -v` 重跑[局部接觸的網格加密實驗](docs/DEVELOPMENT_STATUS.md#局部接觸的網格加密實驗)，分別查看端電流、固定取樣區平均值及接觸端點的垂直電流密度峰值。這組獨立測試會解到 320 × 80 分段，建議按實驗說明設定單執行緒。

## 二維靜電與一維 PN 的求解器比較

在倉庫根目錄執行[跨案例 CPU 實驗](examples/krylov_compare.py)，比較直接法、CG、BiCGSTAB 與 FGMRES。預條件器可選無、Jacobi 或 ILU。四個案例包含完整電極、局部電極和兩種 PN 網格。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B -W error -m examples.krylov_compare > krylov-comparison.json
```

逐組讀取 `cases` 中的 `status`。只有 `ok` 通過整個案例。`failed` 保留未達標原因與工作量，`skipped` 列出不適用原因。先比較相同案例的物理結果，再看 `work.matvecs` 和 `work.applications`。不同預條件器的建立與套用成本不同。[實測表](docs/DEVELOPMENT_STATUS.md#跨案例-krylov-比較)和 [Python 介面](docs/ARCHITECTURE.md#共用線性求解與時間積分)列出限制。GUI 與預設直接法維持原有行為。

## 一維 FGMRES 與預條件器重用

在 Colab 上傳[獨立筆記本](examples/M5-Krylov-Reuse.ipynb)，選 GPU 後「全部執行」。預設解一條 65,536 段的雙材料線，改變右半側介電率。圖上實心點是重建，空心點是重用。將 `threshold` 從 60 改為 50，觀察第 4 步是否提早重建，再看總迭代與正交化次數。無 GPU 時可完整跑 CPU 對照。

在倉庫根目錄也可執行下列指令。第一組固定材料交界，將 `--width` 改成 255 或 257 即可移動計算分界。第二組重現筆記本的預設規模。

```sh
OPENBLAS_NUM_THREADS=1 python3 -B -m examples.poisson_reuse --edges 4096 --width 256 --gpu off --out partition.json
OPENBLAS_NUM_THREADS=1 python3 -B -m examples.poisson_reuse --edges 65536 --width 4096 --threshold 60 --gpu auto --out m5-reuse.json
```

每組都用完整矩陣算通量，只有預條件器分區解局部問題。`always` 每步重建，`frozen` 僅建一次，`on_demand` 在上次迭代數達門檻時重建，重用失敗也會在當步重建重試一次。JSON 保留各次嘗試及失敗成本。未通過驗收回傳 1，指定 `--gpu required` 而無裝置時仍保存 CPU 報告並回傳 2。只有 `gpu.status` 為 `verified` 代表這組 GPU 結果全部通過。這個實驗以工作量比較，沒有量測加速比。詳見[數值與限制](docs/decisions/scientific/SDR-0011-m5-solvers.md#分區預條件器的重用實驗)。

若要研究同一個離散方程為何換個乘法寫法就會影響收斂，可另跑 [M5 的尺度化與殘差修正對照](docs/decisions/scientific/SDR-0011-m5-solvers.md#尺度化殘差修正與乘積捨入)。這份 CPU 實驗刻意保留未收斂的對照組。命令完成後，逐筆查看 JSON 的 `accepted`、`stages` 與 `failure`。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B -W error -m examples.poisson_scaling > m5-scaling.json
```

## 一維 Poisson 與 Ghost Cell

下載[互動圖解](prototypes/Device-Lab-ghost.html)後用瀏覽器開啟。每區選 4 點，按「寫回殘差」，比較 A 區的第 4 點與 B 區的第 5 點。橘色是鄰區的唯讀副本，紫色是接觸端。切換到 C 區看最後一區還有幾個有效頂點。再選「增加電荷」及「全域修正」，觀察第 5 點的電荷如何影響其他區塊。

在 [Colab 開啟實驗](https://colab.research.google.com/github/sorrowful123/Electronic-device-X-circuit-Simulator/blob/device-solver/examples/M5-Poisson-Ghost.ipynb)，或下載[單檔筆記本](examples/M5-Poisson-Ghost.ipynb)到 Colab 選「檔案 → 上傳筆記本」。選「執行階段 → 變更執行階段類型 → GPU」，再「全部執行」。同一條線分成 65,536、262,144 和 1,048,576 段，每次解一個問題。筆記本內含圖解和原始碼。完成後取得 `m5-ghost.json`，重跑會加編號。

也可在倉庫根目錄用 Python、NumPy 和 SciPy 重現。GPU 測試另需 NVIDIA CUDA 與相容的 CuPy。

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B -m examples.poisson_benchmark --gpu off --out m5-cpu.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B -m examples.poisson_benchmark --gpu required --out m5-ghost.json
```

第二條若無 GPU 或 CUDA 驗證失敗，保留可用結果並回傳狀態碼 2。只有 `gpu.status` 為 `measured` 才採用整份 GPU 比較。先看誤差，再分開比較 `stencils` 的局部殘差、`solve` 的純求解與 `total` 的含傳輸總時間。詳見[實驗與限制](docs/decisions/scientific/SDR-0010-poisson-gpu.md)。這條研究路徑獨立於正式 GUI。

## 二維靜電與 CAD

在倉庫根目錄用 Python 3、NumPy、SciPy 執行 `python3 -B -m gui`，開啟 [二維靜電工作台](http://127.0.0.1:3000/plane)。建議先體驗一次改網實驗。

1. 點 **計算電場**。預設 3 × 2 µm，下層 SiO₂、上層 Si₃N₄ 各厚 1 µm，底邊 0 V、頂邊 1 V，其餘外框絕緣。應得到約 68.154 pF/m。把滑鼠移到界面上下，觀察電場隨介電常數改變。
2. 點 **中央一半** 再計算。上電極改為 x = 0.75 至 2.25 µm，兩旁回到絕緣。依次選 62.5、31.25、15.625 nm，電容約為 61.596、61.390、61.286 pF/m。箭頭表示方向，電場用 V/m。詳見[數值對照](docs/decisions/scientific/SDR-0005-rectangular-poisson.md#m4-固定網格與局部電極)。
3. 在 **圖形參數** 選上電極直線，修改起終點後套用尺寸。也可以在 **邊界條件** 選中央的水平線，指定面電荷 0.00002 C/m²。全長 3 µm，積分即 60 pC/m。這時報告電荷收支，固定電荷會影響電極電荷，不能直接除以偏壓當電容。
4. **介電常數與固定電荷** 可逐區指定 εᵣ、ρ 及共用的高斯倍率。物理峰值是有符號倍率乘函數振幅，預設倍率 0 C/m³。用區域引用、x 下限、固定位置或跟隨區域設定作用範圍。「疊加源項」只控制預覽。
5. **儲存模型** 下載 `device-model.json`。重新開啟可編輯圖元和重建網格，載入成功會清空復原紀錄。模型保留繪製和填色順序、筆跡取樣尺寸、材料、源項、條件及格距。底圖與結果不寫入。**網格預覽 → 匯出網格** 只存該次格線和物理設定。可在 Python 用 `gui.plane.solve_plane(json.load(file))` 重算工作台的精確直邊網格。

自行繪圖時，請用水平或垂直 CAD 線和油漆桶，或實心矩形。整張畫布都要有介質，可指定空氣。矽須勾選視為固定介質，金屬請用電位線段表示。面電荷只能設在內部，至少要有一段已知電位。**保留幾何改範圍** 不縮放獨立線段。外框條件移位或帶條件線段被擦除時，請確認變更或復原。手繪、取樣、斜邊、圓弧可預覽，尚不能在此頁求解。精確網格上限 120000 格，請求和模型檔各限 2 MiB。

[Python 核心](device/plane.py)另接受貼合矩形域的非鈍角三角網格與混合單元，參見[接縫範例](tests/test_plane.py)。[離線繪圖原型](prototypes/Device-Lab-regions.html)仍可獨立開啟，物理倍率與求解需使用工作台。

## 一維矽 PN 接面

在倉庫根目錄用 Python 3、NumPy、SciPy 執行 `python3 -B -m gui`，用瀏覽器開啟 [PN 接面工作台](http://127.0.0.1:3000/pn)。頁面會先算熱平衡，再往負電壓及正電壓各掃一次。

1. **熱平衡**　保持預設兩側摻雜各 10²¹ m⁻³，在 0 V 看載子濃度和電場。兩端電位差 ψ右 − ψ左 約 0.595264 V，兩種載子的淨電流都為零。滑動探針或點剖面可讀值。電場與電流放在邊中點，電位和濃度放在頂點。切換時讀取最接近指定位置的樣本並顯示其實際位置。
2. **順偏**　點曲線上的 +0.4 V，此時電位差約 0.195264 V。切到電流密度，觀察電子、電洞和總和。左 P 右 N，傳統電流正方向往右。未指定截面積，因此 I–V 圖縱軸用 J（A/m²）。
3. **逆偏與復合**　點 −0.2 V，開啟 SRH 復合後按「執行偏壓掃描」。以 200 段為例，J 從約 −5.80×10⁻⁵ 變為 −2.55×10⁻⁴ A/m²。淨復合率負值代表淨產生。總電流密度應沿線不變。取消「對稱對數」可切回線性刻度。
4. **收斂檢查**　展開「掃描與收斂紀錄」查看迭代數、殘差、更新量和總電流密度最大差。補點與目標點分列。未收斂的電壓不提供電流。可匯出掃描 CSV 或含完整剖面和單位的 JSON。

GUI 可分別填受體與施體濃度 10²⁰ 至 10²² m⁻³，選 50、100、200、400 或 800 段。幾何固定為 4 µm、接面置中、理想歐姆接觸。300 K 矽、低場常數遷移率、Boltzmann 統計和 1 µs 中能隙 SRH 參數用於合成案例，未用實測資料校準。模型不含雪崩或穿隧。詳見[物理約定](docs/decisions/scientific/SDR-0002-pn.md)與[網格驗證](docs/DEVELOPMENT_STATUS.md#m3-一維矽-pn-接面)。

### 命令列與資料

```sh
python3 -B -W error -m examples.pn output/pn-off
python3 -B -W error -m examples.pn output/pn-on --segments 200 --na 1e21 --nd 1e21 --srh
python3 -B -W error -m tests.pn_convergence
```

前兩個命令各寫入 `pn.json`、`scan.csv`、`vertices.csv`、`edges.csv` 及可離線查看的 `iv.svg`。同目錄的同名檔會被覆寫。任一必要點失敗時仍保存診斷，程序以非零狀態退出。第三個命令驗證兩種模型的三組網格，可在最後加一個新的目錄路徑以保留六組報告。

```python
from device.pn import Junction
from device.pn_solver import sweep

for step in sweep(Junction(segments=200, srh=True)):
    if step.point is None:
        print(step.bias, step.message, step.retries)
    else:
        print(step.bias, step.point.density, step.point.spread, step.auxiliary)
```

## 電路圖編輯器

從倉庫根目錄執行 `python3 -B -m gui`，用瀏覽器開啟 [Circuit Lab](http://127.0.0.1:3000/circuit)。也能從一維 Poisson 頁面按「電路圖」。使用 Python、NumPy 與 SciPy，在本機求解，不需 PyTorch。

### 試跑半波整流

1. 開啟後按「執行模擬」。範例將 5 V 峰值、50 Hz 的正弦電源串接 100 Ω 與二極體，輸出接 1 kΩ 和 47 µF 並聯負載。
2. 預設 200 ms、步長 100 µs。查看最後 20 ms 的輸出電壓，峰對峰約 0.863 V。切換訊號到 `I · D1`，電流峰值約 0.01555 A。切換「完整時間」可觀察第一次充電。拖曳探針看數值，CSV 匯出整段時間。
3. 移除 C1 後重跑，比較沒有濾波時的漣波。用「復原」放回電容。`python3 -B -W error -m examples.rectifier` 可重跑[步長比較](docs/DEVELOPMENT_STATUS.md#半波整流與電路圖編輯器)。

### 選擇暫態積分法

在「模擬設定」選「暫態分析」，切換「積分方法」並重跑。JSON 保存選擇，未指定方法時採後向歐拉。狀態列的線性求解次數包含初始 DC、內部階段及收斂檢查，實際耗時也取決於矩陣規模與稀疏結構。

| 方法 | Python 的 method | 適用情形與注意事項 |
| --- | --- | --- |
| 後向歐拉 | `"be"` | 一階，適合先檢查電路。可能讓 LC 振盪過快衰減。 |
| 梯形法 | `"trap"` | 二階，適合低損耗共振。理想源直接約束儲能時先走一步 BE。切換後如有交替振鈴，請交叉比對 BDF2。 |
| 後向差分 | `"bdf2"` | 二階，適合快慢時間尺度並存的電路。首步使用 BE，後續利用兩步歷史。 |
| 隱式 RK | `"sdirk2"` | 二階，每步求解兩個隱式階段。適合檢查非線性暫態，會在步內另取樣電源。 |
| 自動 BDF1／2 | `"vsvo"` | 依儲能狀態的局部誤差自動改變步長和階數。可分開設定波形輸出間隔與內部步長上限。 |

可在 Python 呼叫 `net.transient(times, method="sdirk2")`。時間點以秒計，須嚴格遞增。各方法共用首點 DC，後續的 `point.method` 表示該步實際使用的方法。電源函數應依時間回傳固定值。前四種方法直接在指定時間格推進，請在轉折附近加密時間點，並用一半的步長檢查峰值及相位。

在專案根目錄執行 `python3 -B -m examples.transient_methods`，可重跑 [RC、LC 與整流對照](docs/DEVELOPMENT_STATUS.md#四種暫態積分法)。

### 試用 VSVO

1. 在預設半波整流電路選「自動 BDF1／2 · VSVO」。保留 200 ms、輸出間隔 100 µs、相對容差 10⁻⁵、內部步長上限留白，按「執行模擬」。最後 20 ms 的輸出漣波約 0.8653 V。
2. 選 `I · D1`，點波形或下方的步長圖，觀察導通前後的變化。紫點是一階，綠點是二階，橘叉代表這步未通過。縱軸是步長的對數刻度，橫軸是試步結束時間。切到「完整時間」可看全程統計。波形 CSV 只列指定輸出，試步 CSV 另列全程起訖秒數、步長、階數、歸一化誤差、接受或拒步原因及線性求解次數。
3. 改選 10⁻⁴ 或 10⁻⁶ 比較。GUI 將電壓與電流絕對容差設為相對容差數值的 1/10 V 及 1/1000 A。內部步長預設上限為模擬時長的 1/128。有正弦源時，即使手動指定也會限制在最短週期的 1/24 以內。
4. 在專案根目錄執行 `python3 -B -W error -m examples.vsvo`，重跑[整流與 LC 驗證](docs/DEVELOPMENT_STATUS.md#vsvo-自動步長與階數)。

```python
from examples.rectifier import rectifier

net = rectifier()
times = [k / 10000 for k in range(2001)]
run = net.vsvo(times, rtol=1e-5, atol_v=1e-6, atol_i=1e-8, max_step=1/1200)
print(len(run.points), run.accepted, run.rejected, run.linear_solves)
print(run.attempts[0])
```

只需波形可用 `net.transient(times, method="vsvo", max_step=1/1200)`。Python 可設 `first_step`、`min_step`、`max_step`（秒）、`max_attempts` 及 `breakpoints`。已知脈衝邊緣請按時間遞增列在區間內，例如 `breakpoints=[.004]`，求解器會走到該點並以一階重啟。任意電源函數的快速變化仍須配合適當的步長上限。輸出加密會額外求解，無法代替步長控制。局部容差也無法保證全程峰值或相位誤差。

### 畫圖和接線

- 按「清空畫布」，依序點左側元件和畫布。拖動元件，按 R 旋轉或 Del 刪除。拖曳空白處平移、滾輪縮放。選取元件後在屬性欄改數值，使用標示的 SI 單位，例如 47 µF 填 `47e-6`。
- 依序點兩個接腳或直接拖接，靠近時吸附。從接腳點到線段可插入分支接點。導線相交或接腳碰在一起不會自動連接。接地符號共用 0 V。按 Esc 取消、Ctrl+Z 復原、Ctrl+Y 重做。
- 支援 R、C、L、Shockley 二極體、獨立電壓源與電流源（直流或正弦）及有限增益差動放大器。放大器為三端符號，輸入阻抗無限大，輸出對地，沒有電源軌、飽和或頻寬限制。
- DC 工作點在零秒取樣。暫態先解 DC，再依所選積分法推進。每個接腳都要接線，電路需有接地及可求解的 DC 初值。結果的端點序號從 0 開始，未旋轉的二端元件由左到右，電流正方向為 0 到 1。放大器依序是 +、−、輸出。

### 建立自訂元件

按「自訂元件」旁的 ＋，選「子電路」，指定名稱及 1 到 16 個不重複的接腳名稱。例如建立 `IN, REF, OUT`，用兩個 1 kΩ 串聯，首尾接 IN、REF，中點接 OUT。按「回主電路」，從元件庫點名稱放置。IN 接 1 V，REF 接地，OUT 接另一個負載即可執行。每份實例獨立編號，編輯內部圖會影響該模型的所有實例。第一版不允許子電路巢狀引用，內部接地與外部共用。

也可選元件模擬、神經網路、緊湊模型或其他來源，登記模型識別碼及接腳。這些外部參照可放置、接線與存檔。外部介面尚待審閱，圖上有未綁定的實例時會停止求解。電路 JSON 包含主圖、元件庫和分析設定，請於離開頁面前儲存。

## 電路 DC 與暫態

在倉庫根目錄執行下列指令。只需 Python、NumPy 和 SciPy。開啟產生的 `Circuit-Lab.html` 即可離線比較三組電路，點選曲線或移動探針查看數值。CSV 以 SI 單位匯出所選組別。調整電路參數需修改[範例](examples/circuit_demo.py)並重新產生報告。

```sh
python3 -B -W error -m examples.circuit_demo --report Circuit-Lab.html
```

1. **DC 掃描**　從 −0.25 掃到 1.25 V。電源為 1 V 時，1 kΩ 電阻與二極體的壓降各約 0.48307 V 和 0.51693 V。
2. **RC 充放電**　1 kΩ、1 µF 的時間常數為 1 ms。比較步長 200、50、10 µs 的數值解與解析解。
3. **二極體限幅**　在電容兩端並聯二極體。看 4 ms 時的電流分配，再切回 RC 對照。換步長會選最接近的時間點。

也可以自行定義電路。元件的前三個引數是名稱、正端與負端，支路電流由正端流向負端為正。節點用字串命名，`"0"` 為接地。

```python
from circuit import Capacitor, Circuit, Diode, Resistor, VoltageSource

net = Circuit(
    VoltageSource("Vin", "in", "0", lambda t: 1.0 if t > 0 else 0.0),
    Resistor("R", "in", "out", 1000.0),
    Capacitor("C", "out", "0", 1e-6),
    Diode("D", "out", "0", saturation_current=1e-12),
)
print(net.dc().voltage["out"])  # 初始 0 V
for p in net.dc_sweep("Vin", [0., .5, 1.]):
    print(p.voltage["out"], p.current["D"])
for p in net.transient([i * 1e-5 for i in range(101)]):
    print(p.time, p.voltage["out"], p.current["C"], p.kcl_error)
```

電壓源及 `CurrentSource` 可接收常數或時間函數（秒）。`dc()` 在 0 秒取樣，掃描只覆寫指定電源。暫態以第一個時間點的 DC 解初始化，接著依選定的[積分法](#選擇暫態積分法)推進。電容在 DC 開路，電感在 DC 短路，故需存在可求解的 DC 工作點。二極體為無儲電的 Shockley 模型，串聯電阻可另接。尚無反向崩潰、接面電荷或自訂初始狀態。見[數值假設](docs/decisions/scientific/SDR-0009-circuit.md)。

## 試用二維材料與源項

下載[二維材料與源項](prototypes/Device-Lab-regions.html)，用瀏覽器開啟。預設 A、B 都是矽，高斯源項只作用於 A。取消「疊加源項」即可看材料原色。

1. 按「清空畫布」，從「畫入區域」選 A–F。點「材料色票」更換整區材料，包含先前畫好的部分。同種材料同色，各區可獨立引用。
2. **CAD 點選**　直線點起點、終點。矩形與圓角矩形點兩個對角。圓形點圓心，再點圓周。曲線依序點起點、終點與曲線要經過的位置。移動滑鼠可看預覽，Esc 取消。線條沒有材料厚度。要畫有寬度的筆跡，可切換「拖曳描線」。
3. **油漆桶**　點一個面填入所選區域。可利用外框封閉，例如畫一條連接上下邊的直線再填左側。勾選「只填封閉區」可避免填到外框。吸附距離跟著範圍調整，預設畫布在全圖時會在 0.1 μm 內吸附既有端點或邊，畫直線、曲線及矩形時也可貼齊外框。要留小縫可關閉吸附，或直接輸入尺寸。
4. 勾選「疊加源項」，在函數編輯器選要引用的區域。用橡皮擦挖孔，孔內會顯示「未作用」。選「不限區域」可比較完整分布，勾選「另限 x ≥」可再限制位置。

### 放大畫布描繪細節

把游標移到想細畫的位置，直接滾動滾輪。即使已點了直線的起點，也能放大或平移後再點終點。放大時，座標讀值會增加小數位，吸附距離會縮短，方便選到相鄰的兩條邊。

| 操作 | 滑鼠與鍵盤 | 觸控 |
| --- | --- | --- |
| 縮放 1–256 倍 | 滾輪以游標為中心。畫布上方的 ＋、− 以視野中心縮放 | 雙指張合 |
| 平移視野 | 按住空白鍵或滑鼠中鍵拖曳，也可選「平移視野」 | 雙指平移 |
| 回到完整畫布 | 按「全圖」，或在畫布有焦點時按 0 | 點「全圖」 |

試試[放大 128 倍的 5 nm 氧化層](docs/figures/canvas-zoom.png)。從右上角「範例」選「載入 5 nm 範例」，按「網格預覽」收起面板，取消「疊加源項」，連按七次 ＋。綠色 C 區的上下緣分別是 y = 4.008、4.003 μm。可沿上緣畫直線，在「邊界條件」指定電位。圖中紫線就是指定了 1.2 V 的線段。

縮放與平移視野不影響材料、源項、網格或復原紀錄。「移動」工具會改變材料位置。畫奈米薄層請用 CAD 點選或圖形參數，手繪筆跡仍受原畫布取樣間距限制。

### 自訂畫布與擦除 CAD

1. 開啟「畫布範圍」，輸入 x、y 的最小值與最大值（μm），可以用負座標。也可從右上角「範例」選「圖 12.21」填入 [GSS 手冊](參考用/other/gss_book.pdf)第 173–174 頁的範圍，x = 0 到 6、y = −2 到 0 μm，寬高比為 3:1。這項預設只設定範圍。
2. 按「建立空白畫布」套用。兩軸等比例顯示，畫布、取樣點、源項滑桿和網格共用座標範圍。此操作會清空圖形、條件並重設源項數值，可按「復原」回上一張。
3. 選「擦除 CAD」，將游標移到邊上，確認[紅色標亮的範圍](docs/figures/section-domain.png)後點一下。可刪直線、曲線、圓周或矩形的一邊。該邊的條件和因開口而失效的幾何填色會一起撤回，按一次「復原」即可還原。要擦材料筆跡，請使用原來的「橡皮擦」。

### 從剖面影像提取界線

[查看灰階測試截面的提取預覽](docs/figures/section-trace.png)。此圖是合成的測試資料。

1. 在「剖面影像」按「選擇影像」，載入 PNG、JPEG、WebP 或 BMP。影像只由瀏覽器在本機處理。預設等比置中。「拉伸至滿版」會將影像四邊對到畫布四邊，長寬比不同時會改變輪廓形狀。
2. 若已知截面實際寬度，在「畫布範圍」填好 x 範圍和 y 最大值，按「依影像比例填入高度」再按「建立空白畫布」。底圖會保留。例如寬 6 μm、影像 900 × 300 px，上緣 y = 0 μm，則下緣是 −2 μm。沒有實體比例尺時，像素數只能提供長寬比。
3. 調高「靈敏度」可找出較淡的邊，調高「最短輪廓」可以濾掉零碎紋理。藍綠色線條是預覽。調整底圖透明度，比對輪廓後按「轉成 CAD」。線段會加入目前的畫布。若要改用另一組提取參數，先復原上一批線段。
4. 用「擦除 CAD」刪掉誤判，開啟端點吸附，用直線或曲線補缺口。「移除底圖」會保留已轉入的線段。用油漆桶指定材料和區域，再設定各邊條件。灰階反差可能來自紋理或成像方式，請對照原圖檢查。
5. 打開「網格預覽」。若折線太多超出預覽上限，可按「每區間改為 1 格起」再檢查。此操作保留幾何分段，最大間距和源項加密規則仍有效。網格檔不含底圖，也無法重載為可編輯的 CAD 專案。

### 沿著邊指定條件

試畫一片下方接地、上方帶電的材料。清空畫布，點矩形的兩個對角，用油漆桶填入 A。按「邊界條件」，點矩形下邊，選「等電位 · 指定電位」，輸入 0 V 並按「套用條件」。再點上邊，改選「面電荷密度」，輸入 −0.00015 C/m² 並套用。紫色代表指定電位，橘色代表面電荷。選「未指定」並套用可移除條件。

也可從清單選線段、曲邊或畫布外框。條件套用到整條選取的邊，只想標一小段時先畫出該段。材料填到外框不會自動接地。現階段可檢查設定和匯出，尚未求解電位。見[含曲線分區、界面電荷和電極的實際截面](docs/figures/cad-boundaries.png)。

### 用尺寸建立材料層

開啟「圖形參數」，選「＋ 新圖形」或從清單選回已畫好的圖形。手繪圖形會保留參數，畫筆及橡皮擦保留自由筆跡。

| 圖形 | 可輸入的幾何量（μm） |
| --- | --- |
| 矩形、圓角矩形 | 左下角 x、y，寬度、高度。圓角另設半徑 |
| 圓形 | 圓心 x、y 與半徑 |
| 直線、曲線 | 起點和終點的 x、y。曲線另設曲線中途通過的點 |

例如要建立橫跨整個畫布的介電層，選區域 C、矩形、實心，填入左下角 (0, 4)、寬 12、高 0.3，按「建立圖形」。將高度改成 0.2，按「套用尺寸」即可更新。實心的輸入尺寸是材料外緣，輪廓的線寬會向兩側延伸。數字輸入不受靠邊吸附影響。可參考[八個圖形組成的截面](docs/figures/precision-geometry.png)。

原型按繪製順序重建預覽，後畫的材料可蓋住前面的材料。若修改會使原本的填色失去邊界或後續平移無法重現，會保留原圖並提示。預設 12 × 8 μm 畫布取樣間距為 1/60 μm（約 16.7 nm），極薄的膜層可能完全看不見。實心圖形和 CAD 邊界保留輸入尺寸。若主畫布點不到薄層，可選「油漆桶」，再點網格預覽的放大圖填色。

### 檢查 5 nm 氧化層

1. 在[二維原型](prototypes/Device-Lab-regions.html)從右上角「範例」選「載入 5 nm 範例」。這會換成矽、二氧化矽和鋁的截面，可按「復原」回到原圖。
2. 看「放大區間」的 y = 4.003–4.008 μm。預設全圖 24 × 25 格，其中氧化層厚度方向有 5 格，每格 1 nm。將「每區間至少」改成 10 格，每格變為 0.5 nm，兩側界面保持原位。「最大間距」限制各方向的格寬。
3. 改回 5 格，在「引用材料區域」選 C，點放大圖中間那排的任一格。下方讀值會顯示該格中心的座標、材料和高斯源項。預設畫布在全圖時的指標座標取到 0.01 μm，放大後可更細，放大圖可直接取樣 y = 4.0055 μm。直立薄層可選 x 區間，放大圖的縱向會改為 x。見[實際畫面](docs/figures/interface-mesh.png)。
4. 用「圖形參數」修改範例，按「套用尺寸」後網格會更新。「匯出網格」下載 `device-mesh.json`，內含 x、y 格線座標（μm）、區域與材料對照，以及由下往上、每列從左到右的 `cells[y][x]`。0 代表未指定材料。此檔只保存建網結果，無法還原編輯歷史。

同一組幾何、填色、源項、邊界標記和建網設定可以重建相同的初始網格。「依源項加密」預設開啟，會保留高斯源項的 x 下限，並在窄峰附近加密。顯示或隱藏熱圖不改變網格。

| 建網方式 | 適用範圍與限制 |
| --- | --- |
| 幾何建網 | 實心圖形、CAD 邊界和油漆桶指定的面。水平和垂直界面對齊格線，斜邊和曲邊按格心判定，呈階梯狀。獨立的封閉圖形可連同填色和條件移動，共用邊界時用尺寸表改座標。 |
| 取樣建網 | 畫筆、橡皮擦和拖曳描線依畫布取樣。混用幾何時須勾選「按畫布取樣建網」。這會按取樣結果重建整張材料圖，可能漏掉薄層。可復原筆跡回到幾何建網。 |

JSON 也保存高斯設定 `source`、網格規則與 `boundaries`。逐條件記錄位置、值和單位。水平和垂直邊另存格線與端點索引，斜邊和曲邊以 `grid: null` 表示尚未對應到格面。詳見[建網與索引說明](docs/decisions/technical/TDR-0003-mesh.md#幾何填色與源項加密)。

### 比較材料移動前後的源項

在右上角「範例」選「重設範例」，再選「移動」，從 A 的圓心 (4, 4) 向上拖到 (4, 5) μm。按「復原」，在「源項座標」改選「跟隨區域」，再拖一次。

| 模式 | 拖曳區域 A 時 | 新圓心的相對強度 |
| --- | --- | ---: |
| 固定位置（預設） | 中心和 x 下限留在原地，作用範圍仍受 A 限制 | 0.882497 |
| 跟隨區域 | 中心與 x 下限一起平移，振幅和寬度不變 | 1 |

[查看兩種模式的實際畫面](docs/figures/region-motion.png)。從有材料的位置拖曳可移動同一編號的所有筆跡，預設畫布在全圖時通常每步 0.1 μm，幾何平移步長隨放大倍率縮小。碰到外框或另一區時會停在接觸處，可以沿邊滑動，再往回拉開。放開滑鼠保留最後可用的位置，按 Esc 取消整次拖曳。

例如將範例 A 的圓心從 (4, 4) 朝 B 拖到 (8, 4) μm，兩圓在 x = 7 μm 相切，A 圓心停在 (5, 4) μm。「跟隨區域」只讓源項向右移 1 μm。若相貼的兩條邊各有條件，程式會提示衝突，保留上一次有效的預覽。

切換模式保留目前的位置，選「不限區域」會回到固定位置。修改單一圖形尺寸只更新材料範圍，只有整區平移會連動源項座標。

這是獨立的材料與高斯分布預覽，色票不含物性參數。材料可延伸到外框，接觸電位或通量須在建模時[另外指定](docs/decisions/scientific/SDR-0005-rectangular-poisson.md#畫布與求解域)。尚未整合任意公式、案例存檔或物理求解。重整頁面會清除編輯內容。

[查看用上述工具繪成的多材料截面](docs/figures/region-tools.png)

## 用雙層介電質平板驗證二維網格

在倉庫根目錄執行以下命令，需安裝 NumPy、SciPy。預設讀取[由二維原型匯出的網格](examples/parallel_plate.json)，以 CPU 求解 425 個頂點的電位。已知電極值先代入，再求解其餘頂點。終端機列出誤差和電荷收支，瀏覽器可開啟產生的 `plate.html`。見[報告畫面](docs/figures/parallel-plate.png)。

```sh
python3 -B -m examples.parallel_plate --report plate.html
```

切換右上角的 −20、0、+20 μC/m²，觀察介面電位如何從 0.459753 經 0.657895 變到 0.856037 V。點圖上的頂點可對照數值與解析解。電位在交界連續，斜率可以改變。展開「查看電極與介面的電荷收支」可檢查三者的和。

**重畫案例**

1. 在[二維原型](prototypes/Device-Lab-regions.html)建立 x = 0 至 3、y = −1 至 1 μm 的空白畫布，把高斯源項的振幅設為 0。此例只放介面電荷。
2. 用 CAD 直線從 (0, 0) 畫到 (3, 0)，也可在「圖形參數」精確輸入端點。用油漆桶將下半填為 C（SiO₂）、上半填為 D（Si₃N₄）。
3. 在「邊界條件」指定下邊 0 V、上邊 1 V，在中間的直線指定面電荷密度 0.00002 C/m²。左右兩側保持未標記，此例假設側邊法向通量為零。
4. 開啟「網格預覽」，按「匯出網格」。以下命令把檔名換成實際下載路徑。

```sh
python3 -B -m examples.parallel_plate device-mesh.json --report my-plate.html
```

[雙層平板範例](examples/parallel_plate.py)限兩個區域填滿畫布、整條水平或垂直介面、與介面平行的兩個整面電極。可省略介面電荷，預設為零。報告固定比較原始面電荷的正值、零與負值，原始值為零時比較 ±20 μC/m²。SiO₂、Si₃N₄ 的相對介電常數 3.9、7.5 為示範假設。手繪取樣網格、曲邊、局部條件和非零高斯源項不適用。見[公式與驗證範圍](docs/decisions/scientific/SDR-0005-rectangular-poisson.md#雙層平板的介面電荷)。

## 用鏡像法檢查畫布大小

### 在瀏覽器親手做實驗

下載[單檔靜電實驗室](prototypes/Device-Lab-image-lab.html)，用瀏覽器直接開啟即可離線求解，不需安裝 Python。第一次開啟自動計算圓柱 10R。右上方的「重現 28 次求解」會重跑前兩組，第三組可另外操作。

1. **外框離多遠才夠？** 先點「解析邊界」和「外框接地」，比較每米電容。按 20R 再按「求解」，向下看趨勢圖。也可以拖曳半寬試 13R。選「全畫布」並勾「顯示網格」看外框的位置和近場格距。
2. **網格間距減半會怎樣？** 選「線電荷」、「加密網格」及「跑完整組」，觀察圓外最大電位誤差。換成「圓柱」再跑一次。按「電位誤差」查看偏差集中的位置，移動游標或點圖查看最近格點的解析值與數值解。圓內不列入比較。
3. **不增加格點，邊界能畫得更準嗎？** 選「圓周比較」及「跑完整組」，從紀錄點回 250 nm，勾「顯示網格」。切換「階梯近似」和「圓周交點」，看套用電極電位的橘點從哪裡移到哪裡。再點回 62.5 nm，選「電位誤差」，兩圖共用色階。預設條件下，間隙電場的絕對相對誤差從 5.38% 降到 0.168%。見[操作畫面](docs/figures/circle-comparison.png)及[四組數據](docs/DEVELOPMENT_STATUS.md#固定網格的圓周比較)。

按「求解」才會套用設定，改動前的結果可從下方紀錄點選回看。展開「電壓與介質」可調 V₀ 和 εᵣ。放大畫布和圓周比較每筆含兩個解，CSV 會分成同一編號的兩列。前者看 `frame`，後者看 `circle_method`（階梯 `staircase`、交點 `intersection`）。紀錄只保留在分頁內，最多 60 筆，重整前可匯出。[操作畫面](docs/figures/image-lab.png)與[驗證結果](docs/DEVELOPMENT_STATUS.md#單檔靜電實驗室)。

### 用 Python 重跑基準

在倉庫根目錄執行下列指令，需要 NumPy 和 SciPy。第一行產生前兩組的[離線互動報告](docs/figures/image-plane.png)，省略 `--report image-plane.html` 可只印出數值。第二行在終端機列出第三組的四對結果。

```sh
python3 -B -W error -m examples.image_plane --report image-plane.html
python3 -B -W error -m examples.image_plane --circle
```

在接地平板上方放一根 1 V 的圓柱，半徑 R = 0.75 μm，圓心高度 1.25 μm。切換為線電荷，可比較兩個具有相同圓外解析解的問題。白點是間隙正中央，虛線是理想圓周。數值解都由 Python 計算，滑桿切換已算好的資料。

1. 選「放大畫布」和「每米電容」，點 10R 與 20R。L 是畫布的半寬和高度，底部接地。左圖的「解析邊界」與「外框接地」只切換電位圖的上、左、右三側條件。圖表列出接地結果相對無界解析值的**總偏差**，另以同網格兩次求解之差量出**外框影響**。10R 時兩種誤差部分抵消，總偏差小仍需檢查外框影響。
2. 選「加密網格」，畫布固定 8 × 4 μm，三側套用解析電位。比較「線電荷」與「圓柱」的最大電位誤差，再切到「間隙電場」。圓柱用格點近似圓周，加密後個別位置的電場誤差仍可能回升。

這個[獨立算例](examples/image_plane.py)自行建立網格，限定均勻介質與二維平移對稱。圖中的 6 × 3 μm 觀察窗始終相同。放大畫布會移動求解域外框，與繪圖工具的視野縮放分開。見[推導與假設](docs/decisions/scientific/SDR-0005-rectangular-poisson.md#鏡像法與有限畫布)及[數值紀錄](docs/DEVELOPMENT_STATUS.md#鏡像法的兩組對照)。

## 試用一維函數編輯器

下載[獨立原型 Device Lab v4](prototypes/Device-Lab-v4.html)，用瀏覽器開啟即可。選「定義域比較」，拉動 a、b 滑桿，再切換加減、乘除及巢狀函數。用「＋ 新增函數」可引用其他列。重整頁面會清除編輯內容。這個原型只預覽函數，尚未連接下方的 Poisson 求解器。

## 用顏色設定一維 Poisson

在 `work` 分支的倉庫根目錄用 Python 3.12 執行。若已有 NumPy 和 SciPy，可省略安裝步驟。

```sh
python3 -m pip install numpy scipy
python3 -B -m gui
```

在執行 Python 的電腦上用瀏覽器開啟 [http://127.0.0.1:3000/](http://127.0.0.1:3000/)。按 Ctrl+C 結束服務。若通訊埠已使用，可用 `python3 -B -m gui --port 3001`，網址也改用 3001。此服務只供個人操作，沒有帳號驗證，請避免直接對外開放。

**在 Codex Cloud 試用**　若對話支援雲端桌面，從右側「＋ → Desktop」開啟，按「Take over」接手，在雲端 Chrome 使用上面的網址。`127.0.0.1` 永遠指向瀏覽器所在的電腦。若要從自己的瀏覽器連到雲端，請使用該環境的私人 HTTP 預覽或連接埠轉送。環境休眠後若服務已停止，在同一份倉庫重跑 `python3 -B -m gui` 即可恢復雲端桌面操作。

1. 預設會求解一個 16 段的雙區範例。選「線段色票」A、B 或新增區域，填入絕對介電常數 ε（F/m）與固定電荷密度 ρ（C/m³）。同色線段共用參數。
2. 點選、拖曳或指定一段範圍著色。線段從第 1 段起算，頂點編號從 0 開始。先選「端點色票」P 或 Q 並設定電位，再點左、右圓點。兩端都採定電位。
3. 按「執行模擬」或 Ctrl / ⌘ + Enter。切換電位、電場、電荷密度，移到圖上或用方向鍵讀值。圖上的細色帶沿用**主紀錄求解時**的配色。相同區間重跑會自動疊上前一條曲線。
4. 「模擬紀錄」可疊圖、載入或刪除，分頁只保留最近 12 筆成功結果，重新整理就會清除。離開前用「儲存設定」下載輸入 JSON。用「匯出 CSV」下載主紀錄的完整 SI 數據。

![一維 Poisson 介面。左側編輯色票，右上為線段與端點，曲線上方顯示求解時的色帶](docs/figures/poisson-gui.png)

**試驗交界**　選「著色驗證 · 非均勻交界」並執行。兩段長 1、2 m，ρ 為 −2、4 C/m³。電荷圖顯示兩段原值，數值表中間頂點的[控制體積平均](docs/decisions/scientific/SDR-0007-poisson-charge.md#著色線段的固定電荷)為 2 C/m³。左右為 P、Q 時三點電位應為 (0, 3, 3) V。把左端塗 Q、右端塗 P 再執行，應得 (3, 2, 0) V。

**網格與輸入**　可用 1 至 16,384 段均勻網格或遞增的自訂座標。改座標但段數相同會保留原段號的顏色。改變段數後要還原段數或確認全塗 A。切換「數值輸入」可用正弦、高斯、均勻或逐頂點 ρ，並單獨輸入逐段 ε 與端點電位。兩種模式各有輸入欄位，切換時不會互相換算。「三頂點驗證」對應下方的 [Python 範例](#求解一維-poisson)。

### 三種網格模式

在「載入範例」選下列案例，按「預覽初始網格」檢查間距，再按「執行模擬」。預覽不求解，也不覆蓋歷史曲線。展開「各區實際間距」可核對每區段數、首尾間距與自適應各輪指標。

| 範例 | 如何調整 | 預期結果 |
| --- | --- | --- |
| 手動 · XMESH 漸變間距 | 先設 X.MIN，各區依序輸入寬度 WIDTH 或終點 X.MAX。每區分別選段數與公比或首尾間距 | 預設左右各 12 段，向 0.5 μm 的交界逐漸變密 |
| 規則式 · 三區薄層 | 400 / 4 / 400 nm，目標 105 段，每區至少 5 段。密度指數 n 由 0 按長度分配，調到 1 則等額 | n = 0.5 時分為 50 / 5 / 50 段。可再限制最大間距、相鄰倍率、局部電位插值上界和高斯峰每 σ 段數 |
| 自適應 · 高斯電荷 | 初始網格選手動或規則式。電位門檻 0.01 V，最多求解 12 輪 | 預設依次為 8、16、30、60 段。每輪求解後，段端電位差或插值指標超標的線段會二分 |

**試調 XMESH**　單區 WIDTH = 7，N.SPACES = 3，RATIO = 2，從 0 起會在 0、1、3、7 布點。公比表示後一段長度除以前一段長度，設 0.5 則依序長 4、2、1。也可改用 H1 = 1、H2 = 4。省略 H2 表示與 H1 相同。各長度沿用選定單位，目標間距會隨整數段數微調。參數意義參考 GSS，介面不解析 GSS 命令檔。

**改網與著色**　三種新選項可設定 1 至 256 個實體區間。色帶每格是一個區間，可包含多條求解線段。調整密度不移動區界。從均勻網格切換時合併連續同色段，從自訂座標切換時保留各段為獨立區間。數值模式可填共用或逐區 ε，正弦與高斯電荷按控制體積積分平均。原有「均勻網格」「自訂座標」仍在頂點取樣。逐點電荷限固定網格，自適應初值請填一個共用電位。

**限制與取捨**　目標段數決定初始配置。細分可能增加段數，超過使用者上限或 16,384 段時停止並保留先前成功紀錄。請調整條件後重試。自適應達標只代表通過選定的加密指標，仍需改變網格密度並核對物理量，詳見[技術決策](docs/decisions/technical/TDR-0003-mesh.md#一維網格的三種操作模式)。

## 在倉庫根目錄試用 ADEngine

使用 Python 3.12、NumPy 和 SciPy。以下用獨立的 Dense 設定求兩個偏導數。

```python
from ADEngine import ADContext

ctx = ADContext("dense", size=2)
x, y = ctx.Var(2., 0), ctx.Var(3., 1)
f = x*x + x*y
assert (f.getVal(), f.getDeriv(0), f.getDeriv(1)) == (10., 7., 2.)
```

改用 `ctx = ADContext()` 即採 Sparse。請以 `python3 -B -W error -m unittest discover -v` 執行回歸測試。

## 用三個頂點試一維網格

在倉庫根目錄執行下例。座標單位為公尺，每段長度各分一半給兩端的控制體積。中間的頂點 1 同時接到兩段，控制長度為 0.5 + 1 = 1.5 m。

```python
from device import Mesh1D, Field, DofMap

mesh = Mesh1D([0, 1, 3], regions=["p", "n"], contacts=("anode", "cathode"))
phi = Field(mesh, "phi", location="vertex", role="unknown", unit="V", values=[0, 0, 9])
eps = Field(mesh, "eps", location="edge", role="parameter", unit="F/m", values=[1, 1])
dofs = DofMap([phi, eps])

assert mesh.control_lengths == (0.5, 1.5, 1.0)
assert dofs.size == 3
for edge, expected in enumerate([(0, 1), (1, 2)]):
    ends = mesh.edge_vertices(edge)
    assert dofs.local(("phi", v) for v in ends) == expected

phi.assign([0, 1, 9])
assert phi.values[1] == 1 and dofs.key(1) == ("phi", 1)
```

兩段共用同一個電位未知數 1，兩端接觸點也保留編號。介電常數是已知參數，不占未知數。

## 求解一維 Poisson

在倉庫根目錄執行下例。長度用 m，電位用 V，線段介電常數用 F/m，頂點電荷密度用 C/m³。三個場使用同一個網格，單位標記須與下例一致。兩端電位依左、右順序指定。

```python
import numpy as np
from device import Field, Mesh1D, assemble_poisson, solve_poisson

mesh = Mesh1D([0, 1, 3])
phi = Field(mesh, "phi", location="vertex", role="unknown", unit="V", values=[2, 0, 4])
eps = Field(mesh, "eps", location="edge", role="parameter", unit="F/m", values=[1, 1])
rho = Field(mesh, "rho", location="vertex", role="parameter", unit="C/m^3", values=[-2]*3)

r, j = assemble_poisson(phi, eps, rho, (0, 9), mode="dense")
np.testing.assert_allclose(r, [2, -1, -5])
np.testing.assert_allclose(j.getrow(1).toarray(), [[-1, 1.5, -0.5]])
residual = solve_poisson(phi, eps, rho, (0, 9), mode="dense")
np.testing.assert_allclose(phi.values, [0, 1, 9], atol=1e-12)
np.testing.assert_allclose(residual, 0, atol=1e-12)
```

`assemble_poisson` 只回傳殘差與 CSR 矩陣。`solve_poisson` 從目前電位解一次修正量，逐列驗證後才更新 `phi`，回傳重算的殘差。兩端殘差單位為 V，內點為 C/m²。每次呼叫都要選模式。用 `dense` 在每段播種兩個局部方向，`sparse` 使用全域欄號，`analytic` 直接填入解析偏導。

執行 [CPU 範例](examples/poisson_1d.py)可比較三種模式的正弦解誤差。從 16 加密至 32 段時，控制長度加權的 RMS 電位誤差約縮小為四分之一。推導見 [SDR-0001](docs/decisions/scientific/SDR-0001-discretization.md)。

```sh
python3 -B -W error -m examples.poisson_1d
```
