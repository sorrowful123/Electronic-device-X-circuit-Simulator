# Electronic-device-X-circuit-Simulator

研究半導體元件、電路與製程變異的耦合模擬。目前可在 CPU 上建立一維網格，用解析偏導、DenseAD 或 SparseAD 組裝稀疏 Jacobian 並求解 Poisson 方程。

新對話或 Cloud 任務請選擇 `work` 分支，從 [AGENTS.md](AGENTS.md) 開始。外部 Skill 可替換，沒有外掛也可直接讀取文件。

- [最新交接](docs/DEVELOPMENT_HANDOFF.md) · [里程碑](docs/DEVELOPMENT_STATUS.md#里程碑) · [M2 後續研究提案](docs/DEVELOPMENT_STATUS.md#m2-後續研究提案) · [進度與驗證指令](docs/DEVELOPMENT_STATUS.md)
- [專案概觀](docs/PROJECT_OVERVIEW.md) · [架構](docs/ARCHITECTURE.md) · [技術與學術決策](docs/decisions/README.md)
- [參考用資料夾](參考用/)　上傳程式或文件時，在 GitHub 的 `work` 分支選擇主題資料夾，再點 **Add file → Upload files**。

## 試用二維材料與源項

下載[二維材料與源項](prototypes/Device-Lab-regions.html)，用瀏覽器開啟。預設 A、B 都是矽，高斯源項只作用於 A。取消「疊加源項」即可看材料原色。

1. 按「清空畫布」，從「畫入區域」選 A–F。點「材料色票」更換整區材料，包含先前畫好的部分。同種材料同色，各區可獨立引用。
2. **直線與矩形**　從起點拖到終點，或從一角拖到對角。圓角矩形可選圓角半徑。**圓形**　從圓心向外拖曳。**曲線**　先拉出兩端，放開後再拖到曲線要經過的位置。按 Esc 或「取消曲線」可放棄預覽。
3. 「油漆桶」預設可填到四邊。在畫布上下邊之間拉一條直線，再點左側即可填左半部。畫筆、直線、曲線及矩形類工具預設會把距外框 0.1 μm 以內的輸入吸到邊上，可取消「靠邊吸附」。若要防止缺口讓填色流到背景，勾選「只填封閉區」。清空、改材料、繪製及填滿均可復原與重做。
4. 勾選「疊加源項」，在函數編輯器選要引用的區域。用橡皮擦挖孔，孔內會顯示「未作用」。選「不限區域」可比較完整分布，勾選「另限 x ≥」可再限制位置。

### 用尺寸建立材料層

開啟「圖形參數」，選「＋ 新圖形」或從清單選回已畫好的圖形。手繪圖形會保留參數，畫筆及橡皮擦保留自由筆跡。

| 圖形 | 可輸入的幾何量（μm） |
| --- | --- |
| 矩形、圓角矩形 | 左下角 x、y，寬度、高度。圓角另設半徑 |
| 圓形 | 圓心 x、y 與半徑 |
| 直線、曲線 | 起點和終點的 x、y。曲線另設曲線中途通過的點 |

例如要建立橫跨整個畫布的介電層，選區域 C、矩形、實心，填入左下角 (0, 4)、寬 12、高 0.3，按「建立圖形」。將高度改成 0.2，按「套用尺寸」即可更新。實心的輸入尺寸是材料外緣，輪廓的線寬會向兩側延伸。數字輸入不受靠邊吸附影響。可參考[八個圖形組成的截面](docs/figures/precision-geometry.png)。

原型按繪製順序重建預覽，後畫的材料可蓋住前面的材料。若修改會使原本的填色失去邊界或後續平移無法重現，會保留原圖並提示。畫布取樣間距為 1/60 μm（約 16.7 nm），極薄的膜層可能完全看不見。實心圖形會保留輸入尺寸，可用下方的網格工具檢查。

### 檢查 5 nm 氧化層

1. 在[二維原型](prototypes/Device-Lab-regions.html)按「網格預覽」和「載入 5 nm 範例」。這會換成矽、二氧化矽和鋁的截面，可按「復原」回到原圖。
2. 看「放大區間」的 y = 4.003–4.008 μm。預設全圖 24 × 25 格，其中氧化層厚度方向有 5 格，每格 1 nm。將「每區間至少」改成 10 格，每格變為 0.5 nm，兩側界面保持原位。「最大間距」限制各方向的格寬。
3. 改回 5 格，在「引用材料區域」選 C，點放大圖中間那排的任一格。下方讀值會顯示該格中心的座標、材料和高斯源項。主畫布的指標只能指定到 0.01 μm，放大圖可直接取樣 y = 4.0055 μm。直立薄層可選 x 區間，放大圖的縱向會改為 x。見[實際畫面](docs/figures/interface-mesh.png)。
4. 用「圖形參數」修改範例，按「套用尺寸」後網格會更新。「匯出網格」下載 `device-mesh.json`，內含 x、y 格線座標（μm）、區域與材料對照，以及由下往上、每列從左到右的 `cells[y][x]`。0 代表未指定材料。此檔只保存建網結果，無法還原編輯歷史。

網格支援實心矩形、圓角矩形與圓形。矩形界面對齊格線，曲邊按格心判定，會呈階梯狀。畫筆、橡皮擦、輪廓及油漆桶仍用畫布取樣。混用這些工具，或平移互相接觸或覆蓋的區域時，原型會暫停建網與匯出。可復原該筆操作，再直接用尺寸表改位置。這是[初始網格試驗](docs/decisions/technical/TDR-0003-mesh.md#實心圖形與二維網格預覽)，尚未執行二維求解。

### 比較材料移動前後的源項

按「重設範例」，選「移動」，從 A 的圓心 (4, 4) 向上拖到 (4, 5) μm。按「復原」，在「源項座標」改選「跟隨區域」，再拖一次。

| 模式 | 拖曳區域 A 時 | 新圓心的相對強度 |
| --- | --- | ---: |
| 固定位置（預設） | 中心和 x 下限留在原地，作用範圍仍受 A 限制 | 0.882497 |
| 跟隨區域 | 中心與 x 下限一起平移，振幅和寬度不變 | 1 |

[查看兩種模式的實際畫面](docs/figures/region-motion.png)。從有材料的位置拖曳可移動同一編號的所有筆跡，通常每步 0.1 μm。碰到外框就貼邊，仍可沿邊滑動。與其他區域重疊時取消移動。按 Esc 可放棄拖曳。切換模式保留目前的位置，選「不限區域」會回到固定位置。修改單一圖形尺寸只更新材料範圍，只有整區平移會連動源項座標。

這是獨立的材料與高斯分布預覽，色票不含物性參數。材料可延伸到外框，接觸電位或通量須在建模時[另外指定](docs/decisions/scientific/SDR-0005-rectangular-poisson.md#畫布與求解域)。尚未整合任意公式、案例存檔或物理求解。重整頁面會清除編輯內容。

[查看用上述工具繪成的多材料截面](docs/figures/region-tools.png)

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
