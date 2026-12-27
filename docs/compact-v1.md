# MOS 緊湊模型 V1.0 與 V1.1

**2026-12-27 · `compact-ml` · 研究版**　V1.0 提供四端準靜態電流、電荷與偏導。V1.1 加入溫度、寄生元件和漏電，並用獨立的電路算例驗證。同一組電荷同時決定小訊號電容及暫態位移電流。模型卡供數值實驗，尚未經製程萃取或量測校準。

![3.3 V CMOS 反相器直流轉移、小訊號增益及 25 ps 步長脈波響應。輸入 1.65 V 時輸出 2.16 V，低頻增益 −58.87 V/V。](figures/compact-v1.png)

| 想做的事 | 入口 |
| --- | --- |
| 計算一顆 MOS 與 Jacobian | [四端模型](../examples/bsim3_compare/compact.py)與[偏導、守恆及積分測試](../tests/test_compact.py) |
| 連接電阻、電容、NMOS 與 PMOS | [電路算例](../examples/bsim3_compare/bench.py)與[電路測試](../tests/test_compact_bench.py) |
| 重跑波形、BSIM3 與二維元件比較 | [報表程式](../examples/bsim3_compare/compact_report.py)、[二維 NMOS 算例](../examples/bsim3_compare/mos2d.py)、[12 點比較資料](compact-v1-mos2d.csv) |

## 直接取得電流、電荷與導數

在倉庫根目錄執行。所有端點依 **G、D、B、S** 排列。電流以流入元件為正，電荷帶符號，使用 SI 單位。`shortening` 是有效縮短量除以實體長度。`MOS()` 預設啟用 CLM、DIBL，關閉寄生支路。

```python
from ADEngine import ADContext
from examples.bsim3_compare.compact import MOS

m = MOS("n", length=0.55e-6, width=20e-6)
ctx = ADContext("dense", 4)
v = [3., 1.81, -2., 0.]
r = m.evaluate(*(ctx.Var(x, k) for k, x in enumerate(v)))
print(float(r.currents[1]), r.currents[1].getDeriv(1))  # I_D, g_ds
print(r.charges[0].getDeriv(1), float(r.shortening))   # dQ_G/dV_D, u
```

也可直接傳四個浮點數，或改用 `ADContext("sparse", 4)`。偏導是對四個端電壓的一階導數，溫度與幾何為常數。PMOS 先把四個電壓取反，計算後將電流和電荷取反，兩次符號變換都交由 Dual Number 傳遞。示範卡的電子與電洞低場遷移率分別為 0.06623、0.03312 m²/(V·s)，飽和速度為 67543、54035 m/s。兩者沿用相同的參考閘壓大小和耗盡參數。

## V1.0 的通道與有效長度

採用以反轉電荷為積分座標的模型。表面電位和電荷由同一靜電式求得。以下寫成 NMOS 座標，$h=|Q_{\rm inv}|/C_{\rm ox}$ 以 V 計，$y=\sqrt{\psi}$，$K=h+y^2+\gamma y$。兩端的 $h$ 滿足

$$
h_x=N U_T\exp\!\left(\frac{\psi_x-\psi_0-V_{xB}}{U_T}\right),
\qquad x\in\{s,d\},\qquad
\nu=1+\frac{\gamma}{y_s+y_d}.
\tag{473}
$$

$N=1.33276$，$\psi_0=0.90$ V，$\gamma=2(N-1)\sqrt{\psi_0}$。弱反轉由指數式控制，強反轉時閘極新增電荷多由反轉層承擔。用[既有的端點方程](../examples/bsim3_compare/separated.py)計算 $K$。幾何修正與 DIBL 使用實體 $L$。`dibl` 僅乘在原有能障降低項中隨汲壓改變的部分。

### 為什麼用電位差啟動 CLM

[兩區域交界試算](compact-tail.md)顯示，指定末段長度時，場量平順接合仍可能產生負電導。這裡保留[等效縮短](compact-clm.md)的解釋。從式（473）可得 $\psi_d-\psi_s=(h_s-h_d)/\nu$。汲端電荷減少時，準費米電位降與表面電位降的差距變大。用這個差距作為縮短的驅動量

$$
\begin{aligned}
\delta &= V_{DS}-\frac{h_s-h_d}{\nu}
       =U_T\ln(h_s/h_d),\\
D &= \frac{\delta^2}{\sqrt{\delta^2+(4U_T)^2}+4U_T},
& S &= \frac{h_s+h_d}{h_s+h_d+4NU_T},\\
\ell &= \lambda_L D S,
& u &= \frac{\ell}{L+\ell},\qquad a=\frac{L}{L+\ell}.
\end{aligned}
\tag{474}
$$

$D$ 的單位為 V，$S$ 降低弱反轉的權重。$\lambda_L$ 對應 `clm`，研究預設值 50 nm/V。實際縮短量是 $uL$，有效長度是 $aL>0$。$\ell$ 只在小縮短極限近似實際縮短量。係數 4 與飽和形式屬平滑近似，還需以通道分布檢驗。

計算時用對數平均求 $h_s-h_d$，避免直接相減，亦不直接取極小端點電荷的對數比。$D$ 在 $\delta=0$ 附近為 $\delta^2/(8U_T)$，所以 CLM 保留零汲壓的小訊號電導。交換源汲時 $u$ 不變，縮短區的左右權重互換

$$
o=\frac{V_{DS}}{\sqrt{V_{DS}^2+U_T^2}},\qquad
u_d=\tfrac12 u(1+o),\qquad u_s=u-u_d .
\tag{475}
$$

### 同一條通道決定電流與電荷

沿用[局部斜率](compact-local-slope.md)與[分離漂移、擴散](compact-saturation.md)，$\rho_D=1$。平均垂直場依原 D-Avg 計算遷移率。令 $U_c=Lv_{\rm sat}/\mu_{\rm eff}$，只有輸運方程的長度乘上 $a$

$$
\begin{aligned}
n &= 1+\gamma/(2\sqrt{\psi}),\qquad
p=nU_T+h\frac{p}{\sqrt{p^2+j^2}},\\
a U_c j &= \int_{h_d}^{h_s}\frac{p}{n}\,dh,\qquad
I_{\rm ch}=WC_{\rm ox}v_{\rm sat}j .
\end{aligned}
\tag{476}
$$

$h,p,j$ 均以 V 計。程式在 $h$ 的線性座標固定使用 96 點 Gauss 積分。偏導由收斂後的隱式方程求出，保留長度隨偏壓的導數。`clm=0.` 的標稱 NMOS 回到原局部模型。

[Ward–Dutton 分配](compact-ward-dutton.md)用實體位置 $x/L$ 加權。主通道座標 $\xi\in[0,1]$ 對應 $x/L=u_s+a\xi$。兩側延伸區近似保留相鄰端點的反轉及耗盡電荷密度。定義 $A=WLC_{\rm ox}$，原積分以完整面積歸一化得到 $q_D,q_S,q_B$，$q_m=q_D+q_S$。對延伸區積分後得到

$$
\begin{aligned}
Q_m &= a q_m-A(u_s h_s+u_d h_d),\\
Q_D &= a(u_s q_m+a q_D)
      -A\left[\tfrac12u_s^2 h_s+u_d(1-u_d/2)h_d\right],\\
Q_B &= a q_B-A\gamma(u_s y_s+u_d y_d),\\
Q_S &= Q_m-Q_D,\qquad Q_G=-Q_m-Q_B .
\end{aligned}
\tag{477}
$$

電荷與電荷導數都守恆。延伸區的電荷分布屬近似。它保留實體閘面積，仍可能高估 $Q_G$ 對汲壓的敏感度。下方比較會量化這項代價。

## V1.1 的溫度、電阻、電容與漏電

令 $T_0=300.15$ K，$r=T/T_0$。靜電式、輸運、CLM 平滑尺度及接面共用熱電壓。以下使用固定環境溫度，未含自熱

$$
\begin{aligned}
U_T &= U_{T0}r,\qquad \mu_0(T)=\mu_0(T_0)r^{-3/2},\\
v_{\rm sat}(T)&=v_{\rm sat}(T_0)r^{-1/2},\qquad
V_R(T)=V_R(T_0)-(1.5\,{\rm mV/K})(T-T_0).
\end{aligned}
\tag{478}
$$

用 `MOS(extrinsic=Extrinsic())` 啟用以下支路。`evaluate` 接受內部 D、S 電位。`Bench` 在外部 D、S 各串聯 $R=R_W/W$，$R_W=100$ Ω·μm，並為兩個內部節點解 KCL。電阻設為零就直接共用節點。各支路將電流和電荷以相反符號加入兩端。

對 $x\in\{D,S\}$，令 $v=V_B-V_x$，$\phi=0.8$ V，$z=v-\phi/2$。重疊電容與接面耗盡電荷為

$$
\begin{aligned}
Q_{Gx} &= W C'_{\rm ov}(V_G-V_x),\\
Q_{Bx} &= W C'_{j0}
\begin{cases}
2v/(1+\sqrt{1-v/\phi}) & v\le\phi/2,\\
\phi/(1+1/\sqrt{2})+\sqrt{2}z(1+z/(2\phi)) & v>\phi/2 .
\end{cases}
\end{aligned}
\tag{479}
$$

$C'_{\rm ov}=2\times10^{-10}$ F/m，$C'_{j0}=5\times10^{-10}$ F/m。正偏延伸式在接合處匹配電荷、電容與電容斜率，避免跨過平方根的定義域。接面飽和電流及二極體支路為

$$
I_s=W I'_0 r^3 \exp\!\left[1.12\,{\rm V}
 \left(\frac1{U_{T0}}-\frac1{U_T}\right)\right],\qquad
I_{Bx}^{\rm pn}=I_s\,\operatorname{expm1}(v/U_T).
\tag{480}
$$

$I'_0=5\times10^{-10}$ A/m。當 $v/U_T>40$ 改用 40 處的切線以限制指數增長。閘極採 Fowler–Nordheim 型場依賴，使用端點間的平均場近似。基板電流取高場撞擊游離的經驗形式

$$
\begin{aligned}
E_x&=(V_G-V_x)/t_{\rm ox},\\
I_{Gx}&=\tfrac12 WL A_g E_x|E_x|\exp(-B_g/|E_x|),\\
I_{\rm ii}&=\alpha I_{\rm ch}\,o\,\exp(-V_i/D),\\
I_{Bx}&=I_{Bx}^{\rm pn}-\tfrac12(1\pm o)I_{\rm ii}.
\end{aligned}
\tag{481}
$$

汲端用加號，源端用減號。$A_g=5\times10^{-7}$ A/V²，$B_g=2.6\times10^{10}$ V/m，$\alpha=0.001$，$V_i=3$ V，$t_{\rm ox}=9$ nm。零場或 $D=0$ 時對應的啟動因子及其導數均以零延伸，極小值在浮點下溢前回傳零。這使 $|E_x|$ 的符號切換不會引入一階折角。漏電參數只供檢查量綱、方向、守恆與導數，不能由這張示範卡預測待機功耗或崩潰。

## 電路如何使用偏導

`Bench` 支援指定節點電壓以及四端 MOS、線性 R、C 的自由節點。端點重複接到同一節點時，對應列與欄會累加。令 $\mathbf i,\mathbf q$ 為組裝後的導通電流與節點電荷

$$
\begin{aligned}
G&=\partial\mathbf i/\partial\mathbf v,\qquad
C=\partial\mathbf q/\partial\mathbf v,\qquad Y=G+\mathrm{i}\omega C,\\
\mathbf f_{k+1}&=\mathbf i_{k+1}
 +(\mathbf q_{k+1}-\mathbf q_k)/\Delta t,\qquad
J_{k+1}=G_{k+1}+C_{k+1}/\Delta t .
\end{aligned}
\tag{482}
$$

DC 在自由節點求 $\mathbf i=0$，AC 用工作點的 $Y$，暫態用後向 Euler 和已接受的前一步電荷。Newton 每步最大電壓變動限制於 0.25 V，同時檢查殘差不超過 1 pA、未阻尼修正不超過 1 nV。小殘差時仍求解線性系統，遇到浮接造成的奇異矩陣會報錯。

```python
from examples.bsim3_compare.bench import inverter

b = inverter()
bias = {"0": 0., "in": 1.65, "vdd": 3.3}
x = b.dc(bias)
print(x.voltage["out"])
print(b.ac(x, {"in": 1.}, 1e6)["out"])
y = b.step({**bias, "in": 1.7}, 25e-12, x)
print(y.voltage["out"])
```

圖中的反相器 $L=1$ μm，NMOS、PMOS 寬度依序為 10、20 μm，負載 0.5 pF。133 點 DC 掃描由 3.3 V 降至接近 0 V。輸入 1.65 V 時，輸出 2.161 V，低頻增益 −58.87 V/V，幅值降至低頻的 $1/\sqrt{2}$ 時約 8.10 MHz。準靜態外推到高頻只作矩陣檢查。

輸入於 1–2 ns 線性上升，6–7 ns 下降，計算至 12 ns。以 1.65 V 交越點線性內插傳播延遲。電容耦合造成的過衝保留在解中，25 ps 步長的輸出範圍為 −0.031 至 3.349 V。

| 步長 | 輸出下降延遲 | 輸出上升延遲 | 與上列共同時刻的最大輸出差 | 最大 KCL 殘差 |
| ---: | ---: | ---: | ---: | ---: |
| 100 ps | 619.4 ps | 569.4 ps | — | 0.814 pA |
| 50 ps | 641.9 ps | 592.1 ps | 106.9 mV | 0.937 pA |
| 25 ps | 653.0 ps | 603.3 ps | 51.9 mV | 0.935 pA |

步長減半時波形差也約減半。即使每步都滿足 KCL，延遲仍有時間離散誤差。這是本分支獨立電路驗證。共用電路求解器、GUI 和跨模組介面均未修改。

## 驗證與適用範圍

### BSIM3 對照

以 ngspice 44.2 的 BSIM3v3.3.0 和[示範卡](../examples/bsim3_compare/demo.mod)比較本徵量。$W=20$ μm，$T=300.15$ K，每條曲線取 1.8 至 3.3 V 間 16 個等距汲壓。對每個量先將 RMSE 除以該條參考曲線的最大絕對值，再跨曲線取中位數。$\partial Q_G/\partial V_D$ 可能很接近零，故保留絕對 RMSE 的中位數。此處記錄帶符號的偏導，未按電路電容慣例改號。

- 先用 $L=0.5,1,5$ μm 共 10 條 NMOS 曲線選擇 $\lambda_L$。開啟原 DIBL，依序取 0、15、25、50、75、100 nm/V，$g_{ds}$ 指標為 78.86%、63.69%、54.36%、44.06%、57.41%、74.90%。以這個指標選 50 nm/V。
- 再固定參數，另取 $L=0.55,1.8,2.8,4.7$ μm，$V_{GS}=3,3.25$ V，$V_{SB}=0,2$ V 的全部組合。PMOS 將各端偏壓鏡射，參考卡改為 `pmos`、`vth0=-0.7` 和 `u0=0.0335`。兩組都只比較開關 CLM 的結果，沿用原 DIBL。

| 曲線 | CLM (nm/V) | $I_D$ | $g_m$ | $g_{ds}$ | $g_{mb}$ | $Q_G$ | $\partial Q_G/\partial V_D$ (fF) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 選參數的 NMOS 10 條 | 0 | 16.27% | 12.82% | 78.86% | 28.28% | 25.85% | 0.045 |
| 同上 | 50 | 14.87% | 9.50% | 44.06% | 21.01% | 27.37% | 0.927 |
| 另測 NMOS 16 條 | 0 | 8.63% | 8.09% | 56.92% | 96.36% | 17.93% | 0.325 |
| 同上 | 50 | 8.83% | 8.30% | 26.84% | 97.03% | 18.97% | 3.423 |
| 另測 PMOS 16 條 | 0 | 8.98% | 7.37% | 58.84% | 97.99% | 18.77% | 0.297 |
| 同上 | 50 | 9.25% | 7.94% | 27.85% | 99.13% | 19.31% | 3.429 |

**輸出電導改善，閘汲電荷偏導誤差增加。** 基板跨導的差距即使關掉 CLM 仍很大。以 $L=1.8$ μm、$V_G=3$ V、$V_D=2.5$ V、$V_B=-2$ V、$V_S=0$ 的 NMOS 為例，本模型與 BSIM3 的 $I_D$ 為 1.451 與 1.504 mA，$g_{mb}$ 卻為 305.94 與 152.01 μS。對示範卡的基板電壓以 1 mV 步長做五點差分，也得到 152.01 μS。後續若有同製程資料，應先分開檢查耗盡電荷和垂直場對遷移率的影響。

### 同時打開 DIBL 與 CLM 會重複嗎

模型只將汲壓造成的能障變化加進 $K$ 一次，CLM 改變輸運距離與電荷位置。兩者都能移動固定電流的閘壓。以 $L=0.55$ μm、$V_{SB}=0$、$I_D=100\,{\rm nA}\times W/L$ 為例，計算 $V_G(0.05\,{\rm V})-V_G(1.8\,{\rm V})$，括號內是汲壓

| DIBL | CLM 關 | CLM 50 nm/V |
| --- | ---: | ---: |
| 關 | 9.259 mV | 9.981 mV |
| 開 | 14.747 mV | 15.469 mV |

兩項都關閉時仍有輸運造成的位移。這一點的 DIBL 增量約 5.488 mV，CLM 約 0.722 mV。若把總位移全用來擬合 DIBL，再加上 CLM 就有重複計入的風險。這項檢查只區分式中的作用位置，不能證明兩組參數可由一條電流曲線獨立辨識。

### 二維 MOSFET 與數值檢查

用獨立的 DEVSIM 2.13.1 漂移擴散算例對照 NMOS，$L=0.55$ μm，$W=20$ μm，氧化層 9 nm，基板受體濃度 $1.7\times10^{17}$ cm⁻³。源汲使用互補誤差函數摻雜，基板與源極接地，閘邊界取 $V_G+0.46$ V。電子與電洞採固定遷移率 400、200 cm²/(V·s)。這個閘邊界偏移與摻雜輪廓為算例假設，未對準臨界電壓或校準高場輸運。

| $V_G$ | $V_D$ | V1.0 | BSIM3 | 二維細網格 |
| ---: | ---: | ---: | ---: | ---: |
| 1 V | 0.05 V | 25.73 μA | 29.09 μA | 102.90 μA |
| 2 V | 1.00 V | 1.882 mA | 1.934 mA | 4.423 mA |
| 3 V | 1.81 V | 4.882 mA | 5.040 mA | 13.252 mA |

[完整 12 點](compact-v1-mos2d.csv)中，8148 與 30512 條方程的粗細網格電流差距相對細網格最大 1.47%，兩網格端電流和的絕對值均低於 $8.57\times10^{-14}$ A。網格差距小於模型間的差距。尚不能用此結果萃取 CLM 或判定哪一個模型接近實測。專案自身的二維四端 MOSFET 尚待介面可用後另行比對。

本徵模型另做 1536 次 Sobol 取樣，涵蓋兩種極性、260、300.15、380 K，長度 0.5–5 μm，正規化後 $V_{GS},V_{DS},V_{SB}$ 各為 0–3.3 V。記錄值皆有限，未見負 $g_{ds}$，最大 $u$ 為 14.14%。測試另涵蓋零汲壓、源汲互換、密集與稀疏 AD、五點差分、365 K 獨立數值積分及舊兩區域算例的兩個反例。這些證據限於受測條件。強累積或大幅正向基板偏壓可能超出耗盡模型的正表面電位範圍，此時程式會拒絕該工作點。

## 重跑方式

在倉庫根目錄使用 Python 3.12、NumPy 及 SciPy。基本指令輸出 `dc.csv`、`ac.csv`、三個步長的 `pulse_*ps.csv` 和 `stress.csv`。

```sh
export OPENBLAS_NUM_THREADS=1
python3 -B -W error -m unittest tests.test_compact tests.test_compact_bench -v
python3 -B -W error -m unittest discover -v
python3 -B -W error -m examples.bsim3_compare.compact_report /tmp/compact-v1
```

若系統已有 `libngspice`，在最後一行加入 `--bsim3` 產生 `bsim.csv` 及 `shift.csv`。以下選用的二維比較另需 LAPACK、BLAS 與 DEVSIM。兩次網格各在新行程執行，`--grids` 也會啟用 BSIM3 並比對網格的偏壓與守恆。

```sh
python3 -B -m pip install --no-cache-dir --no-deps --target /tmp/v11-devsim devsim==2.13.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for level in 1 2
do
  PYTHONPATH=/tmp/v11-devsim DEVSIM_MATH_LIBS=liblapack.so.3:libblas.so.3 \
    python3 -B -m examples.bsim3_compare.mos2d "/tmp/cmos$level.json" --refinement "$level"
done
python3 -B -W error -m examples.bsim3_compare.compact_report /tmp/compact-v1 \
  --bsim3 --grids /tmp/cmos1.json /tmp/cmos2.json
```
