# 如何分辨通道長度調變和能障降低

目前研究版採用的[有限偏壓 CLM、電荷分配與 DIBL 開關比較](compact-v1.md)接續本文的一階推導。

接續的[漸變通道近似檢查](compact-gradual.md)以式（429–437）估算汲端的橫向電位曲率，並比較同一組曲線的電導差值換號與基板反偏位移。

**Researching · 2026-12-26 · `compact-ml`**　以 `7f71465` 的[局部輸運](compact-local-slope.md)與[高場擴散基準](compact-diffusion.md)為起點。保留均勻摻雜、D-Avg、$\rho_D=1$、原有 DIBL 和 $F=1$。以下是[獨立的一階試算](../examples/bsim3_compare/clm.py)，尚未選定有限偏壓下的 CLM 公式。

**同一個輸出電導，可以對應完全不同的儲存電荷。** 在短通道例 C，把額外的輸出電導全歸給有效通道縮短，反轉電荷量隨汲壓下降。若全歸給源端能障降低的等效閘壓，反轉電荷量反而上升。日後有 MOSFET 元件模擬時，值得先查載子密度的空間積分和源端能障。

![長通道的輸出電導有時已經過大。短通道例若逐點補足電導差額，兩種假設對移動電荷量斜率的預測符號相反。](figures/compact-clm.png)

左、中圖比較原電導。右圖在每個汲壓各自把中圖兩條線的差額補足，才比較電荷斜率。虛線標出 1.81 V。左圖沿用 A、B 的尺寸和閘壓，中、右圖用 C。$M=-(Q_D+Q_S)>0$ 表示電子反轉電荷的**總量**，單位 C。$M'=dM/dV_D$ 保留正負號，單位 F，固定 $V_G,V_B,V_S$。它與單一端點的 $C_{gd}$ 不同。

## 一段高場區等於少了一段通道嗎

取正向 $V_{DS}>0$，位置從源端 $x=0$ 到汲端 $x=L$。$h=|Q_{\rm inv}(x)|/C_{\rm ox}$ 表示每單位面積的反轉電荷量除以氧化層電容密度。令 $E=d\psi/dx$，$n=-dh/d\psi$，$E_c=v_{\rm sat}/\mu_{\rm eff}$，$U_c=LE_c$，$j=I_0/(WC_{\rm ox}v_{\rm sat})$。由[式（405–407）](compact-local-slope.md#對端點電壓微分)得

$$
p=\frac{jE_c}{E},\quad w=\frac p n,\quad
U_c j=\int_{h_d}^{h_s} w(h,j)\,dh,\qquad
D=U_c-\int_{h_d}^{h_s} w_j\,dh \ge U_c>0 .
\tag{420}
$$

先做一個受控變動。令輸運長度為 $(1-s)L$，固定兩端的 $h$、沿通道的靜電關係 $K=h+\psi+\gamma\sqrt\psi$、遷移率和飽和速度。長度只進入輸運積分和電荷的物理位置。若把短了的 $L$ 餵回整個模型，連原有的臨界電壓及 DIBL 都會改變。對 $(1-s)U_c j(s)$ 與右邊積分在 $s=0$ 微分，

$$
\kappa=\frac{U_c}{D},\qquad
j_s=\left.\frac{\partial j}{\partial s}\right|_0=\kappa j,\qquad
I_s=\kappa I_0,\qquad 0<\kappa\le 1 .
\tag{421}
$$

下標 $s$ 在 $j_s,I_s,M_s$ 表示對縮短比例的偏導。低場 $w_j$ 趨於零，回到 $I\propto1/L$ 的局部結果。漂移速度接近上限後，縮短相同比例的通道，電流的相對增幅通常較小。例 C 的 $\kappa=0.624$，縮短 1% 對應約 0.624% 的一階電流增幅。

**接著讓分界點上的電位一起移動。** 若末段佔全長的比例為 $u$，分界在 $L(1-u)$。假設末段仍滿足相同的截面靜電關係，電位隨位置的斜率為 $E_t$，則積分下限變成 $h_d+n_d E_t Lu+O(u^2)$。利用 $w_d n_d=p_d$ 和 $E_d=E_c j/p_d$，

$$
D\left.\frac{dj}{du}\right|_0
=U_c j-p_dE_t L,\qquad
\left.\frac{dI}{du}\right|_0
=\kappa I_0\left(1-\frac{E_t}{E_d}\right).
\tag{422}
$$

若只是切出原曲線的一段，$E_t=E_d$，兩項正好抵消。這也適用於四端電荷的一階變動。把末段從原積分拿掉，再依原位置補回去，邊界貢獻相消，電流也沒有改變。**看到汲端電場集中，還無法推斷有效通道短了多少。** [式（419）](compact-diffusion.md#同時檢查電性與空間尺度)的 $s_{10}$ 只量表面電位變化的跨距。

以下的 $s$ 代表**等效**縮短。上述固定靜電假設下 $ds=(1-E_t/E_d)\,du$。取 $E_t=0$ 是量出式（421）這個方向的方法，沒有假設無場的有限尾段可以傳送直流電流。若高場區破壞了漸變通道近似，$K$ 或 $n$ 也會改變，式（422）便不足以描述它。

## 為何反轉電荷量會下降

令 $A=WL C_{\rm ox}$。由 $dx/L=-w\,dh/(U_c j)$，先算縮短後的主通道，再補上一小段保有原汲端電荷密度的區域。因為 $h$ 在邊界連續，這一小段內的電荷密度斜率只影響二階以上的項。固定端點時，

$$
M(s)=\frac{A}{U_c j(s)}\int_{h_d}^{h_s}h\,w(h,j(s))\,dh
     +As h_d+O(s^2).
\tag{423}
$$

用式（421）微分。由 $w_j\le 0$ 得 $\Phi=w-jw_j>0$，又 $\int\Phi\,dh=jD$，所以

$$
M_s=-A\,
\frac{\displaystyle\int_{h_d}^{h_s}(h-h_d)\Phi\,dh}
     {\displaystyle\int_{h_d}^{h_s}\Phi\,dh}<0 .
\tag{424}
$$

直觀上，每少掉一點主通道，失去的電荷密度是沿途 $h$ 的加權平均，補回的只有汲端較小的 $h_d$。若尾段電荷密度不連續，或同時出現額外能障降低，總斜率就不能只靠這個符號判斷。零汲壓時兩端相同，$M_s$ 的極限為零。程式沿用正規化求積權重，沒有直接計算式（424）的 $0/0$。

### 四端分配和電場

用 $q_i$ 表示主通道長 $(1-s)L$ 時，按該區間歸一化的 [Ward–Dutton 電荷](compact-ward-dutton.md#四端電荷與一階偏導)。移到全長後，汲端權重為 $x/L=(1-s)\xi$，尾段內的平均權重是 $1-s/2$。設 $q_t=-As h_d$、$y_d=\sqrt{\psi_d}$，用端點常值延伸來做數值差分，

$$
\begin{aligned}
Q_D&=(1-s)q_D+(1-s/2)q_t,&
Q_S&=q_D+q_S+q_t-Q_D,\\
Q_B&=q_B-As\gamma y_d,&
Q_G&=-(Q_D+Q_S+Q_B).
\end{aligned}
\tag{425}
$$

只使用 $s=0$ 附近的一階結果。源端有尾段時交換 $D,S$。算例明確指定哪一端有尾段，避免在 $V_{DS}=0$ 依電壓符號硬切換。對非零 $E_t$ 僅在 $u=0$ 傳遞下限偏導。$E_t=E_d$ 時的抵消是檢查實際位置和電荷面積是否正確的獨立方法。

令 $e_d=E_d/E_c$、$b_d=n_d U_T$。從式（414）在 $\rho_D=1$ 直接微分，

$$
de_d=\frac{dj-e_d\big[dh_d/\sqrt{1+e_d^2}+db_d\big]}
{h_d/(1+e_d^2)^{3/2}+b_d},\qquad
dE_d=E_c\,de_d+e_d\,dE_c .
\tag{426}
$$

分母為正。$E_d$ 是主通道輸運式在原汲端電荷下推得的參考場。它無法替代二維元件中真正的峰值電場，尤其不能用來推斷碰撞游離。

## 用兩個量測方向分辨兩種機制

在每個工作點都從 $s=0$、額外閘壓 $V_{\rm eq}=0$ 出發。後者只表示能障降低的**閘壓等效量**。增加 $V_{\rm eq}$ 時，重新計算兩端靜電與 D-Avg，故其偏導等於閘壓偏導。原有[汲壓相關的閘壓修正](compact-saturation.md#固定外層關係)已含在基準斜率 $g_0,M'_0$。以下只分析額外效應。

$$
\lambda=\frac{ds}{dV_D},\qquad \eta=\frac{dV_{\rm eq}}{dV_D},\qquad
\begin{bmatrix}g_{ds}-g_0\\ M'-M'_0\end{bmatrix}
=
\begin{bmatrix}\kappa I_0&g_m\\ M_s&M_G\end{bmatrix}
\begin{bmatrix}\lambda\\\eta\end{bmatrix},
\qquad M_G=\frac{\partial M}{\partial V_G}.
\tag{427}
$$

$\lambda$ 的單位為 $\mathrm{V}^{-1}$，$\eta$ 為 V/V。只給第一列有無限多組解。當 $g_m,M_G>0$ 時，式（424）保證兩欄線性獨立。若希望兩個額外修正都非負，令 $\Delta g=g_{ds}-g_0>0$，則

$$
M'_0+\frac{\Delta g}{\kappa I_0}M_s
\ \le\ M'\ \le\
M'_0+\frac{\Delta g}{g_m}M_G .
\tag{428}
$$

兩端依序為只加 CLM、只降低能障。兩者合用時，電荷斜率是兩端按額外電導占比的加權平均。$\Delta g<0$ 時兩者都無法補救。$\Delta g=0$ 且兩者都非負時，只允許零修正。零汲壓時電流列全零，無法反推。極弱反轉時訊號太小，應另外估計數值及量測誤差。

### 三個工作點

$W=20\,\mu\mathrm m$，$T=300.15$ K。使用 [ngspice 44.2](../examples/bsim3_compare/reference.py)、[BSIM3v3.3.0 示範卡](../examples/bsim3_compare/demo.mod)，`capmod=3`、`xpart=0`、關閉重疊及接面電容。用其本徵端點電荷和 $Q_G+Q_B$ 作 $M$ 的對照。BSIM3 的電容模型與直流模型有各自的近似，該和只能作為端點比較量。電流、電荷的絕對量也要一併檢查。

| 例 | $L$ (μm) | $V_{GS},V_{DS},V_{SB}$ (V) | $I_0$ / BSIM3 (μA) | $M_0$ / BSIM3 (fC) | $g_0$ / BSIM3 (μS) | $\kappa$ |
|---|---:|---|---:|---:|---:|---:|
| A | 4.7 | 3.25, 1.81, 0 | 1136.06 / 976.61 | 569.44 / 571.77 | 74.16 / 19.66 | 0.961 |
| B | 4.7 | 3.25, 2.10, 0 | 1143.21 / 980.88 | 566.89 / 571.27 | 1.06 / 11.52 | 0.956 |
| C | 0.55 | 3.00, 1.81, 2 | 3271.74 / 3877.53 | 48.12 / 45.15 | 9.37 / 203.73 | 0.624 |

令 $g_{ds}$ 恰為示範卡數值，逐點代入式（427）。下表的 $\lambda$ 和 $\eta$ 各自在另一項為零時求得。$M'$ 欄單位皆為 fF。表中從未把單點微分值積成有限偏壓的電流曲線。

| 例 | 只加 CLM 的 $\lambda$ (1/V) | 只降能障的 $\eta$ (V/V) | $M'_0$ | 只加 CLM 的 $M'$ | 只降能障的 $M'$ | BSIM3 的 $M'$ |
|---|---:|---:|---:|---:|---:|---:|
| A | 無非負解 | 無非負解 | −26.598 | — | — | −3.027 |
| B | 0.00957 | 0.01323 | −0.457 | −5.759 | +2.743 | −0.902 |
| C | 0.09522 | 0.06526 | +0.105 | −4.104 | +2.273 | +0.161 |

- **A**　轉折區的基準電導已偏高。單獨硬解會得到 $\lambda=-0.04994$ 或 $\eta=-0.07434$。優先檢查轉折發生的位置和電位分布。
- **B**　同一長通道多加 0.29 V，差額已換號。若把示範卡兩個斜率都代入，聯立解為 $(0.00410,0.00756)$。
- **C**　額外電導 $194.36$ μS。只加 CLM 時，若天真地從 $I\propto1/L$ 估計，會得到 $0.0594$ /V，漏掉速度飽和對長度靈敏度的削弱。兩個斜率的聯立解為 $(0.03154,0.04364)$。只加 CLM 和只降能障時，式（426）給出的 $dE_d/dV_D$ 分別為 2.96 和 3.38 $\mu\mathrm m^{-1}$，基準為 0.155 $\mu\mathrm m^{-1}$。兩者場的變化方向相同，電荷提供了更清楚的區分。

聯立解只回答兩個局部斜率能否同時解釋。例 C 的基準與示範卡還差約 606 μA，不能據此宣稱找到了實際的 CLM 或 DIBL 參數。

**元件模擬需要分辨多小的差別？** 在例 C 的 1.81 V 兩側各取 10 mV，用兩端的 $M$ 相減。依上述一階預測，只加 CLM 得 $-0.0821$ fC，只降能障得 $+0.0455$ fC，兩種預測相距約 **0.128 fC**，僅佔原電荷量的 0.27%。這是估算解析度的例子。可先比較 5、10、20 mV 的中心差分和至少兩級網格，確認斜率的方向能否穩定辨識。

### 二十條曲線的檢查

沿用[垂直摻雜對照](compact-vertical.md#二十條輸出曲線)的五種長度、兩個閘壓和兩個基板反偏。每條取 1.800 到 3.275 V，每 25 mV 一點。1,200 點中 $g_m,M_G$ 全為正，$\kappa$ 範圍 0.519–0.976。以 1 和 2 mV 步長分別做五點差分，示範卡 $M'$ 最大差 $3.39\times10^{-24}$ F 以內。

| 觀察 | 點數 |
|---|---:|
| 基準 $g_0$ 已高於示範卡 | 15 |
| 需要正的額外電導 | 1,185 |
| 其中，兩項各自補齊電導後，總 $M'$ 一負一正 | 1,165 |
| 其中，示範卡 $M'$ 落在式（428）區間 | 1,169 |
| 其中，電導可補足但電荷斜率落在區間外 | 16 |

後三列都以 1,185 點為母集，符號和落在區間內是不同的判準。另將兩模型各自的 $g_{ds}/I_D$ 相比，有 4 點的大小關係與直接比電導不同。每列以 $I_0,M_0$ 分別歸一化後，式（427）兩欄夾角的正弦最小為 0.968。這只反映這組強反轉試算的方向易分辨，沒有涵蓋儀器雜訊、電荷定義誤差或其他機制。

## 日後用 MOSFET 元件模擬做三方比對

**目前只有緊湊模型與 BSIM3 的數據。** 以下是待驗的物理問題，尚未約定求解器的資料介面。

1. **先對齊邊界。** 記錄實際的氧化層、閘極功函數、幾何與電性長度、接面和摻雜、溫度與接觸電阻。二維電流按寬度換算，固定端點順序 G、D、B、S 和 $V_{SB}=-V_{BS}$。區分內部通道與外部端點的電壓。若示範卡與模擬結構不同，分開列結構差異，避免把所有偏差歸給模型。
2. **先用低場約束參數。** 可從 $V_{DS}=50$ mV 的長短通道轉移曲線開始，用多個 $V_{SB}$ 的臨界位移和耗盡電荷核對 $\gamma$。以線性區電導、移動電荷及多個長度分辨遷移率和串聯電阻。固定同一寬長正規化電流判準，比較高低汲壓的閘壓位移及源端能障。這個位移還含有輸運和電阻效應。
3. **再看空間分布。** 優先重看 A、B、C。在相同的閘下區間，以明定的背景及深度積分過量電子濃度，得到 $h(x)=q\int (n_e-n_{\rm bg})\,dz/C_{\rm ox}$，再求 $M=W C_{\rm ox}\int h(x)\,dx$。避免把源汲重摻雜區、接面及重疊電荷算進來。用同一物理邊界檢查每個汲壓，做網格及偏壓步長加密，確認電流連續與電荷收斂。拿不到內部場或電荷時，只報可觀察的端點比較。
4. **保留未參與校準的整條曲線。** 比較 $I_D/W$、$g_m,g_{ds},g_{mb}$、$M'$、電荷重心和一階偏導。先看差距是否超過網格、步長與背景選擇造成的不確定度，再查式（428）。若元件求解器與緊湊模型共用相同的速度或擴散定律，另找量測或不同物理設定作獨立檢查。

| 保留的推導 | 元件模擬能協助檢查的問題 |
|---|---|
| [式（344）與分離輸運](compact-saturation.md#為何保留舊式作參考) | 汲端漂移飽和後，電子濃度、準費米電位與電流分量如何變化？舊式保留作物理對照，交界曲率問題仍在。 |
| [割線與局部耗盡斜率](compact-local-slope.md)、[垂直摻雜](compact-vertical.md) | 從截面耗盡電荷和表面電位估計 $n$，檢查基板反偏造成的 $g_{mb}$ 和 $\Delta V_{10}$。另改橫向接面或 LDD，分開看串聯壓降。 |
| [平均與局部垂直場](decisions/scientific/SDR-0003-variation.md#平均與局部垂直場的取捨)、[場相依擴散](compact-diffusion.md) | 比較相近 $I_D$ 下的垂直場、沿程電荷梯度與 $s_{10}$，檢查高場區是否解析得出來。 |
| [原輸出倍率](compact-saturation.md#固定外層關係)與式（422–428） | 同一個 $g_{ds}$ 下，$M'$、電荷重心、源端能障、汲端電位降能否同時解釋？檢查一維 $K=h+\psi+\gamma\sqrt\psi$ 沿程的偏差，找出漸變通道近似失準的位置。 |

若只取一個先驗證，建議在 C 附近比較 $M'$ 和源端能障，再到 A、B 檢查偏差為何換號。這樣能保留先前各種推導的可檢驗預測，也能避免為了貼近一張示範卡就把所有修正一起加進模型。

## 數值核對及重跑

從倉庫根目錄執行 `python3 -B -W error -m unittest tests.test_bsim3_clm -v`。[九項測試](../tests/test_bsim3_clm.py)涵蓋式（421、424）的獨立積分、原區間切分的抵消、五點差分、零汲壓、源汲互換、四端守恆、非法輸入與例 C。以下兩段各自可用 `OPENBLAS_NUM_THREADS=1 python3 -B -W error` 執行。

<details>
<summary>重跑 BSIM3 和兩種等電導假設</summary>

在獨立 Python 3.11 以上程序執行，需 libngspice。先用原始 1 mV 掃描驗證偏壓、電流與端點偏導，再計算電荷差分。每個工作點先輸出基準 $(I,M,E_d)$ 和它們對 $(V_D,s,V_{\rm eq})$ 的偏導矩陣，再輸出 BSIM3 的 $(I,M,g_{ds},M'_{1\,\rm mV},M'_{2\,\rm mV})$、兩個單獨解及對應的斜率、聯立解與夾角正弦。全用 SI 單位。圖左取 1740–2160 mV 每 5 mV，圖中與圖右取 1400–3200 mV 每 10 mV。

```python
import os
from contextlib import chdir
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from ADEngine import ADContext
from examples.bsim3_compare import reference as ref, clm

pairs = list(product((.55, 1., 1.8, 2.8, 4.7), (3., 3.25), (0., 2.)))
scans = [ref.Sweep(f"c{i}",l*1e-6,"vd",g,-b) for i,(l,g,b) in enumerate(pairs)]
data = {}
with TemporaryDirectory() as tmp, chdir(tmp), patch.dict(os.environ, HOME=tmp, SPICE_SCRIPTS=tmp):
    Path("spinit").write_text("* isolated\n",encoding="ascii")
    ref._worker(scans,ref.VECTORS)
    for s in scans:
        rows = np.loadtxt(s.name+".dat")
        ref.validate(s,rows)
        data[s.name] = dict(zip(ref.VECTORS,rows[:,1:].T))

def measure(s,mv):
    p = data[s.name]
    m = p["qg"] + p["qb"]

    def slope(step):
        i = mv
        return (m[i-2*step]-8*m[i-step]+8*m[i+step]-m[i+2*step])/(.012*step)

    ctx = ADContext("dense",6)
    g,d,b,u,f,h = [ctx.Var(x,i) for i,x in enumerate((s.fixed,mv*.001,s.vb,0.,0.,0.))]
    i,(qg,qd,qb,qs),e = clm.probe(g,d,b,u,length=s.length,shortening=f,lowering=h)
    z = (i,-(qd+qs),e)
    a = np.array([[x.getDeriv(i) for i in (1,4,5)] for x in z])
    refvals = np.array([p["id"][mv],m[mv],p["gds"][mv],slope(1),slope(2)])
    return np.array([float(x) for x in z]),a,refvals

def compare(s,mv):
    z,a,t = measure(s,mv)
    delta = t[2:4]-a[:2,0]
    jac = a[:2,1:]
    single = delta[0]/jac[0]
    slopes = a[:,0,None]+a[:,1:]*single
    both = np.linalg.solve(jac,delta)
    mat = jac/z[:2,None]
    sine = abs(np.linalg.det(mat))/np.prod(np.linalg.norm(mat,axis=0))
    return z,a,t,single,slopes,both,sine

for idx,mv in ((18,1810),(18,2100),(1,1810)):
    print(pairs[idx],mv,*compare(scans[idx],mv))

samples = [compare(s,mv) for s in scans for mv in range(1800,3300,25)]
z,a,t,single,slopes,both,sine = map(np.array,zip(*samples))
pos = t[:,2]>a[:,0,0]
ok = (both>=0).all(axis=1)
print("total/higher g/both feasible/opposite signs",len(pos),pos.sum(),ok.sum(),
      (pos & (slopes[:,1,0]<0) & (slopes[:,1,1]>0)).sum())
print("kappa",np.percentile(a[:,0,1]/z[:,0],[0,50,100]))
print("sine",np.percentile(sine,[0,50,100]))
print("BSIM dM diff",abs(t[:,3]-t[:,4]).max())
print("signs",a[:,0,1:].min(),a[:,1,1].max(),a[:,1,2].min())
print("normalized checks",np.count_nonzero((t[:,2]/t[:,0] > a[:,0,0]/z[:,0])!=pos))
```

</details>

<details>
<summary>重跑 2,450 個偏壓點的四端和末段檢查</summary>

32 點換元對 192 點原座標，電流和電荷的端點偏導最大絕對差分別為 $2.88\times10^{-16}$ S、$3.29\times10^{-27}$ F 以內。對無因次縮短量的偏導最大差分別為 $6.92\times10^{-16}$ A、$9.40\times10^{-27}$ C 以內。設定 $E_t=E_d$ 後，$|\partial I/\partial u|$ 最大 $3.73\times10^{-14}$ A，四端 $|\partial Q_i/\partial u|$ 最大 $1.05\times10^{-24}$ C 以內。非零殘差含求積與浮點誤差。

前兩組各十個最大絕對差，先比原座標，再比 Dense 正向與 Sparse 反向。每組依次為電流及其對端點、縮短量、額外閘壓的偏導，四端電荷及其相同偏導，最後是參考場與其所有偏導。末四個數為切分後電流與電荷的殘差、四端電荷與各欄偏導的和之最大絕對值、各列端點偏導和的最大絕對值。

```python
from itertools import product
import numpy as np
from ADEngine import ADContext
from examples.bsim3_compare import clm

def sample(v, length, order=32, mapped=True, reverse=False, cut=0.):
    ctx = ADContext("sparse") if reverse else ADContext("dense",6)
    vg,vd,vb,vs,f,h = [ctx.Var(x,i) for i,x in enumerate((*v,0.,0.))]
    i,q,e = clm.probe(vg,vd,vb,vs,length=length*1e-6,shortening=f,lowering=h,
                      order=order,mapped=mapped,at_source=reverse,tail_field=cut)
    return np.array([[float(x),*(x.getDeriv(j) for j in range(6))] for x in (i,*q,e)])

def errors(a,b):
    d = abs(a-b)
    return [d[0,0],d[0,1:5].max(),d[0,5],d[0,6],d[1:5,0].max(),
            d[1:5,1:5].max(),d[1:5,5].max(),d[1:5,6].max(),d[5,0],d[5,1:].max()]

grid = product([.5, .6, 1., 1.5, 3., 4.7, 5.],
               [.1, .6, .9, 1.2, 2., 3.25, 3.3],
               [0., 1e-7, .001, .05, .1, .5, 1.8, 1.81, 2.5, 3.3],
               [0., .5, 1., 2., 3.3])
rows = []
for l,g,d,b in grid:
    v = [g,d,-b,0.]
    a = sample(v,l)
    ref = sample(v,l,192,False)
    rev = sample([g,0.,-b,d],l,reverse=True)
    rev[[0,5]] *= -1
    cut = sample(v,l,cut=a[5,0])
    q = a[1:5]
    rows.append(errors(a,ref)+errors(a,rev[[0,1,4,3,2,5]][:,[0,1,4,3,2,5,6]])+
                [abs(cut[0,5]),abs(cut[1:5,5]).max(),max(abs(q.sum(0))),
                 max(abs(q[:,1:5].sum(1)))])
assert np.isfinite(rows).all()
print(len(rows),np.max(rows,axis=0))
```

</details>
