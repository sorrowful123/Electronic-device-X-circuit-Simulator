# 把橫向電通量加回通道之後

接續的[汲端接面與夾止區](compact-junction.md)以式（450–460）檢查外加汲壓如何傳進閘下，並在有內建電場時核對熱平衡。

**Researching · 2026-12-26 · `compact-ml`**　基準 `609c8a4`。延續[漸變通道近似檢查](compact-gradual.md)的 A、B、C。先保留原端點，用[獨立的一維邊值問題](../examples/bsim3_compare/lateral.py)聯立求解通道電位、反轉電荷和電流，再單獨擾動汲端電位。另用[原模型的控制實驗](../examples/bsim3_compare/access.py)檢查基板對遷移率的影響和源汲串聯電阻。沒有重擬合、替換直流核心或更動跨模組介面。

**短通道 C 的汲端電場從 47.27 降至 10.91 V/μm，輸出電導卻只從 9.37 升至 10.14 μS。** 原端點方程使汲端表面電位幾乎不再隨汲壓上升。即使電位在通道內重新分布，電導仍幾乎全由既有 DIBL 決定。這是目前的邊界條件造成的限制，尚未用二維元件模擬驗證。

![相同的源汲端點，橫向通量讓電位降分布在較長的區間。兩條緊湊模型曲線的轉折位置不同，深飽和電導仍遠低於示範卡。](figures/compact-lateral.png)

左、中圖為 C 的汲端最後 80 nm，往右靠近汲端。右圖取相同的 0.55 μm NMOS，$V_{GS}=3$ V、$V_{SB}=2$ V，垂直虛線為 1.81 V。三例均取 $W=20$ μm，$T=300.15$ K。

## 先固定兩端，只改通道內部

取 $x$ 自源端指向汲端，$z$ 為進入矽內的深度。$E=d\psi/dx$ 表示表面電位梯度，$h=|Q_{\rm inv}(x)|/C_{\rm ox}$，$\ell=\varepsilon_{\rm si}/C_{\rm ox}$。沿用[式（429–432）](compact-gradual.md#從二維方程看省略的項)的均勻耗盡近似和擬合的 $\gamma$。把 Poisson 方程沿深度積分，假設耗盡層底部沒有電場，表面用氧化層邊界與薄層反轉電荷。令 $F_x$ 為橫向電位梯度在深度上的積分乘以 $\ell$，

$$
\begin{aligned}
K-\psi &= h+\gamma\sqrt{\psi}-\frac{dF_x}{dx},\\
F_x&=\ell\int_0^{d(x)}\frac{\partial\Psi}{\partial x}\,dz
 \simeq \frac{\ell d(x)}{2}E
 =\frac{\ell^2}{\gamma}\sqrt{\psi}\,E .
\end{aligned}
\tag{438}
$$

$F_x$ 的單位是 V·m，符號依電位梯度。上式第一行表示從閘極進入的通量和兩側通量一起平衡截面電荷。第二行用原垂直拋物線估算橫向通量，$d=2\ell\sqrt\psi/\gamma$。只在估通量和耗盡寬度時借用垂直剖面，沒有要求它在每個深度都滿足二維方程。原式與這個近似都不含接面幾何、LDD 或載子加熱。

**放寬靜電關係後，輸運也要一致。** 原本 $dh/dx=-nE$ 依賴局部閘壓方程，現在必須保留真正的電荷梯度。取[分離漂移與擴散](compact-saturation.md#分開漂移與擴散)，$\rho_D=1$，保留 D-Avg、$F=1$、原有 DIBL、$v_{\rm sat}$ 和 $E_c=v_{\rm sat}/\mu_{\rm eff}$。$\mu_{\rm eff}$ 由原端點算出，每個工作點沿程固定，

$$
e=E/E_c,\qquad
j=\frac{I_D}{W C_{\rm ox}v_{\rm sat}}
  =\frac{h e}{\sqrt{1+e^2}}-\frac{U_T}{E_c}\frac{dh}{dx},
\qquad \frac{dj}{dx}=0 .
\tag{439}
$$

保留原端點 $(\psi_s,h_s),(\psi_d,h_d)$，每一端仍滿足 $K=h_i+\psi_i+\gamma\sqrt{\psi_i}$ 及原有 Boltzmann 關係。式（438）是二階，式（439）是兩條一階方程。四個端點條件剛好決定通道剖面和電流。沒有另設夾止點、輸出倍率或曲率開關。

### 零汲壓也可用的座標

令 $t=x/L$，注意這裡 **$t$ 是位置**。$y=\sqrt\psi$，$D=\psi_d-\psi_s$，$\nu=1+\gamma/(y_s+y_d)$，$\Delta h=h_s-h_d=\nu D$，$r=\ell/(L\sqrt{\gamma})$，$U_c=L E_c$。定義未知函數 $P,Z,H,J$，上點表示對 $t$ 微分，

$$
\psi=\psi_s+D P,\qquad Z=r y\dot P,\qquad
h=(1-H)h_s+H h_d,\qquad j=\frac{D}{U_c}J .
\tag{440}
$$

由 $F_x=LrD Z$ 和 $y-y_s=DP/(y+y_s)$ 得到可以直接計算的系統，

$$
\begin{aligned}
\dot P&=\frac{Z}{r y},&
\dot Z&=\frac{[1+\gamma/(y+y_s)]P-\nu H}{r},\\
e&=\frac D{U_c}\dot P,&
\dot H&=\frac{J-h\dot P/\sqrt{1+e^2}}{\nu U_T},\qquad \dot J=0 .
\end{aligned}
\tag{441}
$$

源端 $P=H=0$，汲端 $P=H=1$。用原對數平均求 $\Delta h$，導數用 $dh_s-dh_d$，均不需除以 $D$。當 $V_{DS}=0$，解為 $P=H=t$、$Z=r y_s$、$J=h_s+\nu U_T$。配合 $dD/dV_D=h_s/(h_s+\nu U_T)$ 可得

$$
I_D(0)=0,\qquad g_{ds}(0)=\frac{W}{L} C_{\rm ox}\mu_{\rm eff}h_s .
\tag{442}
$$

因此這個修正保留原模型的零汲壓電導。即使飽和區改變，也不能靠它校準線性區的初始斜率。

### 電荷和端點偏導

$A=WLC_{\rm ox}$，$M=A\int_0^1 h\,dt$ 為正的反轉電子總量。對移動電荷沿用 [Ward–Dutton](compact-ward-dutton.md#四端電荷與一階偏導)。另外假設通道兩側的位移通量分別由兩端收集，忽略接面及重疊電荷。由式（438）積分可得

$$
\begin{aligned}
Q_D&=-A\int_0^1 t h\,dt+A rD Z(1),\\
Q_S&=-A\int_0^1 (1-t)h\,dt-A rD Z(0),\\
Q_B&=-A\gamma\int_0^1 y\,dt,\qquad
Q_G=A\int_0^1(K-\psi)\,dt=-(Q_D+Q_S+Q_B).
\end{aligned}
\tag{443}
$$

這個分配是準靜態研究假設。$Q_G+Q_B=M-ArD[Z(1)-Z(0)]$，因此端點電荷和與實際的移動電荷量要分開比較。C 得 $M=47.17$ fC，$Q_G+Q_B=45.32$ fC。兩者相差 1.85 fC，遠大於[上一輪](compact-clm.md#三個工作點)估算要分辨的 0.128 fC 訊號。後者是電荷的變化量，驗證前須扣除隨偏壓變化的通量貢獻。

算例以 SciPy `solve_bvp` 進行三次多項式配點求解。收斂後固定網格，將離散殘差寫成 $\mathcal R(U,p)=0$，$U$ 是網格上的四個未知量，$p$ 為端點靜電、輸運輸入和邊界值。對每個參數同時解線性方程，

$$
\mathcal R_U U_p=-\mathcal R_p,\qquad
\frac{dY}{dV_i}=(Y_p+Y_U U_p)\frac{dp}{dV_i}.
\tag{444}
$$

解析殘差及電荷積分以複步長 $10^{-24}$ 算方向偏導。用一次稀疏 LU 處理所有右端，再將電流與電荷偏導接回 Dense 或 Sparse Dual Number。沒有對自適應網格或 Newton 迭代次數微分。這條路徑要解整條通道，只作物理與數值對照，未接入電路模擬器。

## 為什麼電場改了，輸出電導仍偏小

A、B 取 $L=4.7$ μm、$V_{GS}=3.25$ V、$V_{SB}=0$，$V_{DS}$ 分別為 1.81、2.10 V。C 取 $L=0.55$ μm、$V_{GS}=3$ V、$V_{SB}=2$ V、$V_{DS}=1.81$ V。各欄從左到右為原局部式、聯立式、[BSIM3v3.3.0 示範卡](../examples/bsim3_compare/demo.mod)。電場只列前兩者。

| 例 | 汲端 $E$ (V/μm) | $I_D$ (μA) | $g_{ds}$ (μS) | $g_{mb}$ (μS) |
|---|---:|---:|---:|---:|
| A | 3.36 / 2.17 | 1136.06 / 1138.85 / 976.61 | 74.16 / 97.49 / 19.66 | 260.15 / 257.77 / 136.89 |
| B | 15.38 / 4.34 | 1143.21 / 1151.57 / 980.88 | 1.06 / 2.76 / 11.52 | 270.93 / 272.41 / 136.14 |
| C | 47.27 / 10.91 | 3271.74 / 3508.40 / 3877.53 | 9.37 / 10.14 / 203.73 | 614.99 / 640.24 / 317.95 |

A 的電導差距擴大，B 的差距縮小。C 的 $g_m$ 由 2978.44 升至 3221.77 μS，接近示範卡 3226.87 μS，但 $g_{ds}$ 仍差約 20 倍。用[先前的轉折判準](compact-gradual.md#電導偏差換號是否與橫向項有關)，$V_{10}$ 是 $g_{ds}$ 首次降到其零汲壓值 10% 的汲壓。反偏從 0 變到 2 V 後，十組聯立式只有 $L=0.55$ μm、$V_{GS}=3.25$ V 轉為正位移（+14.66 mV），其餘九組為 −235.36 至 −4.44 mV。示範卡十組皆為正。

### 分開原有 DIBL 與端點的直接反應

令 $\chi=\partial K/\partial V_D$ 為[原有閘壓修正](compact-saturation.md#固定外層關係)的偏導。$V_G$ 僅透過 $K$ 進入模型，且 $\partial K/\partial V_G=1$。固定 $K,V_S,V_B$ 時，端點 Boltzmann 關係和局部閘壓式給出

$$
\begin{aligned}
g_{ds}&=\chi g_m+\left.\frac{\partial I_D}{\partial V_D}\right|_K,\\
\left.\frac{\partial\psi_d}{\partial V_D}\right|_K
 &=\frac{h_d}{h_d+n_d U_T},\qquad
\left.\frac{\partial h_d}{\partial V_D}\right|_K
 =-\frac{n_d h_d}{h_d+n_d U_T}.
\end{aligned}
\tag{445}
$$

在這兩種模型中，固定 $K$ 後，汲壓變化透過汲端狀態傳入，D-Avg 也由同一組端點決定。當 $h_d$ 很小、對端點狀態的靈敏度有界時，第二項會變小。C 的 $h_d=1.67\times10^{-8}$ V，$\chi=0.003146$ V/V。將 $V_G$ 的微擾設為 $-\chi\,dV_D$，聯立式只剩 **0.000182 μS** 的直接反應。不能把通道內的電場大小當成它對外部汲壓的靈敏度。

### 直接擾動汲端表面電位

在正向工作點加入獨立的微小電位 $\delta$，固定汲極準費米電位、$K$、遷移率和源端。取 $\psi_d^*=\psi_d+\delta$，保持載子統計關係 $h_d^*=h_d\exp(\delta/U_T)$，只放寬汲端的局部閘壓約束。因此

$$
P(1)=1+\delta/D,\qquad
H(1)=1-\frac{h_d\,\operatorname{expm1}(\delta/U_T)}{\nu D}.
\tag{446}
$$

這項診斷只在 $D>0$ 的固定工作點附近使用，不參與過零或源汲交換。令 $S_d=\partial I_D/\partial\delta$。若假設電導差距都源自這條路徑，可計算額外需要的局部傳遞率

$$
\alpha=\frac{g_{\rm BSIM}-g_{ds}}{S_d},\qquad
M'_{\rm trial}=\frac{\partial M}{\partial V_D}
              +\alpha\frac{\partial M}{\partial\delta}.
\tag{447}
$$

| 例 | $S_d$ (μS) | 所需 $\alpha$ (V/V) | 原聯立式 $M'$ (fF) | 試算 $M'_{\rm trial}$ (fF) |
|---|---:|---:|---:|---:|
| A | 31.65 | −2.459 | −35.63 | −21.19 |
| B | 39.07 | +0.224 | −1.17 | −4.85 |
| C | 298.41 | +0.649 | +0.102 | −1.031 |

C 對獨立邊界擾動有反應。若額外加 1 mV，一階電流增量約 0.298 μA。A 所需傳遞率卻反號。$\alpha$ 是逐點反推值，不能當作實測或偏壓無關的模型參數。表中 $M'$ 對應真正的反轉電荷量，BSIM3 的 $Q_G+Q_B$ 只能作端點對照。

## 低場的兩個對照

### 基板反偏與遷移率

沿用原局部式，在**同一工作點**固定 D-Avg 的基板輸入，只移除這條路徑的微小變動，保留基板對兩端電荷和局部耗盡斜率的作用。由[式（421）](compact-clm.md#一段高場區等於少了一段通道嗎)，固定實體長度下，

$$
g_{mb}-g_{mb}^{\rm frozen}
=-\kappa I_0 \frac{\partial\ln U_c}{\partial V_B}
=\kappa I_0\frac{\partial\ln\mu_{\rm eff}}{\partial V_B}.
\tag{448}
$$

這是導數分解，原電流不變。另在獨立程序只改 BSIM3 的 [`uc=0`](../參考用/other/BSIM3v330/b3ld.c#L736)，驗證顯式的基板遷移率項。改卡後電流也可能不同，與局部式凍結偏導實驗的意義有別。兩組實驗皆以 $g_{mb}=\partial I_D/\partial V_B$ 為正向定義。

### 源汲電阻

在原局部式外每端加相同的固定電阻 $R$。$V_{Di}=V_D-RI$、$V_{Si}=V_S+RI$，用內部電壓重算靜電和遷移率。以每端壓降 0 到 $V_{DS}/2$ 為有向區間求根。內部端點偏導記為 $g_k^i$，電流方向為流入汲極。隱式微分得

$$
I=I_0(V_G,V_D-RI,V_B,V_S+RI),\qquad
g_k=\frac{g_k^i}{1+R(g_D^i-g_S^i)},\qquad
\frac{1}{g_{ds}(0)}=\frac{1}{g_{ds}^i(0)}+2R .
\tag{449}
$$

分母在比值 $g_{mb}/g_m$ 中抵消，仍要計入內部工作點移動。示範卡未指定 [`rdsw`](../參考用/other/BSIM3v330/b3set.c#L168) 及方塊電阻，預設皆為零。$R=5$ Ω/端僅供靈敏度對照，相當於每端 100 Ω·μm，沒有當作製程抽取結果。

下表為 $V_{DS}=50$ mV 時各十組尺寸和閘壓的 $g_{mb}/g_m$ 中位數。

| $V_{SB}$ (V) | 原局部式 | 固定遷移率的基板輸入 | 每端 5 Ω | 聯立式 | BSIM3 | BSIM3 `uc=0` |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.6414 | 0.4748 | 0.6415 | 0.6414 | 0.8467 | 0.8159 |
| 2 | 0.3065 | 0.2432 | 0.3065 | 0.3065 | 0.2520 | 0.2280 |

原局部式的 $g_{ds}$ 在這 20 點全低於示範卡。加電阻後 20 點的差距都擴大。固定遷移率的基板輸入在 2 V 反偏有利，在零反偏卻使中位數更偏離。C 曲線在 0.412 V，原局部式、每端 5 Ω、聯立式與示範卡的電導分別為 3844.45、3767.03、3861.49、3844.82 μS。單看電導相近仍會漏掉基板跨導的差距，該點原局部式與示範卡的 $g_{mb}$ 為 330.38、210.24 μS。

**研究取捨**　保留原局部式作快速基準。聯立式可檢驗局部電場和電荷反應，還沒有足夠物理依據把它簡化成正式 CLM。下次優先對照汲端接面與閘下通道之間的電位傳遞。待元件模擬可用，在固定的閘下位置擷取表面電位、電子準費米電位、源端能障及截面電荷，分開檢查式（445）中的兩條路徑。接觸金屬電壓與閘下邊界電位必須分清楚。

## 重跑與驗證

從倉庫根目錄執行 `python3 -B -W error -m unittest tests.test_bsim3_lateral -v`。[12 項測試](../tests/test_bsim3_lateral.py)以實際位置積分核對電流、電通量、閘極及兩端電荷，並檢查零汲壓、微小汲壓、離散隱式偏導與五點差分、額外邊界擾動、源汲互換和串聯電阻。原本以三次多項式取末點，在一個弱反轉例子把 $H(1)$ 算成 1 加一個浮點間距，使極小的正 $h_d$ 變負。現在在兩個接點直接回傳給定電荷，保留內部插值。

以下兩段各自用 `OPENBLAS_NUM_THREADS=1 python3 -B -W error` 執行。工作點表使用 ngspice 44.2。尚未驗證完整電路、暫態、製程參數或二維元件解。

<details>
<summary>重跑端點、邊界微擾及十組反偏比較</summary>

需 libngspice 與 Python 3.11 以上。每個工作點依序列出局部式、固定遷移率的基板輸入、每端 5 Ω、聯立式、示範卡和只改 `uc=0`。電流單位 μA、電導 μS、場 V/μm、電荷 fC、電荷偏導 fF。比較偏差時，輸出每組比原模型更接近示範卡的數量，矩陣兩列分別是每端 5 Ω 和聯立式，四欄為電流、跨導、輸出電導、基板跨導。圖中使用 C 所在曲線，汲壓間隔 10 mV，原局部式位置依式（435）用 16,001 點梯形積分，聯立式用 `sample`。

```python
import os
from contextlib import chdir
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from ADEngine import ADContext
from examples.bsim3_compare import reference as ref, access, lateral, local_slope as local, separated as sep

pairs = list(product((.55, 1., 1.8, 2.8, 4.7), (3., 3.25), (0., 2.)))
scans = [ref.Sweep(f"c{i}_{k}",l*1e-6,"vd",g,-b)
         for i,(l,g,b) in enumerate(pairs) for k in (0,1)]
original = ref.deck
def deck(s):
    lines = original(s)
    if s.name.endswith("_1"):
        lines.insert(-3, "+ uc=0")
    return lines

vectors = ref.VECTORS+("gmbs",)
data = {}
with TemporaryDirectory() as tmp, chdir(tmp), patch.dict(
        os.environ, HOME=tmp, SPICE_SCRIPTS=tmp), patch.object(ref,"deck",deck):
    Path("spinit").write_text("* isolated\n",encoding="ascii")
    ref._worker(scans,vectors)
    for s in scans:
        rows = np.loadtxt(s.name+".dat")
        ref.validate(s,rows,vectors)
        data[s.name] = dict(zip(vectors,rows[:,1:].T))

def bias(i,d):
    l,g,b = pairs[i]
    ctx = ADContext("dense",4)
    return l*1e-6,[ctx.Var(x,k) for k,x in enumerate([g,d,-b,0.])]

def values(i,mv):
    l,z = bias(i,mv/1000)
    full = lateral.solve(*z,length=l)
    def row(a):
        return [float(a),a.getDeriv(0),a.getDeriv(1),a.getDeriv(2)]
    currents = [access.dc(*z,length=l,**kw) for kw in
                ({},{"mobility_body":float(z[2])},{"resistance":5.})]
    table = [row(a) for a in (*currents,full.current)]
    for k in (0,1):
        p = data[f"c{i}_{k}"]
        table.append([p[name][mv] for name in ("id","gm","gds","gmbs")])
    return np.array(table)*1e6
for i,mv in ((18,1810),(18,2100),(1,1810),(1,412),(1,50)):
    vals = values(i,mv)
    l,z = bias(i,mv*.001)
    extra = ADContext("dense",5)
    g,d,b,s,shift = [extra.Var(x,j) for j,x in enumerate([*map(float,z),0.])]
    r = lateral.solve(g,d,b,s,length=l,drain_shift=shift)
    slope = sep._inputs(*z,l,sep.VSAT)[3].getDeriv(1)
    rem = r.current.getDeriv(1)-slope*r.current.getDeriv(0)
    a = r.current.getDeriv(4)
    req = (vals[4,2]-vals[3,2])*1e-6/a
    print(i,mv,"Id gm gds gmb ratio",np.column_stack((vals,vals[:,3]/vals[:,1])).round(5))
    print("field, hd, DIBL, remainder, shift derivative, required rate",
           r.sample(1.)[2]*1e-6,r.args[1],slope,rem*1e6,a*1e6,req)
    print("M, dM/dVd, dM/dshift, adjusted, Qg+Qb",1e15*np.array(
        [float(r.mobile),r.mobile.getDeriv(1),r.mobile.getDeriv(4),
         r.mobile.getDeriv(1)+req*r.mobile.getDeriv(4),
         float(r.charges[0]+r.charges[2])]))
from scipy.optimize import brentq
for mv in (50,412,1810):
    rows = np.array([values(i,mv) for i in range(len(pairs))])
    ratio = rows[:,:,3]/rows[:,:,1]
    for j in (0,1):
        a = rows[j::2]
        print(mv,"VSB",j*2, "median gmb/gm",np.median(ratio[j::2],axis=0))
        print("gds: number below BSIM",np.sum(a[:,:,2]<a[:,4:5,2],0))
        print("better abs Id/gds/gmb than baseline",np.sum(
            abs(a-a[:,4:5]) < abs(a[:,:1]-a[:,4:5]),axis=0)[[2,3]])

def v10(i):
    l,v = bias(i,0.)
    zero = local.dc(*v,length=l).getDeriv(1)
    def res(d):
        _,z = bias(i,d)
        return lateral.solve(*z,length=l).current.getDeriv(1)-.1*zero
    return brentq(res,0.,3.3,xtol=1e-8)
v = np.array([v10(i) for i in range(len(pairs))])
print(v,"shifts",(v[1::2]-v[::2])*1000)
```

</details>

<details>
<summary>重跑正反向、偏導及守恆檢查</summary>

220 個固定工作點，另加 128 個 Sobol 點。正向用 Dense、容差 $10^{-6}$，反向用 Sparse、容差 $10^{-7}$。交換源汲並還原符號與順序後，電流、電流偏導、電荷、電荷偏導最大絕對差依次小於 $1.23\times10^{-12}$ A、$8.41\times10^{-12}$ S、$3.02\times10^{-22}$ C、$1.20\times10^{-21}$ F。兩次同時改變方向和容差，這是綜合差異。後七欄是四端電荷及各欄偏導的和、電流共模偏導、電荷共模偏導、正向節點數、負電荷量偏差、最大 $h$、最大場強（V/m），均報最大絕對值。

```python
from itertools import product
import numpy as np
from scipy.stats import qmc
from examples.bsim3_compare import lateral, local_slope as local, separated as sep
from tests.test_bsim3_separated import variables,gradient

points = list(product((.55,1.,1.8,2.8,4.7),(3.,3.25),(0.,2.),
                      (0.,.05,.20,.412,.70,1.20,1.60,1.81,2.1,2.8,3.3)))
points += [(.5*10**u,3.3*g,3.3*b,3.3*d)
           for u,g,b,d in qmc.Sobol(4,scramble=True,seed=438).random_base2(7)]
def sample(l,g,b,d,reverse=False):
    v = (g,0.,-b,d) if reverse else (g,d,-b,0.)
    z = variables(v,"sparse" if reverse else "dense")
    run = lateral.solve(*z,length=l*1e-6,tol=1e-7 if reverse else 1e-6)
    arr = np.array([[float(x),*gradient(x)] for x in (run.current,*run.charges,run.mobile)])
    if reverse:
        arr[0] *= -1
        arr = arr[[0,1,4,3,2,5]][:,[0,1,4,3,2]]
    p,h,E = run.sample(np.linspace(0.,1.,201))
    return arr, [len(run.curve.x), max(0.,-min(h)), max(h), abs(E).max()]
runs=[]
for point in points:
    a,obs = sample(*point)
    b,_ = sample(*point,reverse=True)
    diff = abs(a-b)
    assert np.isfinite(diff).all()
    runs.append([diff[0,0],diff[0,1:].max(),diff[1:,0].max(),diff[1:,1:].max(),
                 abs(a[1:5].sum(0)).max(),abs(a[:,1:].sum(1)[0]),abs(a[1:,1:].sum(1)).max(),*obs])
print(len(runs),np.max(runs,axis=0))
```

</details>
