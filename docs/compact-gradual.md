# 漸變通道近似在汲端還可靠嗎

後續的[橫向電通量聯立試算](compact-lateral.md)將耗盡層的橫向通量加回閘極靜電關係，檢查固定端點、汲端邊界微擾、基板遷移率與串聯電阻對電性的影響。

**Researching · 2026-12-26 · `compact-ml`**　基準 `beeb682`。沿用[上一輪 CLM 試算](compact-clm.md)的三個工作點。這次把一維模型的電位代回二維 Poisson 方程，檢查省略了多大的項。電流、四端電荷及其偏導均沿用原式。下圖是解析重建，尚無二維 MOSFET 元件模擬數據。

**汲端附近確實出現橫向項大於垂直項的區域，但它無法單獨解釋電導偏差何時換號。** 短通道 C 的最後 21.25 nm 特別值得注意。這裡只存放全通道 1.16% 的反轉電荷量，卻承受 34.75% 的表面電位變化。用總電荷驗證模型，容易忽略這一段。

![由上往下是矽表面到耗盡邊界，由左往右接近汲端。A 的橫向項較小，B 和 C 的汲端出現橫向項超過垂直項的區域。](figures/compact-gradual.png)

三幅都只畫汲端最後 60 nm。顏色為式（431）的局部比值 $R$，採對數刻度，白線右上側 $R>1$，深色底線為耗盡層邊界。標題旁的數字是最右側汲端截面的深度平均 $\bar R_d$。A、B 採 $L=4.7$ μm、$V_{GS}=3.25$ V、$V_{SB}=0$，依序取 $V_{DS}=1.81,2.10$ V。C 採 $L=0.55$ μm、$V_{GS}=3$ V、$V_{SB}=2$ V、$V_{DS}=1.81$ V。三者皆為 NMOS，$W=20$ μm、$T=300.15$ K。

## 從二維方程看省略的項

想像沿通道排一列垂直的 MOS 電容。漸變通道近似讓每個截面各自解垂直靜電問題。當一個截面左右兩側流出的電通量無法互相抵消，這種做法就有疑問。即使橫向電場很強，只要它隨位置變化得夠慢，這兩側的通量仍可能接近抵消。

取 $x$ 由源端指向汲端，$z$ 由矽表面向體內。$\Psi(x,z)$ 為相對中性基板的電位，$\psi(x)=\Psi(x,0)$。沿用均勻摻雜、完全游離和耗盡近似，把反轉電子放在表面薄層，以下只看薄層下方的耗盡區內部。由 [body factor 的定義](compact-vertical.md#兩種效應如何競爭)，

$$
\Psi_{xx}+\Psi_{zz}=a,\qquad
a=\frac{qN_A}{\varepsilon_{\rm si}}
 =\frac12\left(\frac{\gamma C_{\rm ox}}{\varepsilon_{\rm si}}\right)^2 .
\tag{429}
$$

取 $\varepsilon_{\rm si}=1.03594\times10^{-10}$ F/m、$q=1.60219\times10^{-19}$ C，沿用[原端點參數](compact-saturation.md#固定外層關係)。得到 $a=2.7341\times10^{14}$ V/m²，對應 $N_A=1.768\times10^{17}$ cm$^{-3}$。這是從擬合的 $\gamma$ 推得的等效值，沒有獨立的摻雜量測。

省略 $\Psi_{xx}$，令耗盡邊界 $z=d(x)$ 上電位與垂直場皆為零。兩次積分可得

$$
d=\sqrt{\frac{2\psi}{a}},\qquad
\Psi_0(x,z)=\frac a2[d(x)-z]^2,\qquad 0\le z\le d(x).
\tag{430}
$$

依前文記號令 $E=d\psi/dx$，物理電場的 $x$ 分量為 $-E$。求 $\partial_x$ 時要固定**實際深度** $z$，微分完才用 $u=z/d$ 表示位置。由 $E=ad\,d'$ 及 $E'=a[(d')^2+d\,d'']$，可把省略項寫成

$$
\begin{aligned}
R(x,z)&=\frac{\Psi_{0,xx}+\Psi_{0,zz}-a}{a}
       =\frac{\Psi_{0,xx}}{a}
       =(1-u)R_s+uR_b,\\
R_s&=\frac{E'}a,\qquad
R_b=(d')^2=\frac{E^2}{2a\psi}.
\end{aligned}
\tag{431}
$$

$R_s$ 是矽表面下方的極限，$R_b$ 是耗盡邊界內側的極限。後者來自耗盡深度沿通道的變化。固定 $u$ 去微分會把不同深度混在一起。對每個截面取平均，由 $\Psi_{0,x}(x,d)=0$ 得

$$
\bar R=\frac{1}{d}\int_0^d R\,dz
      =\frac{R_s+R_b}{2}
      =\frac{1}{2ad}\frac{d(dE)}{dx}.
\tag{432}
$$

橫向項折算的面電荷尺度為 $\varepsilon_{\rm si}\int_0^d\Psi_{0,xx}\,dz=qN_A d\,\bar R$，可直接與耗盡電荷量 $qN_A d$ 比較。$\bar R=1$ 表示兩項同量級。**這個比值衡量近似解代回方程後的殘差。** 實際電位誤差還取決於接面、邊界條件、可移動載子及其他截面的回應，不能把比值直接乘上電流或當成 CLM 長度。

## 不用對空間取樣點做二次差分

沿用[分離輸運與場相依擴散](compact-diffusion.md)及 D-Avg，$\mu_{\rm eff}$ 在同一工作點沿通道取常數。令 $E_c=v_{\rm sat}/\mu_{\rm eff}$，$e=E/E_c$，$j=I_0/(WC_{\rm ox}v_{\rm sat})$，$h=|Q_{\rm inv}(x)|/C_{\rm ox}$，$n=-dh/d\psi=1+\gamma/(2\sqrt\psi)$，$b=nU_T$，$n_\psi=-\gamma/(4\psi^{3/2})$。由式（414），

$$
\begin{aligned}
\beta&=(1+e^2)^{-1/2},\qquad f=\rho_D+(1-\rho_D)\beta,\\
j&=he\beta+b e f,\qquad
j_e=[h+(1-\rho_D)b]\beta^3+\rho_D b>0 .
\end{aligned}
\tag{433}
$$

穩態且沒有橫向電流源時，$dj/dx=0$。由 $dh/dx=-n E$ 和 $dn/dx=n_\psi E$，

$$
0=j_e\frac{E'}{E_c}+eE(-n\beta+U_T n_\psi f),\qquad
E'=E^2\frac{n\beta-U_T n_\psi f}{j_e}.
\tag{434}
$$

這組假設下 $R_s,R_b$ 均非負。零汲壓時 $E=0$，兩項都為零。源汲互換時 $E$ 反號，曲率比只需鏡射。式（434）是對位置的導數，與電路雅可比矩陣所需的端點偏導不同。以[獨立算例](../examples/bsim3_compare/gradual.py)讀取原直流解，不在電路的 Newton 迭代裡判斷分界。

計算距離時用 $h=(1-t)h_s+t h_d$、$p=j/e$、$w=p/n$、$U_c=L E_c$ 和 $\Delta h=h_s-h_d$。由[式（405）](compact-local-slope.md#對端點電壓微分)，

$$
\frac{dx}{dt}=\frac{Lw}{Z},\qquad
Z=\int_0^1 w\,dt=\frac{U_cj}{\Delta h}\quad(\Delta h\ne0).
\tag{435}
$$

微小汲壓用原端點的對數平均求 $\Delta h$，重合時取 $dx/dt=L$。因此 $t=0.9$ 只表示完成了 90% 的反轉電荷密度變化。最後再用 $d$ 加權，取整個耗盡區的面積平均，由式（432）得到獨立核對式，

$$
R_\Omega=\frac{\int_0^L d\,\bar R\,dx}{\int_0^L d\,dx}
        =\frac{d(L)E(L)-d(0)E(0)}{2a\int_0^L d\,dx}.
\tag{436}
$$

計算時優先用左式。右式在低汲壓時可能有相近數相減的精度損失，只用於檢查。

## 汲端與整條通道相差多少

主例採 $\rho_D=1$，保留既有 DIBL、$F=1$。低場對照只將 A 的 $V_{DS}$ 改為 0.10 V。表中前五個數值均取在汲端。$R_s,R_b,\bar R_d,R_\Omega$ 均無因次。

| 工作點 | $d$ (nm) | $E$ (V/μm) | $R_s$ | $R_b$ | $\bar R_d$ | $R_\Omega$ |
|---|---:|---:|---:|---:|---:|---:|
| 低場 | 90.02 | 0.0216 | $9.77\times10^{-7}$ | $7.68\times10^{-7}$ | $8.72\times10^{-7}$ | $8.32\times10^{-7}$ |
| A | 141.99 | 3.36 | 0.423 | 0.00750 | 0.215 | 0.00165 |
| B | 146.29 | 15.38 | 4.665 | 0.148 | 2.406 | 0.00801 |
| C | 178.05 | 47.27 | 15.019 | 0.943 | 7.981 | 0.17580 |

取 $\bar R\ge 1$ 的截面，沿 $x$ 積分其長度和反轉電荷量，並記錄這段佔全通道表面電位變化的比例。另列 $\bar R\ge 0.1$ 的跨度，觀察選用判準的影響。這兩條等值線只用來讀圖，沒有拿來切換電流公式。

| 工作點 | $\rho_D$ | $\bar R_d$ | $\bar R\ge0.1$ (nm) | $\bar R\ge1$ (nm) | 後者佔反轉電荷量 | 後者佔表面電位變化 |
|---|---:|---:|---:|---:|---:|---:|
| A | 1 | 0.215 | 10.12 | 0 | 0 | 0 |
| B | 1 | 2.406 | 33.98 | 9.35 | 0.00873% | 5.25% |
| C | 1 | 7.981 | 48.88 | 21.25 | 1.163% | 34.75% |
| C | 0.5 | 30.53 | 39.33 | 17.18 | 1.117% | 37.96% |
| C | 0.25 | 119.07 | 32.63 | 12.62 | 0.906% | 39.03% |

B 的全區平均只有約 0.008，靠近汲端卻已超過 2。C 降低高場擴散後，受影響區域變窄，當地殘差反而變大。高場擴散參數尚未校準。這裡的 21.25 nm、[最後 10% 表面電位的跨距](compact-diffusion.md#同時檢查電性與空間尺度) 3.24 nm，和[電流對等效長度的靈敏度](compact-clm.md#一段高場區等於少了一段通道嗎)描述三件不同的事。

## 電導偏差換號是否與橫向項有關

![左圖顯示電導差值換號時的汲端截面平均比值。右圖顯示增加基板反偏後，BSIM3 的轉折向右移，局部式的轉折與兩項相等點都向左移。](figures/compact-gradual-bias.png)

沿用[原來十組反偏對照](compact-vertical.md#二十條輸出曲線)。$L=0.55,1,1.8,2.8,4.7$ μm 各取 $V_{GS}=3,3.25$ V 和 $V_{SB}=0,2$ V，圖中各組標記在水平方向略錯開。原模型電導記為 $g_0$，示範卡電導記為 $g_{\rm BSIM}$。區分三種汲壓，前兩種只供本次診斷，

$$
\begin{aligned}
V_\times &: \quad g_0-g_{\rm BSIM}\ \text{由正轉負},\\
V_{\rm curv} &: \quad \bar R_d\ \text{由下往上通過 }1,\\
V_{10} &: \quad g_{ds}(V_{10})=0.1\,g_{ds}(0)\quad\text{首次下降至此值}.
\end{aligned}
\tag{437}
$$

$V_{10}$ 在兩個模型各自計算。使用 [ngspice 44.2](../examples/bsim3_compare/reference.py) 和 [BSIM3v3.3.0 示範卡](../examples/bsim3_compare/demo.mod)原有的 `gds`。汲壓每 1 mV 掃描後線性內插，緊湊模型電導由 Dual Number 求得。沒有為此重估參數。

| 偏壓組 | $V_\times$ (V) | $V_{\rm curv}$ (V) | $\bar R_d(V_\times)$ | 局部式 $V_{10}$ (V) | BSIM3 $V_{10}$ (V) |
|---|---:|---:|---:|---:|---:|
| A、B 所在曲線 | 1.989 | 1.893 | 1.957 | 1.754 | 1.396 |
| 同一長通道，$V_{SB}=2$ V | 1.550 | 1.678 | 0.0649 | 1.532 | 1.498 |
| C 所在曲線 | 0.412 | 0.913 | 0.00204 | 0.888 | 1.120 |
| 同一短通道，$V_{SB}=0$ V | 0.705 | 0.986 | 0.0173 | 0.948 | 1.055 |

- 只看 A、B，橫向項與垂直項相等後約 97 mV，電導差值就換號。改看 C，電導差值換號卻早了約 502 mV。20 條曲線中 **14 條**有 $V_\times<V_{\rm curv}$，把截面判準降到 0.1，仍有 **12 條**先換號。
- 反偏從 0 增至 2 V，十組 $V_{\rm curv}$ 位移介於 −217.6 和 −61.4 mV。局部式 $V_{10}$ 位移介於 −233.3 和 −47.3 mV，BSIM3 則介於 +47.9 和 +102.1 mV。即使把轉折定在兩項相等處，位移方向仍與示範卡相反。
- $V_\times$ 取決於兩套模型的電流尺度與偏導。$V_{\rm curv}$ 也受一維模型假設影響。這些結果不支持用固定的曲率比決定 CLM 何時啟動，也沒有排除二維靜電對轉折的影響。

### 下次可以驗證什麼

先看 C 所在曲線在 0.412 V 前後的低場電導，以及長短通道的 $g_{mb}/g_m$ 隨反偏怎麼變。用相同尺寸和溫度，分開改變基板對遷移率的影響及源汲串聯電阻，檢查兩者能否在橫向殘差仍小時解釋電導差距。保留現行基準。

待 MOSFET 元件模擬可用，依[三方比對規劃](compact-clm.md#日後用-mosfet-元件模擬做三方比對)選 A、B、C。先對齊表面電位基準和閘下邊界，再比較固定深度的橫向通量差、當地空間電荷與截面電荷。優先對控制體積做電通量積分，避免在非均勻網格上直接二次差分放大雜訊。檢查汲端最後 60 nm 加密前後的變化，另看源端能障和反轉電荷量斜率。若可移動載子已分布在體內，需以實際淨電荷核對 Poisson 方程，不能沿用只有受體的式（429）。

## 數值檢查及重跑

從倉庫根目錄執行 `python3 -B -W error -m unittest tests.test_bsim3_gradual -v`。[六項測試](../tests/test_bsim3_gradual.py)包含正反偏與共模位移、零汲壓及 $\pm10^{-14}$ V、非法輸入和原汲端場。另直接以位置積分式（433），在固定 $z$ 用五點差分檢查式（431），並以式（436）的兩端通量及原四端模型的基板電荷核對積分。以下三段可各自在 `OPENBLAS_NUM_THREADS=1 python3 -B -W error` 執行。

<details>
<summary>重跑截面與空間積分</summary>

輸出依次為汲端 $\psi$（V）、$d$（nm）、$E$（V/μm）、$R_s,R_b,\bar R_d$，接著是 $R_\Omega$、0.1 和 1 兩條等值線的跨度（nm）、後者佔全通道反轉電荷和表面電位變化的百分比。兩種積分階數都用原模型的同一電流解。截面圖用 16,001 個等距 $t$，由汲端往回累積式（435），以式（431）在固定 $z$ 取值。

```python
import numpy as np
from scipy.optimize import brentq
from examples.bsim3_compare import gradual as g, local_slope as local, separated as sep
cases = [(4.7,3.25,.1,0.), (4.7,3.25,1.81,0.), (4.7,3.25,2.10,0.), (.55,3.,1.81,2.)]
def probe(case, t, rho=1.):
    l,gate,d,b=case
    return g.profile(gate,d,-b,0.,length=l*1e-6,t=t,rho_d=rho)
def report(case,rho=1.,order=384):
    # In these four cases the checked levels delimit a single drain interval.
    def at(t):
        return probe(case,t,rho)
    t = np.linspace(0.,1.,1001)
    sample = at(t)
    def boundary(level):
        mask = sample.mean >= level
        assert not mask[0] and np.count_nonzero(np.diff(mask)) == int(mask[-1])
        if not mask[-1]:
            return 1.
        return brentq(lambda s:at(s).mean-level,0.,1.)
    l,gate,d,b=case
    hs,hd,*_ = sep._inputs(gate,d,-b,0.,l*1e-6,sep.VSAT)
    nodes,a = np.polynomial.legendre.leggauss(order)
    def integrals(start):
        t = start+(nodes+1)*(1-start)/2
        p = at(t)
        dx = a*p.dx_dt*(1-start)/2
        return np.array([dx.sum(),dx@((1-t)*hs+t*hd),dx@p.depth,dx@(p.depth*p.mean)])
    length,m,area,residual = integrals(0.)
    assert abs(length/(l*1e-6)-1)<1e-10
    first = boundary(1.)
    tail,charge,*_ = integrals(first)
    span = integrals(boundary(.1))[0]
    f = at(1.)
    return np.array([f.psi,f.depth*1e9,f.field*1e-6,f.surface,f.edge,f.mean,
                     residual/area,span*1e9,tail*1e9,100*charge/m,
                     100*(f.psi-at(first).psi)/(f.psi-at(0.).psi)])

for case in cases:
    for rho in (1.,.5,.25):
        row=report(case,rho)
        np.testing.assert_allclose(row,report(case,rho,192),rtol=1e-8,atol=1e-12)
        print(case,rho,row)
```

</details>

<details>
<summary>重跑 20 條輸出曲線與反偏位移</summary>

使用獨立 Python 3.11 以上程序和 libngspice。每列先列尺寸與偏壓，再列 $V_\times$、$R_s$ 首次達 1 的汲壓、$\bar R_d$ 首次達 1 與 0.1 的汲壓、局部式和示範卡的 $V_{10}$，最後為 $V_\times$ 和局部式 $V_{10}$ 處的 $\bar R_d$。用 10 和 5 mV 網格找區間再細求根，各汲壓差小於 $10^{-11}$ V。兩次使用同一份 1 mV 的 BSIM3 數據，這只驗證求根的一致性。

```python
import os
from contextlib import chdir
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from scipy.optimize import brentq
from ADEngine import ADContext
from examples.bsim3_compare import reference as ref, gradual, local_slope as local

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

def measures(s,d):
    v = (s.fixed,d,s.vb,0.)
    g0 = local.dc(s.fixed,ADContext("dense",1).Var(d,0),s.vb,0.,length=s.length).getDeriv(0)
    gb = np.interp(d,ref.GRID,data[s.name]["gds"])
    p = gradual.profile(*v,length=s.length,t=1.)
    return np.array([g0,gb,p.surface,p.mean])

def roots(s,step):
    zero = measures(s,0.)
    def margins(d):
        g0,gb,top,avg = measures(s,d)
        return np.array([g0-gb,1-top,1-avg,.1-avg,g0-.1*zero[0],gb-.1*zero[1]])

    grid = ref.GRID[::step]
    m = np.array([margins(d) for d in grid])
    result = []
    for k in range(m.shape[1]):
        idx = np.flatnonzero((m[:-1,k]>0)&(m[1:,k]<=0))
        assert len(idx)==1, (s,k,idx)
        i = idx[0]
        result.append(brentq(lambda d:margins(d)[k], grid[i],grid[i+1]))
    return result + [measures(s,result[k])[3] for k in (0,4)]

def report(step):
    table = np.array([roots(s,step) for s in scans])
    for i,row in enumerate(table):
        print(pairs[i],row.round(6))
    print("cross before avg=1 or 0.1",*(sum(table[:,0]<table[:,k]) for k in (2,3)))
    diff = (table[1::2,:6]-table[::2,:6])*1000
    print("min/max shift",diff.min(0),diff.max(0))
    print("cross vs R=1",np.percentile(table[:,0]-table[:,2],[0,50,100]))
    print("R at local V10",np.percentile(table[:,7],[0,50,100]))
    return table

table = report(10)
fine = np.array([roots(s,5) for s in scans])
print(abs(table-fine).max(axis=0))
```

</details>

<details>
<summary>重跑固定網格與 Sobol 取樣</summary>

每組 $\rho_D$ 各 2,450 個固定偏壓及 2,048 個 Sobol 點。各欄依次為長度相對誤差、式（436）兩種算法的絕對差、源汲交換後 $\bar R$ 和帶符號電位梯度（V/m）的絕對差，最後為 $\bar R,R_\Omega$。每欄取最大值。三組合計 13,494 次，前四欄分別低於 $9.6\times10^{-15}$、$1.8\times10^{-13}$、$2.3\times10^{-13}$、$2.7\times10^{-7}$ V/m（僅第四欄有單位）。

```python
from itertools import product
import numpy as np
from examples.bsim3_compare import gradual as g
from scipy.stats import qmc

grid = list(product([.5, .6, 1., 1.5, 3., 4.7, 5.],
                    [.1, .6, .9, 1.2, 2., 3.25, 3.3],
                    [0., 1e-7, .001, .05, .1, .5, 1.8, 1.81, 2.5, 3.3],
                    [0., .5, 1., 2., 3.3]))
extra = [(.5*10**u,3.3*v,3.3*d,3.3*b)
         for u,v,d,b in qmc.Sobol(4,scramble=True,seed=429).random_base2(11)]
nodes,w = np.polynomial.legendre.leggauss(384)
t = np.r_[0.,(1+nodes)/2,1.]
for rho in (1.,.5,.25):
    rows=[]
    for l,v,d,b in grid+extra:
        kw = dict(length=l*1e-6, t=t, rho_d=rho)
        p = g.profile(v,d,-b,0.,**kw)
        rev = g.profile(v,0.,-b,d,**kw)
        assert np.all(p.surface>=0.) and np.all(p.edge>=0.) and np.all(p.dx_dt>0.)
        dx = p.dx_dt[1:-1]*w/2
        area = dx @ p.depth[1:-1]
        lhs = dx @ (p.depth*p.mean)[1:-1]/area
        rhs = np.diff((p.depth*p.field)[[0,-1]])[0]/(2*g.CURVATURE*area)
        rows.append([abs(dx.sum()/kw["length"]-1),abs(lhs-rhs),
                     abs(p.mean-rev.mean[::-1]).max(),abs(p.field+rev.field[::-1]).max(),
                     p.mean.max(),lhs])
    assert np.isfinite(rows).all()
    print(rho,len(rows),np.max(rows,axis=0))
```

</details>
