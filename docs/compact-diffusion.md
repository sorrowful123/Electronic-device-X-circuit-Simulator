# 高場擴散對汲端電場與四端電性的影響

接續的[通道長度調變與能障降低](compact-clm.md)用式（420–428）檢查高場區的電位降、電流和電荷，並列出日後與 MOSFET 元件模擬及 BSIM3 三方比對的方法。

**Researching · 2026-12-26 · `compact-ml`**　以 `a83577d` 為基準，接續[局部耗盡斜率](compact-local-slope.md)及[換元積分](compact-quadrature.md)。本輪只改[式（359）](compact-saturation.md#只改高場擴散)的高場擴散極限。三組共用均勻摻雜、端點靜電、D-Avg、漂移速度飽和、DIBL 和 $F=1$。$W=20\,\mu\mathrm m$、$T=300.15$ K，沿用[原參數](compact-saturation.md#固定外層關係)。

**結論**　降低高場擴散會讓載子濃度在汲端附近下降得更陡。長通道 2.1 V 例的核心電流只降 0.40%，汲端電場卻增至 3.56 倍。短通道例甚至把最後 10% 的表面電位變化壓縮到 1 nm 以內。這是檢查局部近似的警訊。保留 $\rho_D=1$ 作基準，$1/2$ 和 $1/4$ 作靈敏度對照。三者都缺少高場輸運校準。

![左圖是長通道輸出電導。中圖和右圖從汲端往源端量距離，顯示擴散減弱時電場更加集中。](figures/compact-diffusion.png)

左、中兩圖取 $L=4.7$ μm、$V_{GS}=3.25$ V、$V_{SB}=0$。左圖虛線在 $V_{DS}=1.81$ V，中圖取 2.1 V。右圖取 $L=0.55$ μm、$V_{GS}=3$ V、$V_{DS}=1.81$ V、$V_{SB}=2$ V。電場指一維模型中的 $d\psi/dx$，距離從汲端往回量。

## 為何擴散減弱，汲端電場反而變強

令 $h=|Q_{\rm inv}|/C_{\rm ox}$、$n=1+\gamma/(2\sqrt{\psi})$、$b=nU_T$、$E_c=v_{\rm sat}/\mu_{\rm eff}$、$e=E/E_c$、$U_c=E_cL$、$j=I_0/(WC_{\rm ox}v_{\rm sat})$。保留低場 $\mathcal D_0=\mu_{\rm eff}U_T$。$\rho_D$ 是無因次的高場極限比，有限場下實際比例仍隨電場改變，

$$
f(e)=\frac{\mathcal D(E)}{\mathcal D_0}
=\rho_D+\frac{1-\rho_D}{\sqrt{1+e^2}},\qquad
j=\frac{he}{\sqrt{1+e^2}}+b e f(e).
\tag{414}
$$

三組在零場都有 $f(0)=1$。當 $h$ 很小，漂移項最多只能提供 $h$，其餘電流靠擴散維持。降低擴散係數時，維持近似相同的電流需要更陡的 $dh/dx=-n E$。對 $e\gg1$，

$$
j\simeq h+(1-\rho_D)b+\rho_D b e,\qquad
e\simeq\frac{j-h-(1-\rho_D)b}{\rho_D b}.
\tag{415}
$$

這個極限也說明 $\rho_D=0$ 的風險。此時 $j$ 受限於 $h+b$，要求 $j\ge h+b$ 時沒有有限正向電場解。研究算例使用 $0<\rho_D\le1$，只驗證了 1、0.5、0.25 三個值。

## 讓輸運與儲存電荷各自保留物理意義

取 $p=j/e$，零場用延拓值 $p=h+b$，$r=\sqrt{p^2+j^2}$。把式（414）改寫成原有純量求根形式，

$$
H=h+(1-\rho_D)b,\qquad B=\rho_D b,\qquad
p=B+H\frac{p}{r},\qquad
A=1-\frac{Hj^2}{r^3}\ge\frac{B}{p}>0 .
\tag{416}
$$

$H$ 只是輸運式中的組合量。靜電關係 $K=h+\psi+\gamma\sqrt{\psi}$、電流積分的 $\Delta h$、端點電荷及 Ward–Dutton 分配都使用 $h$。若把 $H$ 當作移動電荷，連關斷時都會憑空多出 $(1-\rho_D)b$。正向與反向的場解皆唯一，因為 $\partial j/\partial e=H/(1+e^2)^{3/2}+B>0$。

令 $w=p/n$，在 $h,n,j$ 中每次只改一個變數。局部斜率 $n$ 同時影響 $H$ 和 $B$，因此[式（406）](compact-local-slope.md#對端點電壓微分)改為

$$
w_h=\frac{p}{nrA},\qquad
w_n=\frac{U_T[\rho_D+(1-\rho_D)p/r]/A-w}{n},\qquad
w_j=-w_h\frac{Hj}{r^2}.
\tag{417}
$$

其餘端點偏導、位置與電荷沿用式（407–408）。固定端點、遷移率及 $v_{\rm sat}$，可以直接判斷電流的變化方向，

$$
w_{\rho_D}=\frac{U_T(1-p/r)}{A}\ge0,\qquad
\frac{\partial j}{\partial\rho_D}
=\frac{\Delta h\int_0^1w_{\rho_D}\,dt}
{U_c-\Delta h\int_0^1w_j\,dt}.
\tag{418}
$$

分母為正，因此降低 $\rho_D$ 會降低 $|I_0|$。這項推論不保證每個偏壓點的 $g_{ds}$ 都朝同一方向變化。$j=0$ 時 $p=r$，三組零汲壓電導和一階電荷偏導相同。

## 同時檢查電性與空間尺度

為分辨電場集中和電荷分配，定義 $s_{10}$ 為靠近汲端的最後 10% **表面電位變化**所跨越的距離。這裡只討論正向汲壓，

$$
\psi_*=\psi_d-0.1(\psi_d-\psi_s),\qquad
h_*=K-\psi_*-\gamma\sqrt{\psi_*},\qquad
s_{10}=L\int_{h_d}^{h_*}\frac{dh}{n(h)U_c e(h)} .
\tag{419}
$$

$E_d=U_c e_d/L$，$J_{GG}=\partial Q_G/\partial V_G$，$P_D=Q_D/(Q_D+Q_S)$。表中 A、B、C 分別對應左圖虛線、中圖與右圖的工作點。

| 工作點 | $\rho_D$ | $I_0$ (μA) | $g_{ds}$ (μS) | $Q_G$ (fC) | $J_{GG}$ (fF) | $P_D$ | $E_d$ (V/μm) | $s_{10}$ (nm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 1 | 1136.06 | 74.16 | 857.60 | 279.96 | 40.248% | 3.36 | 98.91 |
| A | 0.5 | 1135.13 | 65.89 | 857.87 | 278.02 | 40.268% | 3.88 | 96.39 |
| A | 0.25 | 1134.61 | 59.85 | 858.03 | 276.57 | 40.280% | 4.38 | 94.91 |
| B | 1 | 1143.21 | 1.059 | 855.51 | 264.09 | 40.075% | 15.38 | 30.68 |
| B | 0.5 | 1140.45 | 0.638 | 856.48 | 264.54 | 40.153% | 28.54 | 22.23 |
| B | 0.25 | 1138.67 | 0.404 | 857.12 | 264.81 | 40.205% | 54.81 | 16.38 |
| C | 1 | 3271.74 | 9.370 | 96.88 | 34.52 | 42.596% | 47.27 | 3.24 |
| C | 0.5 | 3211.64 | 9.214 | 97.48 | 34.91 | 43.116% | 90.58 | 1.70 |
| C | 0.25 | 3175.92 | 9.125 | 97.85 | 35.12 | 43.438% | 176.86 | 0.88 |

- A 點的 $g_{ds}$ 降低 19.29%，較接近[示範卡](compact-vertical.md#二十條輸出曲線)的 19.66 μS。C 點則離示範卡的 203.73 μS 更遠。僅靠降低高場擴散無法解釋兩邊的輸出電導。
- B 點取 $\rho_D=0.25$ 時，$f(e_d)$ 約 0.279，汲端擴散電流占比 $1-h_d/r_d$ 仍約 99.11%。係數變小與電流占比變小是兩件事。
- C 點得到的 0.88 nm 來自一維局部模型。如此短的距離下，局部輸運、漸變通道與載子能量平衡假設都值得重查。$s_{10}$ 只用來診斷，不能直接拿來當作 CLM 的通道縮短量。

## 物理假設改動後重驗積分

[研究算例](../examples/bsim3_compare/local_slope.py)保留 `rho_d=1` 和原本 32／96 點的預設結果。新增的場相依擴散對照預設採 48 點換元、384 點原座標，可以明確指定 `order`。節點數依試算條件固定，不隨端點電壓切換。

換元時先用割線 $\nu$ 算 $H_s,H_d$ 和 $B$。兩端加上相同的位移，所以 $\Delta H=\Delta h$。但在弱反轉下，從 $H$ 減去位移會損失微小的實際電荷。場相依分支先由[式（411）](compact-quadrature.md#讓節點跟著轉折移動)取得 $t_i$，再以 $(1-t_i)h_s+t_i h_d$ 求出 $h_i$。求解每一個截面時才套用該處真正的 $n(h_i)$。

下表合併 2,450 組固定偏壓與 2,048 個 Sobol 點，列出對同一 $\rho_D$ 的 384 點原座標最大絕對差。384 點是數值對照，另以 64 點換元及沿實際位置積分交叉檢查。

| $\rho_D$ | 取樣 | 電流 (A) | 電流偏導 (S) | 電荷 (C) | 電荷偏導 (F) |
|---:|---|---:|---:|---:|---:|
| 0.5 | 換元 32 | 3.00e−16 | 2.68e−14 | 3.23e−27 | 2.28e−25 |
| 0.5 | 換元 48 | 7.50e−17 | 4.21e−17 | 3.43e−27 | 4.78e−27 |
| 0.25 | 原座標 192 | 2.46e−14 | 2.86e−12 | 9.33e−25 | 5.31e−23 |
| 0.25 | 換元 32 | 1.23e−14 | 1.32e−12 | 7.58e−26 | 1.22e−23 |
| 0.25 | 換元 48 | 8.50e−17 | 1.42e−16 | 3.43e−27 | 5.56e−27 |
| 0.25 | 換元 64 | 8.50e−17 | 4.38e−17 | 3.43e−27 | 5.45e−27 |

兩組場相依試算的 48 點 Dense 正向與 Sparse 反向相比，最大電荷偏導差為 $1.12\times10^{-27}$ F，電荷和與電荷偏導行列和的最大絕對值分別不超過 $2.02\times10^{-28}$ C、$2.02\times10^{-28}$ F。將 $\rho_D$ 從 1 改成 0.25，掃描中 $g_{ds}$ 最大絕對變化為 271.03 μS，汲端電荷比例最大差為 1.017 個百分點。

[新增測試](../tests/test_bsim3_diffusion.py)核對先前割線的 $g_{ds}$、零汲壓極限、關斷電荷、換向、端點偏導及備援求根。沿位置的獨立檢查直接用式（414）解 $e$，從源端積到汲端，檢查末端 $h$ 和四個電荷。兩路共用端點及待驗電流。

### 單節點負載線

沿用 $V_D+RI_0=3.3$ V，180 組負載從 0 和 3.3 V 分別起算。每組 $\rho_D$ 的 360 次換元求解皆收斂，中位數 3 步、最多 10 步。兩組場相依試算的工作點與原座標最大差 $3.40\times10^{-14}$ V。以下列出相對 $\rho_D=1$ 變動最大的例子，$L=0.5$ μm、$V_{GS}=2$ V、$V_{SB}=0$、$R=1$ kΩ。

| $\rho_D$ | 汲極工作電壓 | 變化 |
|---:|---:|---:|
| 1 | 1.31808 V | 基準 |
| 0.5 | 1.36227 V | +44.19 mV |
| 0.25 | 1.38913 V | +71.05 mV |

此為敏感的工作點。兩組對照的電壓絕對差中位數僅約 0.09 和 0.14 μV。未測多節點電路及暫態。

## 重跑方式

從倉庫根目錄執行 `python3 -B -W error -m unittest tests.test_bsim3_diffusion -v`。下列程式各自可用 `OPENBLAS_NUM_THREADS=1 python3 -B -W error` 執行。

第一段重現三個工作點，輸出依次為電流、輸出電導、閘極電荷、閘極電荷對閘壓偏導、汲端電荷百分比、汲端電場、當地擴散電流百分比與 $s_{10}$，單位同表。圖中電導每 5 mV 取樣，空間曲線用 8,001 個等距 $h$ 值，由汲端累積式（419）的距離。

```python
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from examples.bsim3_compare import local_slope as local, separated as sep
from tests.test_bsim3_separated import variables, gradient

def report(length, g, d, b, rho):
    v = [g,d,-b,0.]
    length_m = length*1e-6
    hs, hd, _, k, _, uc = sep._inputs(*v,length_m,sep.VSAT)
    i,q,_ = local.reduced(*variables(v),length=length_m,rho_d=rho)
    j = float(i)/(sep.WIDTH*sep.COX*sep.VSAT)
    def y(h):
        return (np.sqrt(sep.GAMMA**2 + 4*(k-h)) - sep.GAMMA)/2

    def field(h):
        n = 1 + sep.GAMMA/(2*y(h))
        def residual(e):
            u = 1/np.hypot(1.,e)
            return h*e*u + n*sep.UT*(rho+(1-rho)*u)*e - j
        e = brentq(residual, 0., 2*j/(n*sep.UT*rho), xtol=1e-15)
        return n, e

    def distance(h):
        n,e = field(h)
        return 1/(n*uc*e)

    ys,yd = y(hs),y(hd)
    edge = np.sqrt(.1*ys**2+.9*yd**2)
    h10 = hd+(yd-edge)*(yd+edge+sep.GAMMA)
    x10 = quad(distance, hd, h10, epsabs=1e-13)[0]
    total = quad(distance, hd, hs, epsabs=1e-13,epsrel=1e-11)[0]
    assert abs(total-1) < 1e-10
    n,e = field(hd)
    return np.array([float(i)*1e6,gradient(i)[1]*1e6,float(q[0])*1e15,
                     gradient(q[0])[0]*1e15,100*float(q[1]/(q[1]+q[3])),
                     uc*e/length, (1-hd*e/(np.hypot(1.,e)*j))*100,
                     x10*length*1e3])

cases = [(4.7,3.25,d,0.) for d in (1.81,2.1)]
cases += [(.55,3.,1.81,2.)]
for case in cases:
    for rho in (1.,.5,.25):
        print(case,rho," ".join("%.7g"%a for a in report(*case,rho)))
```

第二段分別列出原座標 192 點、換元 32 與 64 點、換元 48 點對 384 點的差，以及換元 48 點換向差。每列依序為電流、電流偏導、電荷、電荷偏導。另列電荷和、偏導欄和與列和、迭代次數，和相對 $\rho_D=1$ 的四欄差異、輸出電導及汲端電荷比例變化與對應偏壓。

```python
from itertools import product
import numpy as np
from examples.bsim3_compare import local_slope as local
from tests.test_bsim3_separated import gradient, variables

grid = product([.5, .6, 1., 1.5, 3., 4.7, 5.],
               [.1, .6, .9, 1.2, 2., 3.25, 3.3],
               [0., 1e-7, .001, .05, .1, .5, 1.8, 1.81, 2.5, 3.3],
               [0., .5, 1., 2., 3.3])
def sample(v, length, rho, order, mapped, mode="dense"):
    run = local.reduced if mapped else local.evaluate
    z = variables(v, mode)
    i, q, count = run(*z, order=order, length=length*1e-6, rho_d=rho)
    a = np.array([[float(x), *gradient(x)] for x in (i, *q)])
    assert np.isfinite(a).all()
    return a, count

def errors(a, b):
    e = abs(a-b)
    return [e[0,0], max(e[0,1:]), max(e[1:,0]), e[1:,1:].max()]


from scipy.stats import qmc
fixed = list(grid)
extra = [(.5*10**u, 3.3*g, 3.3*d, 3.3*b)
         for u,g,d,b in qmc.Sobol(4, scramble=True, seed=410).random_base2(11)]
perm = [0, 1, 4, 3, 2]

def sweep(points):
    rows = {rho: [] for rho in (.5, .25)}
    for length, g, d, b in points:
        v = [g,d,-b,0.]
        base, _ = sample(v,length,1.,32,True)
        for rho in rows:
            ref, _ = sample(v,length,rho,384,False)
            a, count = sample(v,length,rho,48,True)
            rev, _ = sample([g,0.,-b,d],length,rho,48,True,"sparse")
            rev[0] *= -1
            row = []
            for order, mapped in [(192,False), (32,True), (64,True)]:
                other, _ = sample(v,length,rho,order,mapped)
                row.extend(errors(other,ref))
            row.extend(errors(a,ref))
            row.extend(errors(a,rev[perm][:,perm]))
            j = a[1:,1:]
            row.extend([abs(a[1:,0].sum()), max(abs(j.sum(0))), max(abs(j.sum(1))), count])
            row.extend(errors(a, base))
            row.extend([abs(a[0,2]-base[0,2]), abs(a[2,0]/(a[2,0]+a[4,0])
                        -base[2,0]/(base[2,0]+base[4,0]))])
            rows[rho].append(row)
    for rho, items in rows.items():
        worst = np.max(items,axis=0)
        print(len(items), rho, worst[:20].reshape(-1,4), worst[20:], flush=True)
        print([points[i] for i in np.argmax(items,axis=0)[24:]], flush=True)

sweep(fixed)
sweep(extra)
```

第三段比較負載線。依序輸出工作點對基準與原座標的差、換元迭代步數、電壓殘差和最大變化案例。

```python
from itertools import product
import numpy as np
from examples.bsim3_compare import body_study as load, local_slope as local
from tests.test_bsim3_separated import load_newton

for rho in (.5,.25):
    rows = []
    for length,vb,vg,r in product(load.LENGTHS,load.BULKS,load.GATES,load.RESISTANCES):
        def residual(vd):
            i = local.dc(vg,vd,vb,0.,length=length,rho_d=ratio,mapped=mapped)
            return vd-load.VDD+r*i
        for start in (0.,load.VDD):
            ratio, mapped = 1., True
            base, _ = load_newton(residual,start)
            ratio, mapped = rho, False
            ref, _ = load_newton(residual,start)
            mapped = True
            v,n = load_newton(residual,start)
            rows.append([abs(v-base),abs(v-ref),n,abs(residual(v)),length,vb,vg,r,start,base,v])
    print(rho,len(rows),np.median(rows,axis=0)[:4],np.max(rows,axis=0)[:4],max(rows))
```
