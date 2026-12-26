# 割線和局部耗盡斜率會讓電路結果差多少

後續的[局部式積分成本](compact-quadrature.md)以式（410–413）比較 32 點換元與原 192 點積分，另列純直流及端點偏導的實測耗時。

**Researching · 2026-12-26 · `compact-ml`**　接續[分離輸運與 Ward–Dutton](compact-ward-dutton.md)，基準 `cafc289`。保留均勻摻雜、相同端點、D-Avg 遷移率、速度飽和、DIBL 及 $F=1$。沒有重估參數。比較[原割線算例](../examples/bsim3_compare/separated.py)與[局部斜率算例](../examples/bsim3_compare/local_slope.py)，只改沿通道的耗盡斜率及其偏導。

**建議優先用局部斜率作物理對照，保留割線作直流計算成本的基準。** 上一輪的 23.50 mV 是同一反轉電荷下兩種表面電位的最大差值。要判斷它對電路的影響，還要看電流斜率、電荷偏導和實際偏壓點。兩種近似都沒有製程量測可供定案。

![長通道的核心電流曲線相近，轉折附近的輸出電導和閘極電荷對源極電壓的偏導有可見差距。](figures/compact-local-slope.png)

## 先看電性

$W=20\,\mu\mathrm m$、$L=4.7\,\mu\mathrm m$、$T=300.15$ K、$V_{GS}=3.25$ V、$V_{SB}=0$。令 $J_{ik}=\partial Q_i/\partial V_k$，保留偏導本身的正負號。圖中虛線標出 1.81 V，右圖顯示 $-J_{GS}$。

| $V_{DS}$ (V) | 斜率 | $I_0$ (μA) | $g_m$ (μS) | $g_{ds}$ (μS) | $g_{mb}$ (μS) | $J_{GG}$ (fF) | $J_{GS}$ (fF) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | 兩者 | 0 | 0 | 1121.05 | 0 | 356.77 | −177.77 |
| 1.81 | 割線 | 1151.02 | 732.56 | 92.50 | 274.52 | 281.78 | −251.53 |
| 1.81 | 局部 | 1136.06 | 733.06 | 74.16 | 260.15 | 279.96 | −244.76 |
| 2.10 | 割線 | 1161.91 | 805.83 | 2.369 | 291.33 | 266.71 | −254.34 |
| 2.10 | 局部 | 1143.21 | 790.37 | 1.059 | 270.93 | 264.09 | −247.57 |

1.81 V 時電流降低 1.30%，輸出電導降低 19.83%。2.10 V 的電導相對差更大，絕對差卻只有約 1.31 μS。飽和後的輸出修正仍關閉。作為對照，先前 [BSIM3 示範卡](compact-vertical.md#二十條輸出曲線)在 1.81 V 的 $g_{ds}$ 是 19.66 μS，兩個候選的斜率都較大。

| $V_{DS}$ (V) | 斜率 | $Q_G$ (fC) | $Q_D$ (fC) | $Q_B$ (fC) | $Q_S$ (fC) | $Q_D/(Q_D+Q_S)$ |
|---:|---|---:|---:|---:|---:|---:|
| 0 | 兩者 | 1081.34 | −426.29 | −228.77 | −426.29 | 50.000% |
| 1.81 | 割線 | 861.63 | −232.04 | −287.17 | −342.42 | 40.393% |
| 1.81 | 局部 | 857.60 | −229.19 | −288.16 | −340.25 | 40.248% |
| 2.10 | 割線 | 859.63 | −230.11 | −287.61 | −341.91 | 40.227% |
| 2.10 | 局部 | 855.51 | −227.18 | −288.62 | −339.71 | 40.075% |

比例只移動約 0.15 個百分點，$Q_G$ 卻改變約 4 fC。原因是分配比例只描述反轉電荷的重心，總電荷和耗盡電荷也會隨通道分布改變。表格逐欄四捨五入，守恆檢查使用完整精度。

## 由同一條靜電關係決定局部場

由 $h=K-y^2-\gamma y$、$y=\sqrt{\psi}$ 得

$$
n(h)=-\frac{dh}{d\psi}=1+\frac{\gamma}{2y},\qquad
\nu=1+\frac{\gamma}{y_s+y_d},\qquad
n_{\rm use}=\begin{cases}n(h)&\text{局部}\\ \nu&\text{割線}.\end{cases}
\tag{404}
$$

源端表面電位較低時，耗盡層較薄，電位增加相同幅度會引起較大的耗盡電荷變化。割線把這個斜率沿通道取成常數。局部式直接使用該截面的斜率，消除[式（399）](compact-ward-dutton.md#割線近似差多少)中輸運和耗盡電荷使用不同表面電位的落差。以下用 $n$ 簡寫 $n_{\rm use}$。

令 $\Delta h=h_s-h_d$，$h(t)=(1-t)h_s+t h_d$。$t$ 只是積分參數。由 $dh/d\xi=-n U_c j/p$，得到對兩種模型均適用的式子

$$
\begin{aligned}
r&=\sqrt{p^2+j^2},\quad p=nU_T+h\,p/r,\quad w=p/n,\quad Z=\int_0^1 w\,dt,\\
U_c j&=\Delta h\,Z,\qquad
\xi(t)=\frac{x}{L}=\frac{\int_0^t w(u)\,du}{Z}.
\end{aligned}
\tag{405}
$$

$w$ 與 $Z$ 的單位為 V。$Z\ge U_T>0$，所以零汲壓下 $j=0$、$\xi=t$。微小汲壓沿用端點的對數平均求 $\Delta h$。兩種斜率在端點重合時一致，均勻的 $h$ 和 $y$ 讓正規化權重的一階變動在電荷積分中抵消，因此電流、電荷及其一階偏導相同。以 $\xi$ 代入[式（397）](compact-ward-dutton.md#四端電荷與一階偏導)即可計算端點電荷。

### 對端點電壓微分

$D_p=1-hj^2/r^3>0$。以 $h,n,j$ 為獨立變數，對式（405）的 $w$ 取偏導，

$$
w_h=\frac{p}{nrD_p},\qquad
w_n=\frac{U_T/D_p-w}{n},\qquad
w_j=-w_h\frac{hj}{r^2}.
\tag{406}
$$

局部式的 $dy=(dK-dh)/(2y+\gamma)$、$dn=-\gamma\,dy/(2y^2)$。同一組積分節點做割線對照時，用兩端傳入的 $d\nu$ 取代 $dn$。令 $dw_0=w_h\,dh+w_n\,dn$，先固定 $j$，再把電流的變化帶回權重，

$$
dj=\frac{Z(dh_s-dh_d)+\Delta h\int_0^1dw_0\,dt-j\,dU_c}
{U_c-\Delta h\int_0^1w_j\,dt},\qquad
dw=dw_0+w_j\,dj .
\tag{407}
$$

分母至少為 $U_c>0$，因為 $j$ 與 $\Delta h$ 同號。沿通道取 Gauss–Legendre 權重 $a_i$，將位置和權重一併微分，

$$
m_i=\frac{a_iw_i}{Z},\qquad dm_i=\frac{a_i\,dw_i-m_i\sum_k a_k\,dw_k}{Z},\qquad
\xi_i=(Mm)_i,\qquad d\xi_i=(M\,dm)_i .
\tag{408}
$$

$M$ 是[式（403）](compact-ward-dutton.md#計算與交叉驗證)的累積積分矩陣，求和上限改為節點數減一。移動電荷取 $Q_D=-WL C_{\rm ox}\sum_i m_i h_i\xi_i$，因此 $dm_i,dh_i,d\xi_i$ 都要保留。內部向量化計算一階偏導，再以鏈式法則連到專案的 Dense 與 Sparse Dual Number。Newton 的保護分支不在微分路徑中。

## 短通道的負電荷偏導

在 $L=0.5\,\mu\mathrm m$、$V_{GS}=V_{DS}=3.3$ V、$V_{SB}=0$ 時，$J_{DD}$ 分別為 −0.06317 fF（割線）、−0.06246 fF（局部）。沿用[原閘極輸入](compact-saturation.md#固定外層關係)，DIBL 使 $V_D$ 升高時 $K$ 也升高，

$$
K_D=\frac{\partial K}{\partial V_D}
=\Theta\,0.0732483490\frac{V_{DS}}{\sqrt{V_{DS}^2+(0.025\,\mathrm V)^2}},
\qquad
J_{DD}=\left.\frac{\partial Q_D}{\partial V_D}\right|_{K,V_S,V_B}+K_D J_{DG}.
\tag{409}
$$

局部式的 $K_D=0.004324$、$J_{DG}=-14.4451$ fF，乘積已足以解釋該點的負值。深飽和時，直接提高汲壓對電荷形狀的影響很小，DIBL 增加反轉電子，使 $Q_D$ 更負。用 $\pm 0.1$ mV 的汲壓擾動，同時補償閘壓保持 $K$ 固定，差分斜率的絕對值小於 $2\times10^{-8}$ fF。這是內在端點電荷的偏導，未包含接面與重疊電容。暫態穩定性仍需另外驗證。

## 數值誤差與負載線

[新增測試](../tests/test_bsim3_local.py)用三種方法分開檢查電流、電荷和導數。

1. 式（391–392）沿 $y$ 的 144 點積分給出電流與四個偏導的獨立基準。另在五個工作點用局部 $n(h)$ 沿 $\xi$ 逐步解電場與電荷。終端 $h$ 與已知汲端值相差最多 $3.47\times10^{-11}$ V，四端電荷與式（408）的最大差 $1.36\times10^{-25}$ C。
2. 用中心差分核對四個電流偏導和 16 個電荷偏導，檢查 $V_{DS}=0,\pm10^{-14}$ V、弱反轉、換向、電位平移和電荷守恆。
3. 沿用上輪 2,450 組偏壓，局部式用 96 點，另與 48、192 點及同節點的割線對照。下列為各欄的最大絕對差，可能出現在不同工作點。節點加倍只檢查數值收斂，不給出真實製程精度。

| 比較 | 電流 (A) | 電流偏導 (S) | 端點電荷 (C) | 電荷偏導 (F) |
|---|---:|---:|---:|---:|
| 原割線與局部 96 點 | 8.41e−5 | 1.46e−4 | 4.54e−15 | 7.34e−15 |
| 局部 Dense 正向與 Sparse 換向 | 2.60e−18 | 3.47e−18 | 6.06e−28 | 1.51e−27 |
| 局部 96 與 192 點 | 1.45e−15 | 6.77e−14 | 5.24e−26 | 1.49e−24 |
| 局部 48 與 192 點 | 1.34e−10 | 2.41e−9 | 3.04e−21 | 4.80e−20 |
| 割線 96 點與原割線 | 1.17e−15 | 3.95e−14 | 2.66e−26 | 1.43e−24 |

局部式的四端電荷和最大絕對值 $1.52\times10^{-28}$ C，$J$ 的行列和最大絕對值 $1.52\times10^{-28}$ F。兩種斜率的汲端電荷比例最大差 0.1544 個百分點。$g_{ds}$ 最大差 50.90 μS，出現在 $L=1\,\mu\mathrm m$、$V_{GS}=3.3$ V、$V_{DS}=1.8$ V、$V_{SB}=0$。

沿用[單顆 NMOS 電阻負載](../examples/bsim3_compare/body_study.py)，解 $V_D+R I_0=3.3$ V。180 組各取兩個起點，兩式各 360 次 Newton 求解皆收斂，步數中位數 3、最多 10。局部式最大殘差 $8.45\times10^{-10}$ V。兩式的工作點差距中位數約 0.14 μV，最大值 **18.78 mV**。最大差出現在 $L=0.5\,\mu\mathrm m$、$V_{GS}=2$ V、$V_{SB}=0$、$R=1$ kΩ，割線為 1.29930 V，局部為 1.31808 V。未測多節點電路及暫態。

## 計算成本與取捨

兩式的電流殘差評估次數中位數都是 2、最多 5。原割線每次只解兩個端點，電流積分有解析式，另以 24 點計算電荷。局部式每次要同時解 96 個截面，最後一次的權重兼算電荷。下表為本機單執行緒 OpenBLAS、Python 3.12.14、NumPy 2.3.5 的每工作點耗時中位數，單位 μs。取上表三個長通道偏壓平均，暖機後重複七批。

| 路徑 | 浮點輸入 | Dense 四端 | Sparse 四端 |
|---|---:|---:|---:|
| 原割線只算電流 | 149 | 310 | 275 |
| 原割線電流與電荷 | 196 | 1929 | 1571 |
| 96 點向量化割線電流與電荷 | 494 | 681 | 673 |
| 96 點向量化局部電流與電荷 | 473 | 692 | 732 |

原割線在電荷積分內逐點進行 Dual Number 運算。兩個向量化版本會先在陣列中算局部偏導，再傳遞至端點，浮點輸入也會計算內部偏導。這解釋了為何局部式的全套導數在這份 Python 實作中較快。各路徑工作量與計時波動不同，不能據此推論局部式在編譯後或純直流下更快。

局部式能讓耗盡電荷和沿通道的場使用同一個 $y(h)$。這項優點與轉折區 $g_{ds}$ 的差距，支持優先用它檢查後續物理假設。要把它放進電路內層，下一步可在保持偏導精度的前提下減少求積點，另評估純直流路徑。高場擴散係數、CLM 與能障修正如何和局部電場、準靜態電荷相容仍未解決。

## 重跑方式

從倉庫根目錄執行 `python3 -B -W error -m unittest tests.test_bsim3_local -v`。下列程式使用 `OPENBLAS_NUM_THREADS=1`，可依序執行。第一段重跑掃描，依上表順序每四個值為一組，最後六個值依次為電荷和、電荷偏導欄和與列和、$g_{ds}$ 差、$J_{GG}$ 差和電荷比例差。圖中 $V_{DS}$ 從 0 至 2.5 V，步長 0.01 V。

```python
from itertools import product
import numpy as np
from examples.bsim3_compare import separated as sep, local_slope as local
from tests.test_bsim3_separated import variables, gradient

def sample(v, length, order=None, mode="dense", secant=False):
    z = variables(v, mode)
    if order is None:
        s = sep.transport(*z, length=length*1e-6)
        current, q, steps = s.id, sep.charges(s), s.iterations
    else:
        current, q, steps = local.evaluate(*z, length=length*1e-6, order=order, secant=secant)
    values = np.array([[float(x), *gradient(x)] for x in (current, *q)])
    assert np.isfinite(values).all()
    return values, steps

grid = product([.5, .6, 1., 1.5, 3., 4.7, 5.],
               [.1, .6, .9, 1.2, 2., 3.25, 3.3],
               [0., 1e-7, .001, .05, .1, .5, 1.8, 1.81, 2.5, 3.3],
               [0., .5, 1., 2., 3.3])

perm = [0, 1, 4, 3, 2]
def metrics(a, b):
    e = abs(a - b)
    return [e[0,0], max(e[0,1:]), max(e[1:,0]), e[1:,1:].max()]
rows, steps = [], []
for length, g, d, b in grid:
    v = [g, d, -b, 0.]
    s, sc = sample(v, length)
    a, ac = sample(v, length, 96)
    rev, _ = sample([g, 0., -b, d], length, 96, "sparse")
    rev[0] *= -1
    ref, _ = sample(v, length, 192)
    test, _ = sample(v, length, 48)
    control, _ = sample(v, length, 96, secant=True)
    j = a[1:, 1:]
    rows.append(metrics(s, a) + metrics(a, rev[perm][:, perm])
                + metrics(a, ref) + metrics(test, ref) + metrics(control, s)
                + [abs(a[1:,0].sum()), max(abs(j.sum(0))), max(abs(j.sum(1))),
                   abs(s[0,2]-a[0,2]), abs(s[1,1]-a[1,1]),
                   abs(s[2,0]/(s[2,0]+s[4,0])-a[2,0]/(a[2,0]+a[4,0]))])
    steps.append([sc, ac])
print(len(steps), np.median(steps, axis=0), np.max(steps, axis=0))
print(np.max(rows, axis=0))

for vd in (0., 1.81, 2.1):
    for order in (None, 96):
        z, _ = sample([3.25, vd, 0., 0.], 4.7, order)
        print(vd, order, z[0, :4]*1e6, z[1:, 0]*1e15,
              z[1, [1, 4]]*1e15, z[2, 0]/(z[2, 0]+z[4, 0]))
```

第二段比較負載線。

```python
from itertools import product
from examples.bsim3_compare import body_study as load, separated as sep, local_slope as local
from tests.test_bsim3_separated import load_newton
import numpy as np

results = []
for length, vb, vg, r in product(load.LENGTHS, load.BULKS, load.GATES, load.RESISTANCES):
    def residual(vd):
        if use_local:
            current, _, _ = local.evaluate(vg, vd, vb, 0., length=length)
        else:
            current = sep.transport(vg, vd, vb, 0., length=length).id
        return vd - load.VDD + r*current

    for initial in (0., load.VDD):
        use_local = False
        s, ns = load_newton(residual, initial)
        use_local = True
        v, n = load_newton(residual, initial)
        results.append([abs(v-s), ns, n, abs(residual(v)), length, vb, vg, r, initial, s, v])
print(len(results), np.median(results, axis=0)[:4], np.max(results, axis=0)[:4])
print(max(results))
```

第三段按表格順序計時。

```python
from timeit import repeat
from statistics import median
from tests.test_bsim3_separated import variables
from examples.bsim3_compare import separated as sep, local_slope as local

def sec_full(v):
    s = sep.transport(*v)
    return s.id, sep.charges(s)

for mode in ("float", "dense", "sparse"):
    values = [[3.25, d, 0., 0.] for d in (0., 1.81, 2.1)]
    if mode != "float":
        values = [variables(v, mode) for v in values]
    for func in (lambda v: sep.transport(*v), sec_full,
                 lambda v: local.evaluate(*v, secant=True),
                 lambda v: local.evaluate(*v, order=96)):
        def bench():
            for v in values:
                func(v)
        bench()
        print(mode, round(1e6*median(repeat(bench, number=75, repeat=7))/225, 1))
```
