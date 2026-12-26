# 分離輸運與 Ward–Dutton 四端電荷

後續的[割線與局部耗盡斜率比較](compact-local-slope.md)以式（404–409）量化式（399）的近似對電流、端點電荷、偏導及直流負載線的影響。

**Researching · 2026-12-26 · `compact-ml`**　接續[式（351–356）](compact-saturation.md#分開漂移與擴散)與[式（371–392）](compact-vertical.md)。以 `1b806df` 為基準。[獨立 NMOS 算例](../examples/bsim3_compare/separated.py)採用均勻摻雜、割線斜率、D-Avg、分離輸運的[固定參數](compact-saturation.md#固定外層關係)。為了讓同一個電流決定整條通道的空間分布，本輪先取輸出倍率 $F=1$。CLM 與能障修正仍保留在原研究中。

**電荷怎麼分？**　靠近源端的反轉電荷主要分給源端，靠近汲端的主要分給汲端。每一小段分給汲端的權重是它的相對位置 $x/L$。汲壓為零時電荷均勻，兩端各一半。下圖的例子升到 2.1 V 時，汲端分得 40.23%。形狀與比例都由輸運方程決定。

![左圖把反轉電荷分成源端和汲端兩塊面積。中圖顯示汲端電荷比例隨汲壓下降。右圖放大汲端最後百分之一，擴散超過漂移的區段僅占全長 0.183%。](figures/compact-ward-dutton.png)

左圖縱軸 $h=|Q_{\rm inv}|/C_{\rm ox}$ 以 V 表示，$Q_{\rm inv}$ 是單位面積反轉電荷。兩塊面積分別乘上 $-WL C_{\rm ox}$ 就是兩端的電荷。中圖是**儲存電荷的比例**。右圖是**同一截面上的電流組成**，兩種百分比意義不同。

## 從漂移速度得到位置

令 $\xi=x/L$，源端為 0，汲端為 1。$j=I_0/(WC_{\rm ox}v_{\rm sat})$、$b=\nu U_T$、$p$ 和 $r=\sqrt{p^2+j^2}$ 都以 V 表示。局部漂移速度有上限，電流中仍有擴散分量。由式（351）、（353）得到

$$
\frac{v_{\rm dr}}{v_{\rm sat}}=\frac{j}{r},\qquad
\frac{I_{\rm dr}}{I_0}=\frac{h}{r},\qquad
\frac{I_{\rm diff}}{I_0}=\frac{b}{p},\qquad
\frac{h}{r}+\frac{b}{p}=1 .
\tag{393}
$$

只有 $j\ne0$ 時才談電流占比。式（354）給出 $dh/d\xi=-\nu U_c j/p$。沿通道每一段流過相同的 $I_0$，因此

$$
\mathcal I=\int_{h_d}^{h_s}p\,dh=\nu U_c j,\qquad
\xi(h)=\frac{\int_h^{h_s}p\,dh}{\mathcal I}.
\tag{394}
$$

例如低場且 $h\gg b$ 時，$p\simeq h$，故 $h^2(\xi)\simeq(1-\xi)h_s^2+\xi h_d^2$。此時線性的是電荷的平方。相反地，當 $h\ll b$ 且擴散主導時，$p\simeq b$，才有 $h(\xi)\simeq(1-\xi)h_s+\xi h_d$。這說明電荷片近似本身沒有指定三角形。

## 零汲壓也能用的換元

在 $V_{DS}=0$ 時，直接套式（394）會碰到 $0/0$。令 $\ell=\ln(p/b)$，沿著 $\ell$ 取等距參數 $t$。由式（353）反解 $h$，

$$
\begin{aligned}
\ell(t)&=(1-t)\ell_s+t\ell_d,\quad 0\le t\le 1,\qquad p=b\exp(\ell),\\
h&=r(1-e^{-\ell}),\qquad w=p\frac{dh}{d\ell}=\frac{p^3+bj^2}{r}>0 .
\end{aligned}
\tag{395}
$$

式（394）分子與分母都含有 $\ell_s-\ell_d$。約去這項後，

$$
Z=\int_0^1 w(t)\,dt,\qquad
\xi(t)=\frac{1}{Z}\int_0^t w(u)\,du,\qquad
\langle f\rangle=\int_0^1 f\,d\xi=\frac{\int_0^1 fw\,dt}{Z}.
\tag{396}
$$

兩端相同時 $w$ 是正常數，$\xi=t$，不必對 $V_{DS}$ 設切換閾值。交換源汲時 $j$ 變號，$w(t)$ 與 $h(t)$ 反向，$\xi$ 變成 $1-\xi$。弱反轉下以 $\ell_i=\operatorname{log1p}(h_i p_i/(b r_i))$ 和 $h=r\operatorname{expm1}(\ell)/(1+\operatorname{expm1}(\ell))$ 保留很小的正電荷。

## 四端電荷與一階偏導

採準靜態近似。$A=WL C_{\rm ox}$ 的單位為 F。沿用端點靜電方程的常數 $K$，即 [`body._ends`](../examples/bsim3_compare/body.py) 的第一個輸入。$y=\sqrt{\psi}$，$K=h+y^2+\gamma y$。忽略固定電荷的常數偏移、重疊電容及接面電荷，定義

$$
\begin{aligned}
Q_D&=-A\langle \xi h\rangle,& Q_S&=-A\langle(1-\xi)h\rangle,\\
Q_B&=-A\langle\gamma y\rangle,& Q_G&=A\langle K-y^2\rangle=-(Q_D+Q_S+Q_B).
\end{aligned}
\tag{397}
$$

$Q_D/(Q_D+Q_S)$ 正是反轉電荷重心的相對位置。兩個容易手算的極限都取 $h_d/h_s\to0$。當 $h/h_s=\sqrt{1-\xi}$，此比例為 $(4/15)/(2/3)=2/5$。當 $h/h_s=1-\xi$，比例則為 $(1/6)/(1/2)=1/3$。因此固定 40／60 會漏掉弱反轉與高場下的變化。

零汲壓時，兩端電荷值相同，對汲壓的偏導仍有差別。一階擾動使 $h(\xi)$ 變化為 $(1-\xi)\,dh_s+\xi\,dh_d$。位置的擾動乘上原先的零電荷梯度，不貢獻一階項。代入式（397）得

$$
Q_D=Q_S=-Ah_s/2,\qquad
dQ_D=-A(dh_s/6+dh_d/3),\qquad
dQ_S=-A(dh_s/3+dh_d/6).
\tag{398}
$$

把端點依 $G,D,B,S$ 排列，直接檢查帶符號的 $J_{ik}=\partial Q_i/\partial V_k$。每一欄求和為零來自總電荷守恆，每一列求和為零來自四端同時平移電壓不影響電荷。兩者都不要求 $J$ 對稱。

### 割線近似差多少

輸運用 $\nu=1+\gamma/(y_s+y_d)$ 近似局部斜率。計算耗盡電荷仍採式（397）的局部平方根關係。在同一 $h$ 比較兩種表面電位，

$$
\psi_{\rm sec}=y_s^2+(h_s-h)/\nu,\qquad
\psi_{\rm sec}-y^2=\frac{\gamma(y-y_s)(y_d-y)}{y_s+y_d+\gamma}.
\tag{399}
$$

兩端差值為零，在 $y=(y_s+y_d)/2$ 最大。圖中 2.1 V 的例子最大差值為 **23.50 mV**，已接近熱電壓。這是模型內部的近似差異，並非與量測相比的誤差。即使電荷完全守恆，仍需比較[局部斜率](compact-vertical.md)對電荷與電容的影響。

## 汲端附近的擴散電流

式（393）中的 $b/p$ 是局部擴散占比。其沿長度的平均值、兩個電流分量相等的截面與擴散超過漂移的相對長度分別為

$$
\overline f_{\rm diff}=\frac{b(h_s-h_d)}{\mathcal I},\quad
h_*=\frac12\sqrt{4b^2+j^2},\quad
\frac{L_{\rm diff}}L=\frac{\int_{h_d}^{h_c}p\,dh}{\mathcal I},
\qquad h_c=\min(h_s,\max(h_d,h_*)).
\tag{400}
$$

最後一式只用於 $V_{DS}>0$ 的診斷。分界點由 $p=2b$ 得到，截斷只為把觀察區限在通道內，不參與電流、電荷或導數運算。$W=20\,\mu\mathrm m$，$T=300.15$ K。下表長度以 μm、電壓以 V 表示。

| $L$ | $V_{GS}$ | $V_{DS}$ | $V_{SB}$ | $I_0$ (μA) | 汲端速度 / $v_{\rm sat}$ | 汲端擴散占比 | 全長平均擴散占比 | $L_{\rm diff}/L$ | 汲端電荷比例 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4.7 | 3.25 | 0.10 | 0 | 109.62 | 0.0093 | 1.49% | 1.45% | 0 | 49.53% |
| 4.7 | 3.25 | 1.50 | 0 | 1090.09 | 0.3637 | 5.98% | 2.19% | 0 | 41.51% |
| 4.7 | 3.25 | 1.81 | 0 | 1151.02 | 0.8439 | 22.66% | 2.48% | 0 | 40.39% |
| 4.7 | 3.25 | 2.10 | 0 | 1161.91 | 0.9899 | 99.14% | 2.69% | 0.183% | 40.23% |
| 0.55 | 3.00 | 1.81 | 2 | 3284.60 | 0.9989 | >99.99% | 5.18% | 1.469% | 42.63% |
| 1.0 | 0.90 | 0.10 | 0 | 12.06 | 0.0539 | 79.44% | 46.37% | 31.198% | 38.73% |

漂移電流與 $h v_{\rm dr}$ 成正比。即使汲端電子速度接近上限，當地載子很少時，漂移仍只能維持小部分電流。長通道 2.1 V 例中，模型把擴散主導區壓到約 8.6 nm。這個長度來自一維近似，不能當作實際夾止區寬度。高場下沿用 $\mathcal D_0=\mu_{\rm eff}U_T$ 仍缺物理校準，見[高場擴散試算](compact-saturation.md#只改高場擴散)。

## 計算與交叉驗證

直流用式（355）解析積分，無須沿通道布點。純量求根後依式（356）傳遞一階導數，避免微分 Newton 步數與保護分支。端點以 $n_i=1+\gamma/(2y_i)$、$v_i=V_i-V_B$ 計算

$$
dy_i=\frac{U_T\,dK+h_i\,dv_i}{2y_i(h_i+n_i U_T)},\qquad
dh_i=\frac{h_i(dK-n_i\,dv_i)}{h_i+n_i U_T}.
\tag{401}
$$

直接求 $dh_i$ 能避免關斷時從兩個很接近的電位偏導相減而損失精度。例 $L=0.55\,\mu\mathrm m$、$V_{GS}=0$、$V_{DS}=3$ V、$V_{SB}=2$ V，$I_0=2.0352\times10^{-24}$ A。對獨立積分電流做五點差分得到 $g_{mb}\simeq1.5146\times10^{-23}$ S，與式（401）一致。

電荷取 24 點 Gauss–Legendre 積分。對端點的 $\ell$ 微分式（395），

$$
d\ell=\frac{p}{w}\left[dh-\frac{h}{r^2}
\left(\frac{p^2}{b}\,db+j\,dj\right)\right].
\tag{402}
$$

每個內點直接算 $p,h,w$，無須再求根。若 $m_i=a_iw_i$、$u_i=m_i h_i$，$a_i$ 是 $[0,1]$ 的求積權重，用 Legendre 多項式積分插值求累積位置。以 $z_i=2t_i-1$、$P_k$ 為第 $k$ 階 Legendre 多項式，

$$
M_{ij}=t_i+\frac12\sum_{k=1}^{23}
[P_{k+1}(z_i)-P_{k-1}(z_i)]P_k(z_j),\qquad
\xi_i\simeq\frac{(Mm)_i}{\sum_j m_j},\qquad
Q_D\simeq -A\frac{u^\mathsf{T}Mm}{(\sum_j m_j)^2}.
\tag{403}
$$

分子的微分為 $(du)^\mathsf{T}(Mm)+(M^\mathsf{T}u)^\mathsf{T}dm$，兩次矩陣乘法均只需浮點值。這種寫法只供一階 Dual Number 使用。電流和電荷的二階行為另以偏導差分觀察。

### 驗證結果

從倉庫根目錄執行 `python3 -B -W error -m unittest tests.test_bsim3_separated -v`。[八項測試](../tests/test_bsim3_separated.py)涵蓋以下範圍。

- **電流與偏導**　用先前沿 $y$ 的 144 點積分值交叉檢查，另測 $V_{DS}=\pm10^{-14}$ V。長通道零汲壓的電導為 1121.048 μS。舊分界條件 $j=h_d+b$ 在 $V_{DS}\simeq1.822838$ V 成立。把差分間隔從 100 μV 縮至 10 μV，左右兩側的 $\partial g_{ds}/\partial V_D$ 估計差從 $3.26\times10^{-7}$ 降到 $3.26\times10^{-8}$ A/V²。這是局部檢查。
- **獨立空間積分**　四個工作點改由式（351）逐步解 $e$，以 DOP853 沿 $\xi$ 積分 $dh/d\xi=-\nu U_c e$ 和式（397）的四個電荷，閘極直接積 $K-y^2$。與算例相比，汲端 $h$ 最大差 $4.15\times10^{-11}$ V，四端電荷最大絕對差 $1.43\times10^{-25}$ C。兩路共用同一個電流和起始端點。
- **端點偏導**　六個工作點以 10 μV 中心差分檢查四個電流偏導與 16 個電荷偏導，另做式（398）、源汲互換、電位平移和弱反轉極限測試。
- **直流負載線**　沿用[第五冊條件](../examples/bsim3_compare/body_study.py)，從 0 與 3.3 V 兩端起算，以 Dual Number 算 $V_D+RI_0-3.3\,\mathrm V$ 的導數。180 組負載共 360 次有區間保護的 Newton 求解皆收斂，步數中位數 3、最多 10。最大殘差 $8.42\times10^{-10}$ V，與 Brent 法的最大電壓差 $7.76\times10^{-10}$ V。尚未驗證多節點電路、時間離散或暫態收斂。

### 重現工作點與掃描

以下從倉庫根目錄以 Python 執行。第一段列出表中的電流、速度、三個擴散指標及電荷比例。圖的左、右兩欄用式（394）將 $h_s$ 到 $h_d$ 的 1300 個等距值換成位置。中欄取 0 到 3.3 V 的 250 個等距汲壓。

```python
from math import hypot
from examples.bsim3_compare import separated as sep

def report(length, g, d, b):
    s = sep.transport(g, d, -b, 0., length=length*1e-6)
    p, r = sep._p(s.hd, s.b, s.j)
    def area(h):
        return sep._area(h, s.hd, h-s.hd, s.b, s.j)[0]
    hc = min(s.hs, max(s.hd, hypot(s.b, s.j/2)))
    _, qd, _, qs = sep.charges(s)
    print(s.id*1e6, s.j/r, s.b/p, s.b*(s.hs-s.hd)/area(s.hs),
          area(hc)/area(s.hs), qd/(qd+qs))

for vd in (.1, 1.5, 1.81, 2.1):
    report(4.7, 3.25, vd, 0.)
report(.55, 3., 1.81, 2.)
report(1., .9, .1, 0.)
```

第二段在 2,450 組偏壓比較正向 Dense 和換向 Sparse。兩端互換後還原順序與電流符號，電流、電流偏導、電荷及電荷偏導的最大絕對差分別為 $1.74\times10^{-18}$ A、$3.47\times10^{-18}$ S、$8.08\times10^{-28}$ C、$4.04\times10^{-27}$ F。四端電荷和最大絕對值為 $2.02\times10^{-28}$ C，電荷雅可比的行列和最大絕對值低於 $2.73\times10^{-27}$ F。每點電流殘差評估中位數 2 次，最多 5 次。每次還要解兩個式（353）端點，電荷重用最後一次的兩個解，不再求根。此計數不含靜電求根。

```python
from itertools import product
import numpy as np
from tests.test_bsim3_separated import variables, gradient, sep

grid = product([.5, .6, 1., 1.5, 3., 4.7, 5.],
               [.1, .6, .9, 1.2, 2., 3.25, 3.3],
               [0., 1e-7, .001, .05, .1, .5, 1.8, 1.81, 2.5, 3.3],
               [0., .5, 1., 2., 3.3])
def sample(v, length, mode):
    s = sep.transport(*variables(v, mode), length=length*1e-6)
    q = sep.charges(s)
    out = (s.id, *q)
    a = np.array([[float(x), *gradient(x)] for x in out])
    assert np.isfinite(a).all()
    return a, s.iterations

perm = [0, 1, 4, 3, 2]
errors, steps = [], []
for length, g, d, b in grid:
    a, iterations = sample([g, d, -b, 0.], length, "dense")
    rev, _ = sample([g, 0., -b, d], length, "sparse")
    rev[0] *= -1
    error = abs(a - rev[perm][:, perm])
    c = a[1:, 1:]
    errors.append([error[0,0], max(error[0,1:]), max(error[1:,0]),
                   error[1:,1:].max(), abs(a[1:,0].sum()),
                   max(abs(c.sum(0))), max(abs(c.sum(1)))])
    steps.append(iterations)
print(len(steps), np.median(steps), max(steps), np.bincount(steps))
print(np.max(errors, axis=0))
```
