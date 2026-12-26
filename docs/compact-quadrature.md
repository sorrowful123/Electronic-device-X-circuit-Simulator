# 局部耗盡斜率的積分成本

後續的[高場擴散試算](compact-diffusion.md)以式（414–419）檢查擴散係數的場相依性。原 32 點結論適用下文的固定擴散基準，場相依對照另以 48 點換元核對 384 點原座標。

**Researching · 2026-12-26 · `compact-ml`**　以 `481015f` 的[局部式](compact-local-slope.md)為基準，沿用均勻摻雜、D-Avg、分離輸運、準靜態 Ward–Dutton 和 $F=1$。只改計算方法。保留原 96 點算例，以 192 點為數值對照。

**建議**　在已掃描的範圍內，用 32 點換元法繼續研究局部式。純直流只算電流及需要的偏導。核對新物理項時保留原積分法，避免把取樣誤差誤認為物理差異。

![左圖中兩排短線代表各自的 32 個節點，換元後在轉折附近加密。右圖比較偏導誤差隨節點數的變化。](figures/compact-quadrature.png)

## 讓節點跟著轉折移動

原法用 $t=(h_s-h)/\Delta h$，其中 $\Delta h=h_s-h_d$，沿 $t$ 做 Gauss–Legendre 積分。高場下 $p(h,j)$ 的斜率會在很窄的電荷區間快速變化。直接減少節點可能漏掉這段變化，偏導尤其敏感。

[割線式](compact-saturation.md#省去沿通道的數值積分)只需端點就能求得粗估電流 $j_0$。取 $b_0=\nu U_T$，由割線端點解 $p_{0s},p_{0d}$ 定義單調座標。令 $u$ 從 0 到 1，

$$
\begin{aligned}
\ell_i&=\ln(p_{0i}/b_0),\qquad \ell(u)=(1-u)\ell_s+u\ell_d,\\
p_0&=b_0e^\ell,\qquad r_0=\sqrt{p_0^2+j_0^2},\qquad
h=r_0(1-e^{-\ell}),\\
D&=\frac{dh}{d\ell}=\frac{p_0^2+(b_0/p_0)j_0^2}{r_0}>0 .
\end{aligned}
\tag{410}
$$

這裡 $D$ 是換元的雅可比，單位 V。$D$ 小的區段，同樣的 $\ell$ 間距會對應更密的 $h$ 取樣。弱反轉下沿用 `log1p` 與 `expm1`，避免把極小的 $h$ 相減成零。令 $a_i$ 為原始求積權重，$M$ 為[式（403）](compact-ward-dutton.md#計算與交叉驗證)的累積積分矩陣。為了換回式（405）的 $dt$，

$$
\alpha_i=\frac{a_iD_i}{\sum_k a_kD_k},\qquad
t_i\simeq (M\alpha)_i,\qquad
Z\simeq\sum_i\alpha_i w_i,\qquad
w_i=\frac{p_i}{n(h_i)} .
\tag{411}
$$

$u$ 是計算用的參數，$t$ 是反轉電荷變化的比例，$\xi=x/L$ 才是 Ward–Dutton 用的實際位置。位置仍由 $\xi\simeq Mm$、$m_i=\alpha_i w_i/Z$ 得到。零汲壓時 $D$ 和 $w$ 沿通道皆為常數，$\alpha_i=a_i$，沒有 $0/0$。割線只提供座標與迭代初值。所有節點都用局部 $n(h)$ 重解電場。

**微分次序**　先在固定 $t$ 下對連續積分取偏導，再將值和偏導用同一組節點積分。因此式（407–408）以 $\alpha_i$ 代替 $a_i$，並以式（411）的 $t_i$ 算 $dh_i$。這近似的是連續模型的導數，與直接微分有限節點程式之間可能有求積誤差。差分驗證時，每次電壓擾動都會重算割線、節點與權重。

## 同時更新電流和局部場

原法每試一次電流就把每個截面的 $p_i$ 解到收斂。新法從式（410）的 $j_0,p_0$ 出發，一次 Newton 步同時更新所有未知量。令 $b_i=n_iU_T$、$r_i=\sqrt{p_i^2+j^2}$，則

$$
\begin{aligned}
f_i&=p_i-b_i-h_i p_i/r_i,\qquad
R=\Delta h\sum_i\alpha_i p_i/n_i-U_c j,\\
A_i&=\partial_{p_i} f_i=1-h_i j^2/r_i^3,\qquad
B_i=\partial_j f_i=h_i p_i j/r_i^3 .
\end{aligned}
\tag{412}
$$

每個 $f_i$ 只依賴本地 $p_i$ 和共同的 $j$。消去局部增量只需要一次純量除法和逐點運算，

$$
\delta j=\frac{R-\Delta h\sum_i\alpha_i f_i/(n_i A_i)}
{U_c+\Delta h\sum_i\alpha_i B_i/(n_i A_i)},\qquad
\delta p_i=-\frac{f_i+B_i\delta j}{A_i}.
\tag{413}
$$

在正根上 $A_i\ge b_i/p_i>0$。迭代中若 $A_i\le0$、更新後 $p_i\le0$、電流方向不符，或八次殘差檢查內未收斂，就在相同節點改用原有的區間保護求根。只在電流殘差及所有局部殘差都通過時接受解。最終偏導用隱微分計算，不對 Newton 分支微分。

## 誤差、守恆與工作點

沿用 2,450 組偏壓。各欄是與原 192 點結果比較的最大絕對差，涵蓋四個電流偏導、四個端點電荷與 16 個電荷偏導。這些數字衡量數值一致性，無法判定製程精度。

| 取樣 | 點數 | 電流 (A) | 電流偏導 (S) | 電荷 (C) | 電荷偏導 (F) |
|---|---:|---:|---:|---:|---:|
| 原座標 | 32 | 8.13e−9 | 1.39e−7 | 1.90e−19 | 2.60e−18 |
| 原座標 | 96 | 1.45e−15 | 6.77e−14 | 5.24e−26 | 1.49e−24 |
| 對數換元 | 16 | 2.95e−12 | 2.23e−10 | 1.67e−22 | 1.82e−21 |
| 對數換元 | 24 | 3.75e−15 | 2.12e−13 | 4.17e−26 | 2.39e−24 |
| 對數換元 | 28 | 1.14e−16 | 7.90e−15 | 1.82e−27 | 9.39e−26 |
| 對數換元 | 32 | 1.02e−16 | 2.87e−16 | 2.22e−27 | 3.28e−27 |

選 32 點，是因為 24 點的電流偏導最大差仍高於原 96 點，28 到 32 點的電荷偏導也有改善。32 點的聯立殘差評估中位數 2 次、最多 5 次，另有割線預估的成本。數值掃描中聯立求解皆在八次內完成。另以刻意給定的非正局部斜率測試備援求解。

- 32 點 Dense 正向與 Sparse 換向，最大電流偏導差 $3.47\times10^{-18}$ S，最大電荷偏導差 $8.08\times10^{-28}$ F。電荷和、電荷偏導欄和與列和的最大絕對值分別為 $1.52\times10^{-28}$ C、$5.05\times10^{-29}$ F、$1.52\times10^{-28}$ F。
- 另取 2,048 個 Sobol 點，長度以對數尺度分布在 0.5–5 μm，$V_{GS},V_{DS},V_{SB}$ 在 0–3.3 V。相對 192 點的四欄最大絕對差依次為 $1.01\times10^{-16}$ A、$8.80\times10^{-17}$ S、$2.02\times10^{-27}$ C、$2.61\times10^{-27}$ F。這兩組掃描都不保證外推精度。
- 獨立電壓差分時發現，在 $L=1\,\mu\mathrm m$、$V_{GS}=V_{DS}=3.3$ V、$V_{SB}=0$，$g_{ds}\simeq0.5313$ μS。10 μV 中心差分要從約 4.19 mA 的電流取出約 10.6 pA 的差，兩種積分法的斜率誤差都約 5.3 pS。調整步長後差距縮小。[回歸測試](../tests/test_bsim3_quadrature.py)改用 0.25 mV 五點差分，保留原容差。
- 180 組單節點電阻負載線分別從 0 和 3.3 V 起算，32 點直流與 192 點對照各 360 次都收斂，最多 10 步。兩者工作點最大差 $4.40\times10^{-14}$ V，32 點的電壓殘差最大 $8.45\times10^{-10}$ V。此處只檢查靜態工作點。

## 實測成本

[`local_slope.py`](../examples/bsim3_compare/local_slope.py) 保留 `evaluate` 作原座標對照。`reduced` 計算電流、電荷及輸入 Dual Number 所帶的一階偏導。`dc` 跳過電荷積分，收到一般浮點數時也跳過端點偏導。直流 Newton 需要電導，應看 Dense 或 Sparse 欄。

下表每格為兩次獨立計時的中位數，單位 μs／工作點，包含割線預估、端點靜電與遷移率。沿用 $L=4.7\,\mu\mathrm m$、$V_{GS}=3.25$ V、$V_{SB}=0$、$V_{DS}=0,1.81,2.1$ V。每次暖機後輪替四種路徑計七批，每批 60 輪，每輪三個工作點，OpenBLAS 單執行緒。兩種座標比較時也更換了求根法。

| 路徑 | 浮點 | Dense 四端 | Sparse 四端 |
|---|---:|---:|---:|
| 原 96 點，電流與電荷 | 522／513 | 840／650 | 671／636 |
| 換元 32 點，電流與電荷 | 411／368 | 546／541 | 535／544 |
| 原 96 點，純直流 | 421／380 | 568／553 | 572／546 |
| 換元 32 點，純直流 | 257／256 | 550／458 | 509／431 |

浮點純直流耗時下降約 33–39%。帶偏導的直流路徑也必須計算端點、遷移率和電流的導數，Dense 耗時下降約 3–17%，Sparse 約 11–21%。節點減少三分之二，整體耗時仍受其他運算與環境波動影響。這是 Python 單顆元件的實測，未量測完整電路。

## 重跑方式

從倉庫根目錄執行 `python3 -B -W error -m unittest tests.test_bsim3_quadrature -v`。以下三段各自可用 `OPENBLAS_NUM_THREADS=1 python3 -B -W error` 執行。第一段輸出原座標 16、24、28、32、48、96 點，換元 16、24、28、32 點，最後一列是換元 32 點換向誤差。每列四欄依序為電流、電流偏導、電荷、電荷偏導。另列守恆誤差和 Sobol 結果。

```python
from itertools import product
import numpy as np
from examples.bsim3_compare import local_slope as local
from tests.test_bsim3_separated import gradient, variables

grid = product([.5, .6, 1., 1.5, 3., 4.7, 5.],
               [.1, .6, .9, 1.2, 2., 3.25, 3.3],
               [0., 1e-7, .001, .05, .1, .5, 1.8, 1.81, 2.5, 3.3],
               [0., .5, 1., 2., 3.3])
def sample(v, length, order, mapped, mode="dense"):
    run = local.reduced if mapped else local.evaluate
    z = variables(v, mode)
    i, q, count = run(*z, order=order, length=length*1e-6)
    a = np.array([[float(x), *gradient(x)] for x in (i, *q)])
    assert np.isfinite(a).all()
    return a, count

def errors(a, b):
    e = abs(a-b)
    return [e[0,0], max(e[0,1:]), max(e[1:,0]), e[1:,1:].max()]

rows, counts = [], []
perm = [0, 1, 4, 3, 2]
for length, g, d, b in grid:
    v = [g, d, -b, 0.]
    ref, _ = sample(v, length, 192, False)
    a, count = sample(v, length, 32, True)
    rev, _ = sample([g, 0., -b, d], length, 32, True, "sparse")
    rev[0] *= -1
    row = []
    for order, mapped in [(16, False), (24, False), (28, False), (32, False),
                          (48, False), (96, False), (16, True), (24, True), (28, True)]:
        trial, _ = sample(v, length, order, mapped)
        row.extend(errors(trial, ref))
    row.extend(errors(a, ref))
    row.extend(errors(a, rev[perm][:, perm]))
    j = a[1:,1:]
    row.extend([abs(a[1:,0].sum()), max(abs(j.sum(0))), max(abs(j.sum(1)))])
    rows.append(row)
    counts.append(count)
print(len(rows), np.bincount(counts))
print(np.max(rows, axis=0)[:-3].reshape(-1, 4))
print(np.max(rows, axis=0)[-3:])

from scipy.stats import qmc
data = qmc.Sobol(4, scramble=True, seed=410).random_base2(11)
rows = []
for u,g,d,b in data:
    length = .5*10**u
    v = [3.3*g, 3.3*d, -3.3*b, 0.]
    ref, _ = sample(v, length, 192, False)
    a, _ = sample(v, length, 32, True)
    rows.append(errors(a, ref))
print(len(rows), np.max(rows, axis=0))
```

第二段核對負載線。輸出工作點差、兩種迭代步數及換元後的電壓殘差。

```python
from itertools import product
from examples.bsim3_compare import body_study as load, local_slope as local
from tests.test_bsim3_separated import load_newton
import numpy as np

results = []
for length, vb, vg, r in product(load.LENGTHS, load.BULKS, load.GATES, load.RESISTANCES):
    def residual(vd):
        if use_local:
            current = local.dc(vg, vd, vb, 0., length=length)
        else:
            current, _, _ = local.evaluate(vg, vd, vb, 0., length=length, order=192)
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

第三段按成本表順序計時。

```python
from statistics import median
from timeit import timeit
from tests.test_bsim3_separated import variables
from examples.bsim3_compare import local_slope as local

runs = (local.evaluate, local.reduced, lambda *v: local.dc(*v, mapped=False), local.dc)
for mode in ("float", "dense", "sparse"):
    bias = [[3.25, d, 0., 0.] for d in (0., 1.81, 2.1)]
    if mode != "float":
        bias = [variables(v, mode) for v in bias]

    def bench(run):
        for v in bias:
            run(*v)

    samples = [[] for run in runs]
    for run in runs:
        bench(run)
    for trial in range(7):
        for offset in range(len(runs)):
            i = (trial+offset) % len(runs)
            cost = timeit(lambda: bench(runs[i]), number=60)
            samples[i].append(cost*1e6/180)
    print(mode, [round(median(s), 1) for s in samples])
```
