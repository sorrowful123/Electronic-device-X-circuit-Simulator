# 兩區域在汲端接合時，電路看到的斜率連續嗎？

**Researching · 2026-12-27 · `compact-ml`**　基準 `2ca5962`。[獨立算例](../examples/bsim3_compare/tail.py)延續[等效長度微擾](compact-clm.md)與[汲端接面研究](compact-junction.md)。本輪只問接合時的電流與電荷能否平滑微分。快速模型維持原設定。

**兩區接得平順，仍要檢查分界如何隨偏壓移動。** 在這個算例，電流和四端電荷對末段長度的一階變化都在零長度時消失。若長度隨超額汲壓的平方根增加，這個抵消仍不足以讓電導連續。換成線性增加，電導接得上，電導的斜率卻有折角。

![工作點 A 的三種啟動方式。電流都連續，平方根啟動讓輸出電導跳降 7.97 μS，閘電荷偏導跳升 2.91 fF。](figures/compact-tail.png)

左圖扣掉交界點電流，中、右圖扣掉**相同偏壓**的原通道偏導。右圖是帶正負號的偏導，未按電容慣例改號。空心點表示右極限。交界位置和三條長度曲線皆為刻意選定的測試條件。

## 先指定長度，求出交界電荷

考慮正向 NMOS，$x$ 從源端指向汲端。令末段長度 $L_t=uL$，交界 $X=(1-u)L$。$h=|Q_{\rm inv}|/C_{\rm ox}$，$h_s,h_d$ 指**原快速模型**的兩端值。用 $z=h_X-h_d$ 當作唯一新增未知量。保留原有的 $K$、DIBL、平均遷移率與 $U_c=LE_c$，主通道積分使用[局部輸運式](compact-local-slope.md)和實際長度 $(1-u)L$。令 $g=L\,d\psi/dx$，$\beta(g)=[1+(g/U_c)^2]^{-1/2}$，$n=1+\gamma/(2\sqrt{\psi})$，

$$
\begin{aligned}
K&=\psi_X+\gamma\sqrt{\psi_X}+h_X,\qquad
j=\frac{I}{WC_{\rm ox}v_{\rm sat}},\\
(1-u)U_c j&=\int_{h_X}^{h_s}w(h,j)\,dh,\qquad
U_c j=(h_X\beta(g_X)+n_X U_T)g_X .
\end{aligned}
\tag{461}
$$

以 $r=(x-X)/L\in[0,u]$ 描述末段，指定常曲率 $A_t=L^2 a$。算例把 $a$ 設為[均勻耗盡近似](../examples/bsim3_compare/gradual.py)的 $qN_A/\varepsilon_{\rm si}$。在二維 Poisson 方程中，橫向與垂直曲率的**和**才受空間電荷約束。將整個曲率分給橫向只作極限試算，不能由此確立製程參數。

$$
\psi(r)=\psi_X+g_X r+\tfrac12 A_t r^2,\qquad
g(r)=g_X+A_t r,\qquad
U_T\frac{dh}{dr}=h\,g(r)\beta(g(r))-U_c j .
\tag{462}
$$

這樣的構造使電位、電位梯度及電流連續。若末段的 $h(0)=h_X$，式（461–462）還保證 $h'(0)=-n_X g_X$，因此電荷密度和它的斜率也與主通道相接。兩段使用相同的分離漂移與擴散，$\rho_D=1$，便於回到原快速模型。這個假設有[內建場下的熱平衡限制](compact-junction.md#為什麼連輸運都要做對照)，故不讓有曲率的末段在零汲壓下保有固定長度。

### 不用除以末段長度

令 $\psi_{d0}$ 為原通道的汲端表面電位。末段終點固定電子準費米電位，表面電位由式（462）計算。Boltzmann 關係給出 $h_{\rm end}=h_d\exp[(\psi(u)-\psi_{d0})/U_T]$。令 $B(r)=\int_0^r g(s)\beta(g(s))\,ds/U_T$。有理化後，即使曲率或長度為零也可直接算，

$$
B(r)=
\frac{r(g_X+g(r))}
{U_T\big[\sqrt{1+(g_X/U_c)^2}+\sqrt{1+(g(r)/U_c)^2}\big]} .
\tag{463}
$$

將式（462）乘以積分因子 $e^{-B}$，從汲端往回積。令 $P=(\psi(u)-\psi_{d0})/U_T-B(u)$，則

$$
\begin{aligned}
h(r)&=h_d e^{P+B(r)}+\frac{U_c j}{U_T}\int_r^u e^{B(r)-B(s)}\,ds,\\
R(z)&=z-h_d\operatorname{expm1}(P)
       -\frac{U_c j}{U_T}\int_0^u e^{-B(s)}\,ds=0.
\end{aligned}
\tag{464}
$$

程式用 $\psi_X-\psi_{d0}=-z/[1+\gamma/(\sqrt{\psi_X}+\sqrt{\psi_{d0}})]$ 避免小量相減。將 $R$ 乘以正數 $2/(1+e^P)$ 後求根，指數項變成 $2h_d\tanh(P/2)$，遠離解的試探點也能避免直接算很大的 $e^P$。以下以 $\widehat R$ 表示縮放後的殘差。

**收集區消失時的關鍵條件**是 $u=0$ 給 $z=0$、$P=0$，此時殘差對未知量的偏導有明確下界，

$$
\widehat R_z=1+\frac{h_d}{n_d U_T}\ge1,\qquad
\frac{dz}{dV_i}=-\frac{\widehat R_{V_i}+\widehat R_u\,du/dV_i}{\widehat R_z}.
\tag{465}
$$

這只保證交界附近有局部平滑解。有限長度時需重新檢查。程式在 $0\le z\le h_s-h_d$ 以 Brent 法求根，收斂後才求隱式偏導。主通道沿用解析微分，末段光滑積分用 $10^{-24}$ 複步長求偏導，最後傳回 Dense 或 Sparse Dual Number。反向時交換源汲和電荷並改變電流符號。實作沒有對求根迭代或選根流程微分。

$z=0$ 時 $R\le0$。另一端 $z=h_s-h_d$ 時 $j=g_X=0$。令 $b=A_t u/U_c$，把這端的 $P$ 代入式（464），得到嚴格正號的條件

$$
V_{DS}>\frac{A_t u^2}{2}
  \left(\frac{b}{1+\sqrt{1+b^2}}\right)^2 .
\tag{466}
$$

若條件失敗，算例拒絕該指定長度。這只表示兩端無法夾住正向解，並未證明區間內絕無其他根。以 $L=0.681$ μm 的一個弱反轉點為例，硬指定末段 20 nm 需要超過 29.21 mV，實際只有 11.77 mV。

## 電荷如何接回原通道

令 $q_i$ 為主通道以自身長度計算的四端電荷，$C_L=WLC_{\rm ox}$。把 Ward–Dutton 的位置權重換回全長，末段內 $x/L=1-u+r$，

$$
\begin{aligned}
Q_G &= q_G + C_L\int_0^u (K-\psi)\,dr,\\
Q_B &= q_B - C_L\gamma\int_0^u \sqrt\psi\,dr,\\
Q_S &= q_S + u q_D - C_L\int_0^u (u-r)h\,dr,\\
Q_D &= -(Q_G+Q_B+Q_S).
\end{aligned}
\tag{467}
$$

最後一行等於把末段積分的 $C_L(\psi+\gamma\sqrt\psi+h-K)$ 差額全分給汲端。此處只是假設該側收集未平衡的通量，沒有獨立算出二維位移場。端點電荷守恆無法單獨驗證這項分配。這些式子適用於準靜態檢查，未包含接面耗盡電荷及重疊寄生。

## 為什麼一階抵消還不夠

想像在原本的局部解上切出同樣長度的最後一段，記交界電荷為 $h_X^*$。若兩段照原式輸運，任意位置切割都不改變電流和四端電荷。比較新末段與原解時，先把 $h_X$ 固定在 $h_X^*$。兩條剖面的起始值和斜率相同，第一個差別在曲率。

令 $A_c=L^2\psi''_{\rm local}(L)$，$\Delta A=A_t-A_c$，$\beta_d=\beta(g_d)$。由 $d(g\beta)/dg=\beta^3$，在式（462）再微分一次，可得汲端剖面差

$$
\delta\psi_{\rm end}=\frac12\Delta A\,u^2+O(u^3),\qquad
\delta h_{\rm end}=\frac{h_d\beta_d^3}{2U_T}\Delta A\,u^2+O(u^3).
\tag{468}
$$

固定汲極準費米電位所要求的 Boltzmann 電荷增量為 $h_d\,\delta\psi_{\rm end}/U_T$。將兩個電荷增量相減，再用式（465）修正 $h_X$，得到

$$
h_X-h_X^*=\frac{D_2}{2}u^2+O(u^3),\qquad
D_2=\frac{h_d(1-\beta_d^3)}{U_T+h_d/n_d}\Delta A .
\tag{469}
$$

令 $Y$ 代表 $I_D$ 或任一端點電荷。末段剖面相差 $O(u^2)$，乘上積分區間後只影響 $O(u^3)$。主通道則會感受到交界電荷移動。以 $Y_{h_d}$ 表示原通道只變動積分終點電荷的偏導，保持 $K,U_c,h_s,L$ 不變。故

$$
Y(V,u)-Y(V,0)=\frac12 Y_{h_d}D_2 u^2+O(u^3).
\tag{470}
$$

這就解釋了[式（422）](compact-clm.md#一段高場區等於少了一段通道嗎)的一階抵消，並給出下一階的係數。$h_d$ 很小時，二階係數也可能很小。式（470）是局部展開，不能直接外推到 10 nm。測試從[原通道曲率](../examples/bsim3_compare/gradual.py)算出右側係數，另以三點單側差分微分新解的 $Y_u$ 交叉比對。

### 交界測試

取 A 的 $V_\star=1.81$ V 作為**任意測試點**，$v=(V_{DS}-V_\star)/V_0$，$V_0=0.2$ V，$d_0=20$ nm。把 $u=(d_0/L)[v]_+^p$ 代入式（470）。$[v]_+$ 是正部，試算分開計算左右極限，不在零點對平方根微分。一般情況下 $Y_{h_d}D_2\ne0$，

| $p$ | $Y$ 的額外首項 | 交界處的結果 |
|---:|---|---|
| $1/2$ | 正部的一次方 | 電流與電荷連續，雅可比矩陣可能跳變 |
| $1$ | 正部的平方 | 一階導數連續，二階導數可能跳變 |
| $2$ | 正部的四次方 | 至少二階導數連續 |

平方根啟動時的一階偏導跳量為

$$
\left[\partial_{V_D}Y\right]_{+}-\left[\partial_{V_D}Y\right]_{-}
=\frac{Y_{h_d}D_2}{2V_0}\left(\frac{d_0}{L}\right)^2 .
\tag{471}
$$

A 的 $g_{ds}$ 從 74.157 降到 66.187 μS，$\partial Q_G/\partial V_D$ 從 −21.783 升到 −18.876 fF。式（471）預測的跳量分別為 −7.969 μS 和 +2.907 fF。用右側 10、40 nV 的偏導依 $\sqrt v$ 外推，兩者與解析值的相對差都低於 $2\times10^{-5}$。這些長度和極小步長僅測數學極限。

## 光滑不保證電導方向正確

沿用[接面研究的三個工作點](compact-junction.md)，$W=20$ μm、$T=300.15$ K、$V_S=0$。下表列出固定末段長度的結果，電導均為 μS。

| 例 | $L$ (μm) | $V_{GS},V_{DS},V_{SB}$ (V) | $\widehat R_z$ 在 $u=0$ | 原通道 | 10 nm |
|---|---:|---|---:|---:|---:|
| A | 4.7 | 3.25, 1.81, 0 | 7.61153 | 74.15653 | 80.77640 |
| B | 4.7 | 3.25, 2.10, 0 | 1.06361 | 1.05870 | 0.56342 |
| C | 0.55 | 3.00, 1.81, 2 | 1.00000056 | 9.37032 | 9.37033 |

C 的電導幾乎沒變。這裡保留局部主通道，只有指定長度的末段能變動表面電位。上輪的 161.09 μS 則來自整條通道聯立橫向電通量、兩端接面耦合和共用場因子的輸運式，不能視為這一輪應重現的目標。

再試一條不設有限開啟點、源汲互換對稱的長度曲線，

$$
u=\frac{d_0}{L}\frac{V_{DS}^2}{V_{DS}^2+V_0^2},\qquad
g_{ds}=\left.\partial_{V_D}I\right|_u+
       \left.\partial_u I\right|_V\frac{du}{dV_D}.
\tag{472}
$$

這條曲線只用於檢查。268 個點都有局部解，但以下兩點的第二項超過了原本很小的正斜率。固定 $u$ 欄在相同工作點保持長度不變，只去除末段長度的偏導。電導單位為 **nS**。

| $L$ (μm) | $V_{GS},V_{DS},V_{SB}$ (V) | 固定 $u$ | 長度變動項 | 總 $g_{ds}$ |
|---:|---|---:|---:|---:|
| 1.8 | 3.00, 2.10, 0 | +3.24125 | −4.55613 | −1.31488 |
| 2.8 | 3.25, 3.30, 0 | +0.00679 | −0.23030 | −0.22351 |

兩點的負號經 1、2 mV 五點差分確認。若在目前的正常 NMOS 工作區要求非負輸出電導，式（472）已不適用。即使把平方根換成光滑函數，也得先確認 $I_u$ 的大小和符號。直接截掉負電導會破壞電流和雅可比矩陣的一致性。

**研究判斷。** 保留原快速模型。這個常曲率末段有平滑匹配的局部解，尚未建立能隨偏壓預測的收集區。下一步優先檢查為何固定偏壓下延長末段會使電流下降，並區分局部曲率、擴散定律和載子離開表面電荷片的影響。待有二維資料，在相同的物理位置比較場、電流深度分布和反轉電子量，再選末段條件。未證明全域唯一性、實際電路收斂或暫態精度。

## 重跑與驗證

[9 項測試](../tests/test_bsim3_tail.py)包含獨立從汲端反向積分漂移擴散初值問題、零長度極限、二階係數、交界跳量、隱式一階偏導、四端守恆、源汲交換、微小正負汲壓和兩個負電導反例。從倉庫根目錄執行 `OPENBLAS_NUM_THREADS=1 python3 -B -W error -m unittest tests.test_bsim3_tail -v`。

140 個固定點和 128 個 Sobol 點各試五種長度，共 1340 組。原通道、固定 5、10、20 nm 及式（472）依序得到 268、248、248、247、268 組解。三種非零固定長度各拒絕 20 個零汲壓點，另有一組 20 nm 不滿足式（466）。1279 組解中最小 $\widehat R_z$ 約 0.432。主通道與末段的 Gauss 點數從 128／25 增至 192／38 後，電流和電荷的端點偏導最大絕對差小於 $1.31\times10^{-17}$ S 與 $1.24\times10^{-27}$ F。這檢查了求積的一致性，仍須獨立驗證物理假設。

<details>
<summary>重算三條曲線、A／B／C 和偏壓掃描</summary>

在倉庫根目錄以 `OPENBLAS_NUM_THREADS=1 python3 -B -W error` 依序執行。第一段輸出電流 (μA)、電導 (μS) 和閘電荷偏導 (fF)，`traces` 第 0 列是原通道，後三列分別為平方根、線性、平方啟動。

```python
import numpy as np
from ADEngine import ADContext
from examples.bsim3_compare import tail

def trace(d, power):
    length=4.7e-6
    ctx=ADContext("dense",4)
    g, v, b, s = [ctx.Var(x,i) for i,x in enumerate((3.25,1.81+d,0.,0.))]
    u=0. if d<=0. or power==0 else 20e-9/length*((v-1.81)/.2)**power
    r=tail.probe(g,v,b,s,length=length,fraction=u)
    return [float(r.current)*1e6,r.current.getDeriv(1)*1e6,r.charges[0].getDeriv(1)*1e15]
dv=np.r_[np.linspace(-.005,0.,11),1e-10,.00001,.00005,.0001,np.linspace(.0002,.018,70)]
traces=np.array([[trace(d,p) for d in dv] for p in (0,.5,1.,2.)])
from tests.test_bsim3_lateral import CASES
from tests.test_bsim3_separated import variables
print("A at 0 and 0.1 nV",traces[:,10:12,:])
for length,v in CASES[:3]:
    for nm in (0.,10.):
        r=tail.probe(*variables(v),length=length,fraction=nm*1e-9/length)
        print(nm,r.pivot,float(r.current)*1e6,r.current.getDeriv(1)*1e6)
```

第二段以 SI 單位比對解析的端點符號條件和實際拒絕情形，列出各組解數、拒絕數、負電導點數、最小值和加密求積前後的最大絕對差。

```python
import numpy as np
from itertools import product
from examples.bsim3_compare import tail, separated as sep
from scipy.stats import qmc
cases = list(product((.55,1.,1.8,2.8,4.7),(3.,3.25),(0.,2.),(0.,.05,.412,1.,1.81,2.10,3.30)))
cases += [( .5*10**l,3.3*g,3.3*b,3.3*d)
          for l,g,b,d in qmc.Sobol(4,scramble=True,seed=450).random_base2(7)]
from tests.test_bsim3_separated import variables, gradient

def limit(l,v,u):
    uc=sep._inputs(*v,l,sep.VSAT)[-1]
    a=tail.gradual.CURVATURE*l*l
    x=a*u/uc
    return .5*a*u*u*(x/(np.hypot(1.,x)+1))**2
for l,g,b,d in cases:
    if d and limit(l*1e-6,(g,d,-b,0.),.02/l) >= d:
        print("no bracket",l,g,b,d,limit(l*1e-6,(g,d,-b,0.),.02/l))
for nm in (0.,5.,10.,20.,None):
    rows=[]
    rejected=0
    for l,g,b,d in cases:
        v=variables((g,d,-b,0.))
        ds=v[1]-v[3]
        u=.02/l*ds**2/(ds**2+.2**2) if nm is None else .001*nm/l
        floor=limit(l*1e-6,(g,d,-b,0.),float(u))
        if float(u)>0. and not d>floor:
            try:
                tail.probe(*v,length=l*1e-6,fraction=u)
            except ValueError:
                rejected+=1
                continue
            raise AssertionError((l,g,b,d,floor))
        def solve(n):
            return tail.probe(*v,length=l*1e-6,fraction=u,order=n,tail_order=n//5)
        a,z=solve(128),solve(192)
        def vals(r):
            return np.array([[float(w),*gradient(w)] for w in (r.current,*r.charges)])
        err=abs(vals(a)-vals(z))
        assert np.isfinite(err).all()
        rows.append([a.pivot,a.current.getDeriv(1),float(a.current),
                     err[0,0],err[0,1:].max(),err[1:,1:].max()])
        if a.current.getDeriv(1)<0.:
            fixed=tail.probe(*v,length=l*1e-6,fraction=float(u))
            print(l,g,b,d,fixed.current.getDeriv(1),a.current.getDeriv(1))
    y=np.array(rows)
    print(nm,len(y),rejected,(y[:,1]<0.).sum(),y.min(0)[:3],y.max(0)[3:])
```

</details>
