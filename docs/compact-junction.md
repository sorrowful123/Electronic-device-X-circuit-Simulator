# 汲端接面如何影響閘下通道

接續的[兩區域交界檢查](compact-tail.md)從原快速模型出發，用式（461–472）分析收集區消失時電流與四端電荷的偏導。

**Researching · 2026-12-26 · `compact-ml`**　基準 `b9bb8d2`。延續[橫向電通量與端點擾動](compact-lateral.md#直接擾動汲端表面電位)。這次把閘下表面電位當作未知量，讓接面與通道之間的電通量決定它。先做[離線算例](../examples/bsim3_compare/junction.py)，保留原有的快速直流模型。

**接面耦合能讓飽和區電流重新對汲壓敏感。** 以短通道 C 為例，固定原有閘壓修正 $K$，外加汲壓微升 1 mV，汲端表面電位的一階增量從約 0.56 nV 變成 0.334 mV。包含原有 DIBL 的 $g_{ds}$ 從 10.06 升至 161.09 μS。這組假設仍然錯估基板反偏的影響，也沒有證明通道實際縮短了多少。

![短通道 C。接面耦合讓外加汲壓傳進通道。靠近汲端時反轉電荷量很小，維持相同電流需要很大的擴散貢獻。右圖為兩種端點條件和 BSIM3 的電導。](figures/compact-junction.png)

左圖為固定 $K$ 時 $\partial\psi/\partial V_D$，兩條曲線使用相同輸運式。中圖的 $h$ 和虛線 $j$ 單位都是 V，兩者的比例可檢查電荷片能否解釋電流。右圖使用完整端點偏導，縱軸為對數刻度。

## 一個可檢驗的接面邊界

令 $t=x/L$、$\dot\psi=d\psi/dt$。表面電位 $\psi$ 及電子準費米電位 $v$ 均相對基體，$v_s=V_S-V_B$、$v_d=V_D-V_B$。$h=|Q_{\rm inv}(x)|/C_{\rm ox}$、$h_0=N U_T$，$\psi_r=0.9$ V。沿用[式（438）](compact-lateral.md#先固定兩端只改通道內部)，$\ell=\varepsilon_{\rm si}/C_{\rm ox}$，$f=F_x/L$ 為沿正 $x$ 方向、以電位梯度定號的正規化通量，單位 V。

$$
f=\frac{\ell^2}{\gamma L^2}\sqrt\psi\,\dot\psi,\qquad
\dot f=\psi+\gamma\sqrt\psi+h-K,\qquad
h=h_0\exp\!\left(\frac{\psi-\psi_r-v}{U_T}\right).
\tag{450}
$$

原端點同時滿足 $v=v_i$ 與 $K=\psi_i+\gamma\sqrt{\psi_i}+h_i$。當 $h_d$ 很小，固定 $K$ 後，原端點式使 $\partial\psi_d/\partial V_D$ 趨近零。這次仍把電子準費米電位接到兩端電極，另假設接面附近每單位寬度有等效電容 $C'_{\rm edge}$（F/m）。用它近似閘邊外側的靜電響應。把每單位寬度的電荷除以 $LC_{\rm ox}$，得到兩個 Robin 邊界，

$$
\begin{aligned}
c&=\frac{C'_{\rm edge}}{LC_{\rm ox}}
  =\eta\frac{\ell}{L},\qquad \eta=\frac{C'_{\rm edge}}{\varepsilon_{\rm si}}>0,\\
u_s&=-f(0)=c(V_{\rm bi}+v_s-\psi_s),\\
u_d&= f(1)=c(V_{\rm bi}+v_d-\psi_d).
\end{aligned}
\tag{451}
$$

負號來自源端的外法向。簡化成兩平面時，$\eta$ 約為有效深度除以間距。兩端同用一組常數，才可交換源汲。$V_{\rm bi}$ 是未外加偏壓時假想接面區相對基體的電位。取 1 V，$\eta$ 試 0.25、1、4，均未由製程校準。$\eta\to0$ 給零通量，$\eta\to\infty$ 趨向 $\psi_i=V_{\rm bi}+v_i$。兩者都不同於用原端點方程重算 $\psi_i$ 的對照組 `coupling=None`。

## 為什麼連輸運都要做對照

即使 $V_{DS}=0$，接面的內建電場也能讓 $\psi$ 隨位置變化。熱平衡要求 $\dot v=0$，因此 $U_T\dot h=h\dot\psi$。令 $U_c=L v_{\rm sat}/\mu_{\rm eff}$、$e=\dot\psi/U_c$、$\beta=(1+e^2)^{-1/2}$。把此關係代回[原式（439）](compact-lateral.md#先固定兩端只改通道內部)會得到

$$
j_{\rm old}=\beta h e-\frac{U_T}{U_c}\dot h
     \ \xrightarrow{\dot v=0}\ (\beta-1)h e .
\tag{452}
$$

這說明只限制漂移速度、擴散係數保持常數的寫法，在有內建場的熱平衡剖面上會留下局部假電流。上輪零汲壓時 $\psi$ 均勻，所以沒有遇到這個問題。這輪令漂移與擴散共用同一因子，先檢查滿足熱平衡的最簡單情形，

$$
j=\frac{I_D}{WC_{\rm ox}v_{\rm sat}}
=\beta\left(he-\frac{U_T}{U_c}\dot h\right)
=\frac{\beta h}{U_c}\dot v,\qquad \dot j=0 .
\tag{453}
$$

這是試驗性的高場 Einstein 關係，未涵蓋載子加熱或非局部輸運。$h$ 與 $\psi$ 由式（450）聯立決定，無須套用局部關係 $\dot h=-n\dot\psi$。兩組都保留原有的 $K$、DIBL、$F=1$ 和由**原端點**算出的 D-Avg。這樣才能單獨檢查邊界影響，仍有重複計入汲壓耦合的可能。

## 怎麼算電流和電荷

用 $\bar v=(v_s+v_d)/2$、$X=(V_D-V_S)/(2U_T)$，引入 $b=(\psi-\psi_r-\bar v)/U_T$、$a=\exp[(\bar v-v)/U_T]$。此時 $h=h_0e^b a$，兩端 $a_s=e^X$、$a_d=e^{-X}$。把式（453）寫成可積分的一階方程，

$$
\dot a=-\frac{j U_c}{U_T h_0}\frac{e^{-b}}{\beta},\qquad
R_{ij}=\int_{t_i}^{t_j}\frac{e^{-b}}{\beta}\,dt,\qquad R=R_{0M}.
\tag{454}
$$

$M$ 暫指網格區間數。每格令 $\psi$ 線性，$q_k=(b_{k+1}-b_k)/2$、$e_k=\Delta\psi_k/(U_c\Delta t_k)$。對單格精確積分，然後用兩端值消去未知的 $j$，

$$
\begin{aligned}
R_{k,k+1}&=\Delta t_k\sqrt{1+e_k^2}\,
  e^{-(b_{k+1}+b_k)/2}\frac{\sinh q_k}{q_k},\\
j&=\frac{2 h_0 U_T}{U_c}\frac{\sinh X}{R},\qquad
h_i=h_0e^{b_i}\frac{e^X R_{iM}+e^{-X}R_{0i}}{R}.
\end{aligned}
\tag{455}
$$

$q_k=0$ 時比值取 1。兩側各自累加，避免用總和減去幾乎相等的前綴。$X$ 直接由 $V_D-V_S$ 算出，避免極小汲壓在扣除基體電位後消失。$V_D=V_S$ 時 $a$ 處處等於 1，電流為零，微分只留下 $\sinh X$ 的導數，

$$
g_{ds}(0)=\frac{WC_{\rm ox}v_{\rm sat}h_0}{U_c R}
=\frac{WC_{\rm ox}v_{\rm sat}}{U_c}
  \left(\int_0^1\frac{dt}{\beta h}\right)^{-1}.
\tag{456}
$$

可把式（456）理解成沿程微小電阻串聯。均勻通道還原[式（442）](compact-lateral.md#零汲壓也可用的座標)。內建場會改變零偏電導，所以需要另查低場和弱反轉。

以 $t_i=\sin^2(i\pi/2M)$ 加密兩端，$m_i$ 為梯形積分權重。用 $\sqrt\psi\,d\psi=\frac23 d(\psi^{3/2})$ 計算面通量，將式（450）在每一個控制體積積分，

$$
f_{i+1/2}=\frac{2\ell^2}{3\gamma L^2}
  \frac{\psi_{i+1}^{3/2}-\psi_i^{3/2}}{t_{i+1}-t_i},\qquad
m_i(\psi_i+\gamma\sqrt{\psi_i}+h_i-K)=f_{i+1/2}-f_{i-1/2}.
\tag{457}
$$

端點外側通量分別取 $-u_s,u_d$。對照組指定 $\psi_s,\psi_d$ 後，由端點的半格平衡反算 $u_s,u_d$。記 $\langle z\rangle=\sum_i m_i z_i$、$A=WLC_{\rm ox}$。沿用 Ward–Dutton 的移動電荷權重並將兩側位移通量分給相應的端點，

$$
\begin{aligned}
Q_D&=A(u_d-\langle t h\rangle),&
Q_S&=A(u_s-\langle (1-t)h\rangle),\\
Q_B&=-A\gamma\langle\sqrt\psi\rangle,&
Q_G&=A\langle K-\psi\rangle=-(Q_D+Q_S+Q_B).
\end{aligned}
\tag{458}
$$

後文用 $M_{\rm inv}=A\langle h\rangle$ 表示反轉電子總量的大小。$Q_G+Q_B=M_{\rm inv}-A(u_s+u_d)$，不能直接把端點電荷和當作通道電子量。這裡未加接面耗盡電容和重疊電容。新增寄生之前須先確認通量的歸屬。

Newton 法使用解析矩陣。微分式（455）時，$\coth q-1/q$ 在 $|q|\le 10^{-3}$ 用 $q/3-q^3/45$。收斂後用[式（444）](compact-lateral.md#電荷和端點偏導)做隱式微分，以 $10^{-24}$ 複步長算光滑殘差和輸出的方向導數，將一階偏導送回 Dense 或 Sparse Dual Number。迭代步數、線搜尋與後文的門檻判定都不進入偏導。這裡要解稠密矩陣，只供離線檢查。

## A、B、C 的比較

$W=20$ μm、$T=300.15$ K，$V_S=0$。A、B 取 $L=4.7$ μm、$V_{GS}=3.25$ V、$V_{SB}=0$，$V_{DS}$ 分別為 1.81、2.10 V。C 取 $L=0.55$ μm、$V_{GS}=3$ V、$V_{SB}=2$ V、$V_{DS}=1.81$ V。新算例主表使用 512 格。前兩欄沿用[上輪參考值](compact-lateral.md)，最後一欄用 ngspice 44.2 和 [BSIM3v3.3.0 示範卡](../examples/bsim3_compare/demo.mod)重跑。

| $g_{ds}$ (μS) | 快速局部式 | 式（439）原端點 | 式（453）原端點 | 接面 $\eta=0.25$ | 接面 $\eta=1$ | 接面 $\eta=4$ | BSIM3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 74.16 | 97.49 | 92.70 | 58.05 | 77.85 | 92.19 | 19.66 |
| B | 1.06 | 2.76 | 2.61 | 10.62 | 19.20 | 24.17 | 11.52 |
| C | 9.37 | 10.14 | 10.06 | 93.64 | 161.09 | 186.43 | 203.73 |

**主要差別出在邊界。** 固定原端點時，C 換輸運式後只差約 0.08 μS。接面耦合則使 $g_{ds}$ 明顯上升。B 在 $\eta=0.25$ 接近示範值，A 仍然偏高。即使固定 $\eta=1$，將 $V_{\rm bi}$ 從 0.95 改為 1.05 V，C 的 $g_{ds}$ 也會從 165.94 變成 156.43 μS。不能用一個工作點判定兩個未知數。

依[式（445）](compact-lateral.md#分開原有-dibl-與端點的直接反應)，$\chi=\partial K/\partial V_D$。以端點偏導組合 $\mathcal D_D=\partial_{V_D}-\chi\,\partial_{V_G}$ 隔離固定 $K$ 的直接反應。下表每格依序為式（453）的原端點與 $\eta=1$。$M'_{\rm inv}$ 為固定外部閘壓時對汲壓的偏導。

| 例 | $\mathcal D_D\psi_d$ (V/V) | $\mathcal D_D I_D$ (μS) | $I_D$ (μA) | $M'_{\rm inv}$ (fF) |
|---|---:|---:|---:|---:|
| A | 0.869 / 0.629 | 92.70 / 77.85 | 1137.62 / 1135.99 | −33.34 / −27.09 |
| B | 0.0598 / 0.374 | 2.61 / 19.20 | 1149.58 / 1146.31 | −1.05 / −7.84 |
| C | $5.59\times10^{-7}$ / 0.334 | 0.000177 / 151.86 | 3469.57 / 3392.65 | +0.104 / −0.758 |

C 的 161.09 μS 中，151.86 μS 為固定 $K$ 的直接反應，其餘約 9.23 μS 來自 $\chi g_m$。C 的 $Q_G+Q_B$ 對汲壓的偏導為 −2.137 fF，若忽略式（458）的通量項，會高估反轉電荷的變化量。上輪式（447）的 $\alpha$ 來自另一個工作點剖面與輸運假設，不能直接套到新邊界。

## 夾止區有多長

當 $V_{DS}>0$ 且 $h$ 往汲端下降時，至少有兩個不同的問題。

1. **反轉電子還能有效屏蔽電位嗎？** 在固定局部準費米電位時，$\partial h/\partial\psi=h/U_T$。與閘極及耗盡項斜率 $n=1+\gamma/(2\sqrt\psi)$ 相比，$h\le nU_T$ 表示反轉電荷對局部電位的響應已較弱。
2. **光靠漂移能傳送全部電流嗎？** 式（453）的漂移項滿足 $|\beta h e|\le h$。若 $h<|j|$，即使漂移達到飽和速度，仍需要其他貢獻才能維持電流。用整個電流除以反轉電荷片會得到

$$
\frac{|I_D|}{W C_{\rm ox} h(x)}
=v_{\rm sat}\frac{|j|}{h(x)} .
\tag{459}
$$

下表從汲端往源端找第一次越過各門檻的位置，對相鄰節點線性插值。全取 $\eta=1$。破折號表示汲端就未達該條件。

| 例 | $h_d$ (V) | $j$ (V) | $h\le nU_T$ 的末段 (nm) | $h<j$ 的末段 (nm) |
|---|---:|---:|---:|---:|
| A | 0.0710 | 0.2192 | — | 11.27 |
| B | $1.20\times10^{-4}$ | 0.2212 | 0.94 | 14.04 |
| C | $2.47\times10^{-12}$ | 0.6546 | 0.14 | 10.55 |

若額外要求**所有電流都由這張電荷片負責，且總輸運速度也不能超過 $v_{\rm sat}$**，則端點 Boltzmann 關係給出必要條件

$$
\psi_d\ \ge\ \psi_r+v_d+U_T\ln\frac{|j|}{h_0},\qquad j\ne0 .
\tag{460}
$$

C 的右側為 4.786 V，模型只給 4.106 V。現有式（453）只限制漂移，擴散仍能攜帶電流，所以式（460）是額外假設的檢查。特別是 0.14 nm 已小到不能當成連續介質模型量出的實體寬度。這兩段長度都不宜直接從 $L$ 扣掉，門檻也不參與電流或電荷公式。

## 哪些現象還沒有解釋

- **基板反偏。** 沿用[電導轉折判準](compact-gradual.md#電導偏差換號是否與橫向項有關)，$V_{10}$ 是 $g_{ds}$ 首次降到零汲壓值一成的汲壓。五個長度配兩個閘壓，$V_{SB}$ 從 0 升至 2 V，式（453）原端點有兩組 $V_{10}$ 上升。$\eta=1$ 全部下降，256 格為 −233.72 至 −66.08 mV，與 128 格相差不到 0.4 mV。示範卡十組全上升，幅度 +47.93 至 +102.12 mV。
- **電流與其他偏導。** C 在 $\eta=1$ 時 $I_D=3.393$ mA、$g_m=2.933$ mS、$g_{mb}=600.37$ μS，示範卡分別為 3.878 mA、3.227 mS、317.95 μS。改在 $V_{DS}=0.412$ V，原端點與 $\eta=1$ 的 $g_{ds}$ 為 3843.82、3842.85 μS，接近示範卡 3844.82 μS。相同尺寸與反偏、$V_{GS}=1$ V 時，耦合卻讓零偏電導變為原端點的 1.46 倍，$V_{DS}=1.81$ V 的電流變為 1.80 倍。額外耦合也影響弱反轉。
- **下一步。** 保留 `local_slope`、D-Avg、$\rho_D=1$、既有 DIBL 和 $F=1$。待二維 MOSFET 資料可用，先看 C 最後 10–20 nm 的橫向電子電流密度隨深度的分布。用不同深度上限積分電流與超額電子面密度，同時比對電子準費米電位、$\psi$ 和 $f$。若表面電荷減少時，電流已往接面深處流，就應先區分閘下通道和收集區，再決定端點放在哪裡。若仍集中於表面，優先核對高場擴散與速度定律。兩者都要用 A、B 和反偏掃描交叉檢查。

## 重跑與驗證

在倉庫根目錄執行 `OPENBLAS_NUM_THREADS=1 python3 -B -W error -m unittest tests.test_bsim3_junction -v`。[9 項測試](../tests/test_bsim3_junction.py)涵蓋內建場熱平衡、獨立積分的零偏電導、逐格定電流、端點通量、電荷守恆、反向和共模、極小汲壓、網格與輸入檢查。用 0.1 mV 步長五點差分核對兩種 AD，電流與電荷偏導相對容差 $2\times10^{-6}$，另加 $10^{-10}$ S 和 $2\times10^{-20}$ F 絕對容差。

A、B、C 的兩組主對照由 512 加密到 1024 格，$g_{ds}$ 最大絕對變動低於 0.064 μS。C 的 $\eta=1$ 從 161.086 變到 161.071 μS。另以 140 個固定點加 128 個 Sobol 點，各跑四種邊界共 1072 次，128 格均在 8 次殘差檢查內收斂，樣本內未見負 $g_{ds}$。這些檢查只涵蓋本例電壓和尺寸，完整電路、暫態及二維元件尚未驗證。

<details>
<summary>重算主表、曲線與掃描（依序在同一個 Python 程序執行）</summary>

使用 Python 3.11 以上、NumPy、SciPy 和 libngspice。從根目錄以 `OPENBLAS_NUM_THREADS=1 python3 -B -W error` 啟動。第一段在獨立的 Python 程序中使用[既有讀取器](../examples/bsim3_compare/reference.py)，呼叫 `_worker` 後該程序不要再載入其他示範卡。列印順序為 $\eta,V_{\rm bi}$、格數、電流 (μA)、三個偏導 (μS)、$\psi_d$、固定 $K$ 的電位與電流響應、兩種電荷偏導 (fF)、$h_d,j$、兩段長度 (nm) 和式（460）右側減去 $\psi_d$ (V)。

```python
import os
from contextlib import chdir
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from tests.test_bsim3_separated import variables, gradient
from examples.bsim3_compare import reference as ref, junction as m, separated as sep

pairs = list(product((.55, 1., 1.8, 2.8, 4.7), (3., 3.25), (0., 2.)))
scans = [ref.Sweep(f"c{i}",l*1e-6,"vd",g,-b)
         for i,(l,g,b) in enumerate(pairs)]
vectors = ref.VECTORS+("gmbs",)
data = {}
with TemporaryDirectory() as tmp, chdir(tmp), patch.dict(
        os.environ, HOME=tmp, SPICE_SCRIPTS=tmp):
    Path("spinit").write_text("* isolated\n",encoding="ascii")
    ref._worker(scans,vectors)
    for s in scans:
        rows = np.loadtxt(s.name+".dat")
        ref.validate(s,rows,vectors)
        data[s.name] = dict(zip(vectors,rows[:,1:].T))

def bias(i,d):
    l,g,b = pairs[i]
    return l*1e-6,variables([g,d,-b,0.])

def tail(r,l,level):
    z = r.h-level
    idx = np.flatnonzero(z>0.)
    if not idx.size or z[-1] > 0.:
        return np.nan
    i=idx[-1]
    root=r.t[i]-z[i]*(r.t[i+1]-r.t[i])/(z[i+1]-z[i])
    return (1-root)*l*1e9


for i,d in [(18,1.81),(18,2.10),(1,1.81),(1,.412)]:
    l,v=bias(i,d)
    print(i,d,'BSIM3',*[1e6*data[f'c{i}'][k][round(1000*d)]
                          for k in ('id','gm','gds','gmbs')])
    chi=m._inputs(*v,l)[0].getDeriv(1)
    def fixed(y):
        return y.getDeriv(1)-chi*y.getDeriv(0)

    for c,bi in [(None,1.),(.25,1.),(1.,1.),(4.,1.),(1.,.95),(1.,1.05)]:
        for n in ([256,512,1024] if c in (None,1.) and bi==1. else [512]):
            r=m.solve(*v,length=l,coupling=c,cells=n,built_in=bi)
            j=float(r.current)/(sep.WIDTH*sep.COX*sep.VSAT)
            w=(1+.5*sep.GAMMA/np.sqrt(r.psi))*sep.UT
            print(c,bi,n,float(r.current)*1e6,gradient(r.current)[:3]*1e6,
                  r.psi[-1],fixed(r.surface[1]),fixed(r.current)*1e6,
                  r.mobile.getDeriv(1)*1e15,(r.charges[0]+r.charges[2]).getDeriv(1)*1e15,
                  r.h[-1],j,tail(r,l,w),tail(r,l,j),sep.UT*np.log(j/r.h[-1]))

for d in (0.,1.81):
    for c in (None,1.):
        r=m.solve(*variables([1.,d,-2.,0.]),length=.55e-6,coupling=c,cells=256)
        print(d,c,float(r.current),r.current.getDeriv(1))
```

第二段求 $V_{10}$ 並產生圖中數列。左圖用固定 $K$ 的一階擾動方向，中央差分步長 0.1 mV。右圖計算 81 點，使用 256 格。

```python
from scipy.optimize import brentq
for c,n in ((None,128),(1.,128),(1.,256),('BSIM3',0)):
    roots=[]
    for i in range(len(pairs)):
        if c=='BSIM3':
            y=data[f'c{i}']['gds']
            k=np.flatnonzero(y<=.1*y[0])[0]
            root=(k-1+(y[k-1]-.1*y[0])/(y[k-1]-y[k]))/1000
        else:
            def slope(d):
                l,v=bias(i,d)
                return m.solve(*v,length=l,coupling=c,cells=n).current.getDeriv(1)
            y0=.1*slope(0.)
            grid=np.linspace(0.,3.3,34)
            k=next(j for j in range(1,len(grid)) if slope(grid[j])<=y0)
            root=brentq(lambda d:slope(d)-y0,grid[k-1],grid[k],xtol=1e-6)
        roots.append(root)
    print(c,np.round(1000*np.diff(np.reshape(roots,(-1,2)),axis=1).ravel(),2))

l,v=bias(1,1.81)
chi=m._inputs(*v,l)[0].getDeriv(1)
distance=np.linspace(0,120,1201)
drains=np.linspace(.65,2.25,81)
curves={}
for c in (None,1.):
    def sol(d):
        return m.solve(3.-chi*d,1.81+d,-2.,0.,length=l,coupling=c,cells=512)
    r=sol(0.)
    s=(sol(.0001).psi-sol(-.0001).psi)/.0002
    def interp(a):
        return np.interp(distance,(1-r.t[::-1])*l*1e9,a[::-1])
    j=float(r.current)/(sep.WIDTH*sep.COX*sep.VSAT)
    gs=[]
    for vd in drains:
        _,z=bias(1,vd)
        gs.append(m.solve(*z,length=l,coupling=c,cells=256).current.getDeriv(1)*1e6)
    curves[c]=interp(s),interp(r.h),j,gs
bsim=data['c1']['gds']*1e6
```

最後一段依序列出邊界設定、點數、迭代計數與各項最大值、最小電導 (μS) 和負電導點數。

```python
from scipy.stats import qmc
cases = list(product((.55,1.,1.8,2.8,4.7),(3.,3.25),(0.,2.),(0.,.05,.412,1.,1.81,2.10,3.30)))
cases += [( .5*10**l,3.3*g,3.3*b,3.3*d)
          for l,g,b,d in qmc.Sobol(4,scramble=True,seed=450).random_base2(7)]

for c in (None,.25,1.,4.):
    results = []
    for l,g,b,d in cases:
        r=m.solve(*variables([g,d,-b,0.]),length=l*1e-6,coupling=c)
        a=np.array([gradient(q) for q in r.charges])
        assert np.all(np.isfinite(a)) and np.min(r.h)>0.
        results.append([r.iterations,r.current.getDeriv(1)*1e6, np.max(abs(a.sum(0))),
                        np.max(abs(a.sum(1))),abs(gradient(r.current).sum())])
    y=np.array(results)
    print(c,len(y),y.max(0),y[:,1].min(),sum(y[:,1]<0.))
```

</details>
