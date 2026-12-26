# MOSFET 飽和交界的連續輸運試算

**Researching · 2026-12-26 · `compact-ml`**　[SDR-0003](decisions/scientific/SDR-0003-variation.md#飽和交界與電路求解)確認研究方向。以下式號沿用推導筆記。本文的「分離輸運」和「平滑對照」分別對應本次方案 C 和 B，與[第五冊的模型代號](bsim3-body.md)分開。兩式只做直流試算，尚未納入元件程式。

## 為何保留舊式作參考

令 $h=-Q_{\rm inv}/C_{\rm ox}\ge 0$，$\nu=1+\gamma/(\sqrt{\psi_s}+\sqrt{\psi_d})$ 為通道兩端的割線斜率因子，$b=\nu U_T>0$，$H=h+b$。以 $j=I_0/(W C_{\rm ox}v_{\rm sat})$ 表示有符號的核心電流。$h,b,H,j$ 的單位都是 V。$I_0$ 尚未乘上輸出電阻修正。先考慮 $V_{DS}\ge 0$。

式（344）將輸運積分的下限設為 $\max(H_d,j)$，被積函數為 $\sqrt{H^2-j^2}$。固定 $j>0$，令 $\Delta=H_d-j$。交界附近被截去的下限項為

$$
\int_j^{\max(H_d,j)}\sqrt{H^2-j^2}\,dH
=\frac{2\sqrt{2j}}{3}\max(\Delta,0)^{3/2}
+O(\max(\Delta,0)^{5/2}).
\tag{349}
$$

一階導數趨零，正側二階導數發散。直接微分原始函數裡的平方根與反雙曲餘弦，還會在 $H=j$ 遇到無限大的中間導數。分段取極限和隱函數微分能處理一階導數，仍保留曲率問題。直接平滑積分下限還可能使零偏壓下的上下限不同。

## 分開漂移與擴散

取正向表面電位梯度 $E=d\psi/dx$，以 $\nu$ 近似局部耗盡斜率，故 $dh/dx=-\nu E$。定義 $E_c=v_{\rm sat}/\mu_{\rm eff}$（V/m）、$e=E/E_c$ 及 $U_c=E_c L$（V）。每個偏壓點沿通道採用同一平均遷移率。

舊式讓漂移與擴散共用高場退化倍率。此次讓漂移速度遵循 $v_{\rm dr}=v_{\rm sat}e/\sqrt{1+e^2}$，暫時把擴散係數固定為低場值 $\mathcal D_0=\mu_{\rm eff} U_T$，得到

$$
\frac{I_0}{W C_{\rm ox}}=h v_{\rm dr}-\mathcal D_0\frac{dh}{dx},
\qquad
j=\frac{h e}{\sqrt{1+e^2}}+b e.
\tag{351}
$$

這項高場擴散假設尚缺製程量測或能量輸運模型支持。只有漂移速度受 $v_{\rm sat}$ 限制。對固定 $h,b$，有

$$
\frac{\partial j}{\partial e}=\frac{h}{(1+e^2)^{3/2}}+b\ge b>0 .
\tag{352}
$$

同一有符號電流對應唯一有限電場。低場極限為 $j=(h+b)e+O(e^3)$。當 $h\to0$ 時 $e\to j/b$，避免在 $H=j$ 切換分支。極高場下的擴散電流仍可能過大。分析限 $T>0$、正表面電位、有限偏壓及正的 $L,\mu_{\rm eff},v_{\rm sat}$。

## 用同一電流描述整條通道

取 $p=j/e$（V），零場時延拓為 $p=h+b$。不直接計算零除零。令 $r=\sqrt{p^2+j^2}$，則

$$
p=b+h\frac{p}{r},\qquad
b\le p\le h+b,\qquad
D_p=1-\frac{h j^2}{r^3}\ge\frac{b}{p}>0 .
\tag{353}
$$

最後一個不等式在解上使用 $h/r=1-b/p$。由 $dh/dx=-\nu E_c j/p$ 得到核心電流殘差

$$
R(j)=\int_{h_d}^{h_s}p(h,j,b)\,dh-\nu U_c j=0 .
\tag{354}
$$

在固定端點狀態下 $p_j=-hpj/(r^3D_p)$。正向 $j\ge0$ 時 $R_j\le-\nu U_c<0$，且 $R(0)\ge0$。利用 $p\le h+b$ 得到根的上界 $(h_s-h_d)[(h_s+h_d)/2+b]/(\nu U_c)$。源汲互換後積分反向，$p$ 對 $j$ 為偶函數，故電流反號。$h_s=h_d$ 時唯一解為零。只要外層端點和參數平滑，正根條件與隱函數定理可保證此核心在交界有連續的一、二階導數。這不保證浮點實作或整體電路收斂。

### 省去沿通道的數值積分

以 $h=(p-b)r/p$ 換元，$p_i$ 為式（353）在端點 $i$ 的解，$r_i=\sqrt{p_i^2+j^2}$。令 $\Lambda=\ln[(p_s+r_s)/(p_d+r_d)]$、$A=\operatorname{asinh}(j/p_d)-\operatorname{asinh}(j/p_s)$。積分可寫成

$$
\mathcal I=\frac{p_s r_s-p_d r_d-j^2\Lambda}{2}+bjA,
\qquad
R_j=bA-j\Lambda-\nu U_c .
\tag{355}
$$

兩個端點和電流仍需純量求根。端點從 $h+b$ 起算。電流用上下界保護 Newton 步。對任一端點偏壓取微分可得

$$
dj=\frac{p_s\,dh_s-p_d\,dh_d+(r_s-r_d+jA)\,db-j\,d(\nu U_c)}
{\nu U_c+j\Lambda-bA}.
\tag{356}
$$

以下 $\Delta$ 表示源端值減汲端值。小偏壓時沿用 [body.channel](../examples/bsim3_compare/body.py) 的對數平均取得 $\Delta h$。用兩端式（353）相減並有理化 $p/r$ 的差，得到

$$
\Delta p=\frac{\Delta h\,(p_s/r_s+p_d/r_d)/2}
{1-\dfrac{(h_s+h_d)(p_s+p_d)j^2}{2r_s r_d(p_s r_d+p_d r_s)}} .
$$

取 $\Delta r=\Delta p(p_s+p_d)/(r_s+r_d)$，用 $\operatorname{log1p}[(\Delta p+\Delta r)/(p_d+r_d)]$ 及 $\operatorname{asinh}[j\Delta r/(p_sp_d)]$ 算 $\Lambda,A$。乘積差可改寫成 $r_s\Delta p+p_d\Delta r$。

### 高場區的連續權重

由漂移速度的對數斜率定義 $w_H=1-d\ln|v_{\rm dr}|/d\ln|E|$，零場取極限。它表示局部速度對電場的敏感度降低了多少。

$$
w_H=\frac{e^2}{1+e^2}=\frac{j^2}{p^2+j^2},\qquad
\frac{L_H}{L}=\frac{\int_{h_d}^{h_s} w_Hp\,dh}{\int_{h_d}^{h_s}p\,dh}.
\tag{357}
$$

零偏壓直接取 $L_H=0$。用下列分離輸運參數，$L=4.7$ μm、$V_{GS}=3.25$ V、$V_{SB}=0$，$V_{DS}$ 依序為 1.5、1.81、2.5 V 時，式（357）給出 $L_H/L$ 約 2.30%、3.66%、4.13%。$L_H$ 是加權長度，尚未證實可當作 CLM 的通道縮短量。試算沒有把它代入 $L-L_H$，也沒有再加一個 CLM 倍率。

## 平滑對照

針對舊式被積函數的平方 $z=H^2-j^2$ 取平滑正部，寬度由熱電壓尺度和電流決定，沿用式（354）。

$$
p_B=\sqrt{\frac{z+\sqrt{z^2+4b^2j^2}}{2}} .
\tag{358}
$$

$j=0$ 時 $p_B=H$，$h=0$ 時 $p_B=b$。$z<0$ 時用等價的 $p_B^2=2b^2 j^2/(\sqrt{z^2+4b^2j^2}-z)$ 避免消去誤差。這是數學對照。將節點寫成 $(h_s+h_d)/2+(t-1/2)\Delta h$，其中 $0<t<1$。直接用 $h_d+t\Delta h$ 配合獨立估計的 $\Delta h$，在 $V_{DS}=10^{-7}$ V 的差分檢查中曾因捨入使根落在計算的上界之外。

## 重現條件與限制

試算基準為 `53e368f`。沿用 [BSIM3v3.3.0 示範卡](../examples/bsim3_compare/demo.mod)和 [ngspice 44.2 取樣方法](../examples/bsim3_compare/reference.py)，$W=20\,\mu\mathrm m$，$T=300.15$ K。下列均為記憶體試算，沒有替換既有的直流算例或提交新的掃描資料。

### 固定外層關係

三式各自用 [study.py](../examples/bsim3_compare/study.py) 的六條訓練曲線、相同的掩碼和目標重估九個參數。取 $L_\mu=L/(1\,\mu\mathrm m)$，$w=\sqrt{V_{DS}^2+(0.025\,\mathrm V)^2}-0.025\,\mathrm V$，$k=w^2/(w+0.2\,\mathrm V)$。令 $\rho=\exp[-L_\mu/(2\times0.085292860567)]$，$\Theta=\rho+2\rho^2$。沿用 [body.py](../examples/bsim3_compare/body.py) 的端點方程，$\psi_r=0.90$ V，$\gamma=2(n-1)\sqrt{\psi_r}$。第一個輸入電壓為

$$
V_{GB}-V_R-A_L(1/L_\mu-1)+\Theta(0.3965381452\,\mathrm V+0.0732483490w).
$$

取 [D-Avg](DEVELOPMENT_STATUS.md#平均與局部垂直場的直流試算) 的 $\mu_{\rm eff}=\mu_0/(1+\theta\bar R)$，$\bar R$ 為 $\gamma\sqrt{\psi}+h/2$ 按 $h\,dv$ 的平均，$v$ 是電子準費米電位。令 $y=\sqrt\psi$，以 $[2yh+(2y+\gamma)U_T]\,dy$ 為權重，用三點 Gauss–Legendre 取平均。零偏壓取端點極限。外層保留先前式（326）的試算修正

$$
V_Q=nU_T+\tfrac12\sqrt{h_s^2+h_d^2},\quad
B_o=\frac{a}{L}+\frac{\eta_0+\eta_1\Theta}{V_Q},\qquad
I_D=W C_{\rm ox}v_{\rm sat}j
\left(1+\frac{k B_o}{1+2U_cB_o}\right).
$$

$B_o$ 的單位為 $\mathrm{V}^{-1}$。輸出修正與局部場仍未自洽。$a$ 用 $\mu\mathrm m/\mathrm V$ 表示時，$a/L$ 應用相同長度單位。以下以 SI 為主，$V_R,A_L$ 為 V，$\mu_0$ 為 $\mathrm{m^2/(V\,s)}$，$\theta$ 為 $\mathrm V^{-1}$，$v_{\rm sat}$ 為 m/s，$n,\eta_0,\eta_1$ 無因次。

| 試算 | $V_R$ | $A_L$ | $n$ | $\mu_0$ | $\theta$ | $v_{\rm sat}$ | $a$ | $\eta_0$ | $\eta_1$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 式（344） | 0.8409338964 | 0.0819627337 | 1.3324945104 | 0.0685505220 | 0.7546851129 | 75985.468 | 0 | 0.0079263484 | 0.363770798 |
| 平滑對照 | 0.8406916369 | 0.0820885617 | 1.3327227883 | 0.0671299351 | 0.7243682803 | 72394.787 | 0 | 0.0078483533 | 0.358277422 |
| 分離輸運 | 0.8405846781 | 0.0822180697 | 1.3327610371 | 0.0662325092 | 0.7048746518 | 67543.486 | 0 | 0.0077333977 | 0.353764656 |

三者的 $a$ 都碰到下界。加入長短通道 $V_{GS}=1.2,3.3$ V 的額外輸出斜率後，$a$ 回到非零，但改動這四條斜率的擬合起點仍會改變結果。分離輸運在起點取 $1.7,1.8,1.9$ V（只取大於起點且小於 3.3 V）時，$a$ 依序約為 $0.00317,0.00383,0.00452\,\mu\mathrm m/\mathrm V$，前兩次 $\mu_0$ 接近上限 0.2。尚無法可靠分辨 CLM 和能障修正，保留兩者。

### 端點電性

用下列長度、閘壓及基板反偏的所有組合掃描 $V_{DS}=0$ 至 $3.3$ V。BSIM3 每 1 mV 取樣並檢查斜率，再每 10 mV 比較一次。兩組曲線曾用於研究選式，未參與這次參數擬合。舊式在式（354）取 $p=\sqrt{\max(H^2-j^2,0)}$，以式（344）解析積分。平滑對照用 40 點 Gauss–Legendre。分離輸運用式（355）。

| 條數 | $L$（μm） | $V_{GS}$（V） | $V_{SB}$（V） |
|---|---|---|---|
| 108 | 0.52、0.72、1.1、1.8、2.8、4.7 | 0.65、0.85、1.1、1.75、2.35、3.25 | 0、0.75、1.5 |
| 72 | 0.58、0.82、1.4、2.25、3.1、4.25 | 0.7、1、1.4、1.9、2.65、3.15 | 0.3、1.25 |

每條曲線取 $\mathrm{RMS}(y-y_{\rm BSIM3})/\mathrm{RMS}(y_{\rm BSIM3})$，再跨曲線取中位數。最後兩欄只用 $V_{DS}>1.8$ V。這段可能包含轉折區。

| 組別 | 試算 | $I_D$ | $g_m$ | $g_{mb}$ | $g_{ds}$ | 高汲壓 $g_{ds}$ | 高汲壓 $g_{ds}$ 最差 |
|---|---|---:|---:|---:|---:|---:|---:|
| 108 | 式（344） | 10.05% | 10.93% | 28.97% | 13.48% | 20.10% | 116.14% |
| 108 | 平滑對照 | 10.06% | 10.97% | 28.60% | 13.45% | 19.77% | 149.60% |
| 108 | 分離輸運 | 10.06% | 10.55% | 28.52% | 13.50% | 20.56% | 175.49% |
| 72 | 式（344） | 8.14% | 10.95% | 26.08% | 11.64% | 21.75% | 59.36% |
| 72 | 平滑對照 | 7.87% | 11.19% | 26.09% | 10.93% | 22.12% | 59.33% |
| 72 | 分離輸運 | 7.76% | 11.25% | 26.26% | 10.72% | 22.92% | 59.76% |

換成 120 點積分後，逐條檢查電流和三種電導。以曲線峰值正規化的最大絕對差，分離輸運低於 $10^{-12}$，平滑對照約 $0.39\%$。對照式仍要留意求積誤差。

### 零偏壓、換向與曲率

兩個候選各取 2,450 點。$L$ 取 0.5、0.6、1、1.5、3、4.7、5 μm，$V_{GS}$ 取 0.1、0.6、0.9、1.2、2、3.25、3.3 V，$V_{DS}$ 取 0、$10^{-7}$、0.001、0.05、0.1、0.5、1.8、1.81、2.5、3.3 V，$V_{SB}$ 取 0、0.5、1、2、3.3 V。

- 零偏壓電流為零。互換源汲後，電流反號的最大絕對差低於 $2\times10^{-16}$ A，偏導按端點互換並反號的差低於 $2\times10^{-16}$ S。
- 以 $10^{-5}$ V 中央差分核對 $g_m,g_{ds},g_{mb}$，最大絕對差低於 $1.7\times10^{-11}$ S。另以同一步長差分三個電導，用 $4\times10^{-5}$ V 的電流二階中央差分核對對角項。最大絕對差低於 $3.1\times10^{-7}$ S/V，混合偏導交換順序的差低於 $3.7\times10^{-11}$ S/V。
- $L=4.7$ μm、$V_{GS}=3.25$ V、$V_{SB}=0$ 時，舊式交界在 $V_{DS}\simeq1.846635388$ V。步長從 $10^{-4}$ 縮到 $10^{-8}$ V，舊式左側的 $dg_{ds}/dV_{DS}$ 從約 $-0.02555$ 變成 $-2.544$ S/V。平滑對照兩側趨近 $-0.000530$ S/V，分離輸運兩側趨近 $-0.000515$ S/V。分離輸運在 $1.81$ V 的 $g_{ds}$ 仍為 $100.07$ μS，BSIM3 為 $19.66$ μS。

### 可重跑的局部自動微分檢查

從倉庫根目錄以 Python 執行下段。Dense 與 Sparse 各 120 個局部狀態，涵蓋 $j=0$、$j=\pm H$ 和 $h=0$。檢查式（353）求根後對 $h,b,j$ 的偏導。完整四端自動微分、Newton 電路收斂、電荷守恆及暫態仍待驗證。

```python
from math import hypot, isclose, isfinite
from ADEngine import ADContext, DenseADVar, SparseADVar

for ctx, ad in [(ADContext("dense", 3), DenseADVar),
                (ADContext("sparse"), SparseADVar)]:
    count = 0
    for h in (0., 1e-9, .03, .3, 2.5):
        for b in (.026, .035, .05):
            for scale in (0., 1e-9, .99, 1., 1.01, 3., -1., -3.):
                j = (h+b)*scale
                H, T, J = ctx.Var(h, 0), ctx.Var(b, 1), ctx.Var(j, 2)
                P = H+T
                for _ in range(24):
                    R = ad.sqrt(P*P + J*J)
                    residual = P-T-H*P/R
                    P = P-residual/(1-H*J*J/(R*R*R))
                    if abs(residual.getVal()) < 1e-14*P.getVal():
                        break
                p = P.getVal()
                r = hypot(p, j)
                d = 1-h*j*j/r**3
                assert d > 0 and abs(p-b-h*p/r) < 1e-13*p
                for i, num in enumerate((p/r, 1., -h*p*j/r**3)):
                    actual = P.getDeriv(i)
                    assert isfinite(actual) and isclose(
                        actual, num/d, rel_tol=1e-10, abs_tol=1e-13)
                count += 1
    print(ctx.mode, count)
```
