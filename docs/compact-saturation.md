# MOSFET 飽和交界的連續輸運試算

**Researching · 2026-12-26 · `compact-ml`**　[SDR-0003](decisions/scientific/SDR-0003-variation.md#飽和交界與電路求解)確認研究方向。以下式號沿用推導筆記。本文的「分離輸運」和「平滑對照」分別對應本次方案 C 和 B，與[第五冊的模型代號](bsim3-body.md)分開。兩式只做直流試算，尚未納入元件程式。

後續的[垂直摻雜與通道電荷](compact-vertical.md)接續式（371–392），比較割線與局部耗盡斜率，並檢查基板反偏如何改變轉折與 $g_{mb}$。

[分離輸運與 Ward–Dutton 四端電荷](compact-ward-dutton.md)接續式（393–403）。後續的獨立算例在輸出倍率 $F=1$ 下驗證四端偏導、準靜態電荷與直流負載線。下文保留先前只做直流試算時的研究紀錄。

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

## 高場擴散與輸出修正的分離檢查

**Researching · 2026-12-26**　以 `64c2825` 的分離輸運參數和兩組保留曲線為基準。固定端點靜電、遷移率與 $v_{\rm sat}$。先單獨改變高場擴散，再開關輸出倍率 $F=I_D/I_0$。兩組曲線沿用原先的偏壓範圍和誤差定義，沒有新增量測。

### 只改高場擴散

用 $\rho_D=1,1/2,1/4$ 試探擴散係數的高場極限。$\rho_D$ 是本次的無因次控制量，與上文幾何因子 $\rho$ 無關。

$$
\frac{\mathcal D(E)}{\mathcal D_0}
=\rho_D+\frac{1-\rho_D}{\sqrt{1+e^2}},\qquad
j=\frac{[h+(1-\rho_D)b]e}{\sqrt{1+e^2}}+\rho_D b e .
\tag{359}
$$

三組的低場斜率相同，且 $\partial j/\partial e\ge\rho_D b>0$。$\rho_D=1$ 回到式（351）。在式（353–356）令 $\tilde h_i=h_i+(1-\rho_D)b$、$\tilde b=\rho_D b$，保持 $\nu U_c$ 與外層 $V_Q$ 的原定義。微分須帶入 $d\tilde h_i=dh_i+(1-\rho_D)\,db$ 和 $d\tilde b=\rho_D\,db$。這是靈敏度試算，尚無依據指定實際材料的 $\rho_D$。

以下只改 $\rho_D$，輸出倍率沿用上文分離輸運參數。電導單位為 μS。長通道取 $L=4.7$ μm、$V_{GS}=3.25$ V、$V_{SB}=0$，兩個電導欄都在 $V_{DS}=1.81$ V 評估。$g_0=dI_0/dV_{DS}$ 即關閉倍率時的斜率。BSIM3 在此為 **19.66 μS**。

| $\rho_D$ | 長通道 $g_0$ | 長通道 $g_{ds}$ | 108 條高汲壓 $g_{ds}$ 誤差中位數 | 72 條高汲壓 $g_{ds}$ 誤差中位數 |
|---:|---:|---:|---:|---:|
| 1 | 92.50 | 100.07 | 20.56% | 22.92% |
| 1/2 | 84.10 | 91.59 | 20.86% | 23.54% |
| 1/4 | 77.88 | 85.32 | 20.93% | 23.97% |

降低高場擴散只改善部分曲線。完全關閉倍率時，$\rho_D=1$ 的兩組高汲壓誤差中位數升至 98.43% 和 99.70%。保留輸出修正作研究對照。

### 為何調倍率有極限

撇號表示固定 $V_{GS},V_{SB}$ 對 $V_{DS}$ 微分。由 $F=1+kB_o/(1+2U_cB_o)$ 得

$$
g_{ds}=F g_0+I_0 F',\qquad
F'=\frac{k' B_o}{1+2U_cB_o}
 +\frac{k(B_o'-2B_o^2 U_c')}{(1+2U_cB_o)^2}.
\tag{360}
$$

長通道檢查點的 $k'/k=0.61655$、$V_Q'/V_Q=-0.03632$、$U_c'/U_c=-0.01298$，單位均為 $\mathrm V^{-1}$。所以對任意非負的 $a,\eta_0,\eta_1$，都有 $B_o'\ge0$、$F'\ge0$。在此 $I_0,g_0>0$，故 **$g_{ds}\ge g_0$**。即使重新擬合這三個係數，也無法把表中三組核心斜率壓到 19.66 μS。

對 $k,B_o>0$，$B_o'/B_o$ 為 $0$ 和 $-V_Q'/V_Q$ 的加權平均。令 $t=2U_cB_o$，可得更一般的檢查式

$$
\frac{F'}{F-1}
=\frac{k'}k+\frac{B_o'/B_o-t\,U_c'/U_c}{1+t}
\ge\frac{k'}k-\max\left(0,\frac{V_Q'}{V_Q},\frac{U_c'}{U_c}\right).
\tag{361}
$$

兩組高汲壓樣點的右側最小值分別約 0.304、0.310 $\mathrm V^{-1}$。此判據只限制當前倍率形式與固定核心，不能推廣到其他偏壓或其他電流模型。

### 校準範圍與數值核對

另以 $L=0.5,5$ μm、$V_{GS}=1.2,2,3.3$ V、$V_{SB}=0$ 的六條輸出曲線，單獨重估 $a,\eta_0,\eta_1$。各曲線殘差除以同區間 BSIM3 電導的 RMS 再合併，用有界最小平方法，從分離輸運參數起算。三個下限皆為 0，上限依序為 $0.5\,\mu\mathrm m/\mathrm V$、0.1、2。取 $V_{\rm start}<V_{DS}<3.3$ V，當 $V_{\rm start}$ 依序為 0、1.7、1.8、1.9 V，$\rho_D=1$ 的長通道檢查點依序得到 92.50、96.67、97.99、99.36 μS。這組重估只用來檢查起點敏感度，未套用到上表。

按上文的 2,450 點與差分步長逐一檢查三組 $\rho_D$。零偏壓電流皆為零，源汲互換電流反號誤差低於 $2\times10^{-16}$ A。三種電導與中央差分最大絕對差低於 $1.7\times10^{-11}$ S，二階對角項核對差低於 $2.8\times10^{-7}$ S/V，混合偏導交換順序的差低於 $3.2\times10^{-11}$ S/V。用 160 點 Gauss–Legendre 獨立核對式（355）的積分及偏導，以各量在全部檢查點的峰值正規化，電流和三種電導的最大差低於 $9\times10^{-9}$。以上屬記憶體試算，未變更正式模型。

## 汲端電荷與速度飽和能否解釋轉折

**Researching · 2026-12-26**　基準 `6043c19`。沿用式（351）和上表分離輸運參數，先令輸出倍率 $F=1$。以下稱 $dI_0/dV_{DS}$ 為核心電導 $g_0$。BSIM3 預設指完整示範卡，兩種模型的內部電荷與電流分項無須一一對應。

### 汲端還有多少電荷能改變電流

沿用 [body.py 的端點方程](../examples/bsim3_compare/body.py)，令 $K$ 為兩端共用的閘極方程右側。固定 $V_{GS},V_{SB}$，撇號仍對 $V_{DS}$ 微分。由 $K=\psi_i+\gamma\sqrt{\psi_i}+h_i$ 和 $h_i=nU_T\exp[(\psi_i-\psi_r-V_{iB})/U_T]$ 得

$$
n_i=1+\frac{\gamma}{2\sqrt{\psi_i}},\qquad
h_i'=\frac{h_i(K'-n_i V_{iB}')}{h_i+n_i U_T},
\quad V_{SB}'=0,\quad V_{DB}'=1 .
\tag{362}
$$

$K'$ 包含閘極方程的 DIBL 修正。$n_i$ 是局部微分斜率，式（351）的 $\nu$ 是兩端割線斜率。汲端反轉很弱時，$h_d'$ 隨 $h_d$ 趨零。若 $h_d$ 仍遠大於 $n_dU_T$，提高汲壓仍會明顯減少汲端電子。

令 $\mathcal I_j,\mathcal I_b$ 為式（355）固定積分上下限時對 $j,b$ 的偏導。把式（356）拆成四項，依序追蹤源端、汲端、割線斜率和平均遷移率。此處 $v_{\rm sat}$ 與偏壓無關。

$$
g_0=\frac{W C_{\rm ox}v_{\rm sat}}{\nu U_c-\mathcal I_j}
\left[p_s h_s'-p_d h_d'
      +(U_T\mathcal I_b-jU_c)\nu'-j\nu U_c'\right].
\tag{363}
$$

只看汲端直接項 $g_d$。在相同端點與遷移率下，取漂移速度線性響應的極限 $v_{\rm sat}\to\infty$，得到 $g_{d,\rm lin}$。有限速度下有

$$
M=\frac{W C_{\rm ox}\mu_{\rm eff}}{\nu L},\qquad
g_{d,\rm lin}=-M(h_d+b)h_d',\qquad
g_d=g_{d,\rm lin}
\frac{p_d}{h_d+b}\frac{\nu U_c}{\nu U_c-\mathcal I_j}.
\tag{364}
$$

前一個因子描述汲端局部高場，後一個來自全通道共用同一電流的限制。由式（353–354），正向時兩個因子都在 $(0,1]$。它們只縮小汲端直接項，不能直接乘到整個 $g_0$ 上。

取 $L=4.7$ μm、$V_{GS}=3.25$ V、$V_{SB}=0$。表中 $h_d$ 用 V，速度比取 $e_d=j/p_d$ 再算 $e_d/\sqrt{1+e_d^2}$，電導用 μS。源端項絕對值小於 $10^{-8}$ μS。

| $V_{DS}$（V） | $h_d$ | $v_{\rm dr,d}/v_{\rm sat}$ | $g_{d,\rm lin}$ | $g_d$ | $\nu'$ 項 | $U_c'$ 項 | $g_0$ | BSIM3 $g_{ds}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.50 | 0.5437 | 0.364 | 266.69 | 243.76 | 23.93 | 30.21 | 297.89 | 74.37 |
| 1.81 | 0.2035 | 0.844 | 100.56 | 57.92 | 20.23 | 14.35 | 92.50 | 19.66 |
| 2.00 | 0.0334 | 0.986 | 16.73 | 9.17 | 11.50 | 2.63 | 23.30 | 13.25 |
| 2.10 | 0.0019 | 0.990 | 0.99 | 0.90 | 1.31 | 0.16 | 2.37 | 11.52 |

在 1.81 V，$h_d'=-1.034$，式（364）的兩個因子為 0.5995、0.9608。局部漂移已接近限速，汲端電荷對汲壓仍敏感。另外兩項合計 34.58 μS，已高於 BSIM3 的總電導。這是同一工作點的鏈式法則分解。實際改動端點電荷會連帶改變 $\nu$、$\mu_{\rm eff}$ 和電流。到了 2.10 V，核心斜率已低於完整示範卡，仍要保留輸出修正的研究。

零汲壓也能單獨檢查。此時 $j=0$、$p_s=p_d=h_s+b$、$n_s=n_d=\nu$。由式（362–363）消去 $K'$ 得 $g_0(0)=W C_{\rm ox}\mu_{\rm eff} h_s/L$，與 $v_{\rm sat}$ 無關。這條長通道曲線的起始電導為 1,121.05 μS，示範卡為 1,286.53 μS。調整常數飽和速度無法改變這個低場差距。

### 以相同判準追蹤基板反偏

各條曲線用自己的零汲壓電導正規化。以 $V_x$ 表示電導第一次降到初始值的 $x\%$ 所對應的汲壓。取 $g=g_0$ 或相應的完整 $g_{ds}$。這個可觀察量與 BSIM3 內部的 `vdsat` 定義不同。

$$
g(V_x)=\frac{x}{100}g(0),\qquad
\Delta V_x=V_x(V_{SB}=2\,\mathrm V)-V_x(V_{SB}=0).
\tag{365}
$$

![左圖為長通道電導相對零汲壓值，右圖為五個長度的轉折位移。BSIM3 往高汲壓移，分離輸運核心往低汲壓移。](figures/compact-saturation.png)

固定 $L=4.7$ μm、$V_{GS}=3.25$ V。藍色為 BSIM3 示範卡，橘色為分離輸運核心，綠色只將示範卡的 `KETA` 改為 0。

| 條件 | $V_{10}$ 於 $V_{SB}=0$（V） | $V_{10}$ 於 $V_{SB}=2$ V（V） | $\Delta V_{10}$（mV） |
|---|---:|---:|---:|
| BSIM3 示範卡 | 1.396 | 1.498 | +102.1 |
| BSIM3，僅 `KETA=0` | 1.396 | 1.376 | −20.3 |
| 分離輸運核心 | 1.780 | 1.540 | −240.9 |
| 分離輸運，恢復原輸出倍率 | 1.792 | 1.550 | −241.8 |

用上文 [ngspice 掃描方法](../examples/bsim3_compare/reference.py)，對 $L=0.55,1,1.8,2.8,4.7$ μm 和 $V_{GS}=3,3.25$ V 共十組各掃兩個反偏。檢查 1 mV 取樣的電流斜率後，用 10 mV 網格在交點兩側線性內插。十組 $\Delta V_{10}$ 在示範卡為 +47.9 至 +102.1 mV，核心為 −250.1 至 −54.2 mV。將判準改為 5% 或 20%，或恢復原輸出倍率，十組方向仍相反。

查 [b3set.c](../參考用/other/BSIM3v330/b3set.c) 與 [b3ld.c](../參考用/other/BSIM3v330/b3ld.c)。示範卡在此偏壓範圍適用 $R_{ds}=0$、$\Lambda_{\rm BSIM}=1$ 的分支。以 $A_*$ 表示套用 `KETA` 前的體電荷因子。整理其飽和電壓可得

$$
A_{\rm bulk}=\frac{A_*}{1+\mathrm{KETA}\,V_{BS,\rm eff}},\qquad
\frac{1}{V_{DS,\rm sat}}=
\frac{A_{\rm bulk}}{V_{GS,\rm eff}^{\rm ov}+2U_T}
+\frac{1}{E_{\rm sat}L_{\rm eff}} .
\tag{366}
$$

$V_{GS,\rm eff}^{\rm ov}$ 指 `Vgsteff`。反偏時 $V_{BS,\rm eff}<0$，預設 `KETA` 為 $-0.047$ V$^{-1}$。這一項降低 $A_{\rm bulk}$，有助於抵消臨界電壓升高造成的有效過驅電壓下降。長通道例在 $V_{DS}=1.81$ V 將反偏由 0 增至 2 V，`vth` 從 0.746 升至 1.229 V，`vdsat` 卻從 1.500 升至 1.612 V。只令 `KETA=0`，`vth` 不變，反偏時的 `vdsat` 降到 1.481 V，十組中有九組 $\Delta V_{10}$ 轉負。

另在記憶體的卡片末行加上 `+ pclm=1e-9 pdiblc1=0 pdiblc2=0 pscbe2=1e-20` 來削弱輸出修正，保留臨界電壓的 DIBL。長通道例 $\Delta V_{10}$ 仍為 +101.7 mV，再單獨令 `KETA=0` 得 −19.1 mV。這組對照可定位示範卡的敏感項。即使 `KETA=0`，仍有約 221 mV 位移差，且 $V_{SB}=0$ 的轉折沒有改善。下一步宜從耗盡電荷沿通道的變化檢查 $\nu$ 的割線近似，尚無依據直接移植 `KETA`。

<details>
<summary>重跑 BSIM3 的十組反偏對照</summary>

從倉庫根目錄在獨立 Python 3.11 以上程序執行，需有 libngspice。每列依序為示範卡與只改 `KETA=0` 的位移（mV），順序依 `pairs`。卡片只在這次呼叫中調整。

```python
import os
from contextlib import chdir
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from examples.bsim3_compare import reference as ref

pairs = list(product((.55, 1., 1.8, 2.8, 4.7), (3., 3.25)))
scans = [ref.Sweep(f"c{i}_{k}_{b}", L*1e-6, "vd", G, -b)
         for i, (L, G) in enumerate(pairs) for k in (0, 1) for b in (0, 2)]
original = ref.deck

def control(s):
    lines = original(s)
    if s.name.split("_")[1] == "1":
        lines.insert(-3, "+ keta=0")
    return lines

v10 = []
with TemporaryDirectory() as tmp, chdir(tmp), patch.dict(
        os.environ, HOME=tmp, SPICE_SCRIPTS=tmp), patch.object(ref, "deck", control):
    Path("spinit").write_text("* isolated\n", encoding="ascii")
    ref._worker(scans, ("vg", "vd", "vb", "id", "gds"))
    for s in scans:
        _, vg, vd, vb, ids, g = np.loadtxt(s.name+".dat").T
        for got, want in ((vg, s.fixed), (vd, ref.GRID), (vb, s.vb)):
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)
        ref.check_slope(ids, g, s.name)
        z = g[::10]/g[0] - .1
        i = np.flatnonzero(z <= 0)[0]
        v10.append(.01*(i-1+z[i-1]/(z[i-1]-z[i])))

v = np.array(v10).reshape(len(pairs), 2, 2)
shift = 1000*(v[:, :, 1]-v[:, :, 0])
print(shift.round(2))
assert (shift[:, 0] > 0).all() and (shift[:, 1] < 0).sum() == 9
```

</details>

### 只調飽和速度的限制

回到長通道 1.81 V、零反偏的檢查點。先關閉輸出倍率，在原 $v_{\rm sat}$ 的 0.05 至 1 倍之間用 Brent 法各求一次根。對照短通道取 $L=0.55$ μm、$V_{GS}=3$ V、$V_{SB}=2$ V，汲壓同為 1.81 V。

| 條件 | $v_{\rm sat}$（m/s） | 長通道電流（μA） | 長通道電導（μS） | 短通道電流（μA） |
|---|---:|---:|---:|---:|
| BSIM3 示範卡 | 80,000 | 976.61 | 19.66 | 3,877.53 |
| 分離輸運原值 | 67,543 | 1,151.02 | 92.50 | 3,284.60 |
| 使長通道電流相等 | 18,447 | 976.61 | 36.79 | 1,618.82 |
| 使長通道電導相等 | 8,122 | 721.24 | 19.66 | 880.33 |

**即使放開式（360）的三個非負輸出係數，仍有局部限制。** 固定式（351）、端點靜電與遷移率關係，允許任意正且不隨偏壓變化的 $v_{\rm sat}$。在這個長通道檢查點，若 $I_D$ 至少達到 BSIM3 的 95%，則 $g_{ds}>23.32$ μS。BSIM3 為 19.66 μS。95% 只用來展示電流與斜率的取捨，專案尚未設定驗收門檻。

<details>
<summary>下界推導與獨立求積驗算</summary>

由式（354）有 $I_0=M\mathcal I$。記 $s=\nu'/\nu$、$t=U_c'/U_c$、$\kappa=k'/k$，本點分別為 $-0.018806,-0.012976,0.616546$ V$^{-1}$。$M,s,t,\kappa$ 都不依賴所選的常數 $v_{\rm sat}$。由式（363）得

$$
\frac{g_0}{I_0}
=\frac{p_s h_s'-p_d h_d'+b s\mathcal I_b-(s+t)\mathcal I}
{\mathcal I-j\mathcal I_j}.
\tag{367}
$$

依式（353），$p_b=1/D_p$、$p-jp_j=p/D_p$，所以 $\mathcal I-j\mathcal I_j\ge b\mathcal I_b>0$。因 $h_s'\ge0,h_d'<0,s<0,t<0$，式（367）至少為 $s$。本點 $V_Q'<0$，式（361）給出 $F'\ge\kappa(F-1)$，在 $F=1$ 時同樣成立。因此

$$
g_{ds}\ge (s+\kappa)I_D-\kappa M\mathcal I(j).
\tag{368}
$$

取 $J=0.92$ V 作證明的分界，不改動模型。式（355）給出 $\mathcal I(J)=2.074154$ V$^2$，$M\mathcal I(J)=856.68$ μA。當 $j\ge J$，$\mathcal I(j)\le\mathcal I(J)$。把 $I_D\ge0.95\times976.6122$ μA 代入式（368）得 $g_{ds}>26.38$ μS。

當 $0<j\le J$，令 $H_s=h_s+b$。由式（355），$\mathcal I_b=r_s-r_d+jA$，且 $\Lambda=\operatorname{asinh}(p_s/j)-\operatorname{asinh}(p_d/j)$。用 $r_s-r_d\le p_s\le H_s$、$p_d\ge b$ 和 $j^2\operatorname{asinh}(H_s/j)$ 對 $j>0$ 遞增可得

$$
\mathcal I_b\le H_s+J\operatorname{asinh}(J/b)=P,\qquad
-j\mathcal I_j\le J^2\operatorname{asinh}(H_s/J)=Q.
\tag{369}
$$

此時 $\mathcal I(j)\ge\mathcal I(J)$。將式（367）乘以 $M\mathcal I$，先對分子取正的下界，再對分母的倍率取上界，得到

$$
g_{ds}\ge g_0\ge M\,
\frac{b(-h_d'+sP)-(s+t)\mathcal I(J)}
{1+Q/\mathcal I(J)}>23.32\ \mu\mathrm S.
\tag{370}
$$

下列 Python 片段以式（353）直接求積，獨立核對式（355）的分界面積與兩個電導下界。電壓用 V，電流用 μA，電導用 μS，$M$ 用 μA/V$^2$。

```python
from math import hypot, asinh
from scipy.integrate import quad
from scipy.optimize import brentq

hs, hd, b, hd1 = 2.363912712, 0.203519489, 0.031992259, -1.033797438
M, s, t, kappa = 413.028043, -0.018805569, -0.012975743, 0.616546487
J, H = 0.92, hs + b

def p(h):
    return brentq(lambda x: x-b-h*x/hypot(x, J), b, h+b)

area = quad(p, hd, hs, epsabs=1e-12, epsrel=1e-12)[0]
P = H + J*asinh(J/b)
Q = J**2*asinh(H/J)
lo = M*(b*(-hd1+s*P)-(s+t)*area)/(1+Q/area)
hi = (s+kappa)*0.95*976.612235-kappa*M*area
print(area, M*area, lo, hi)
assert min(lo, hi) > 23.32 > 19.67
```

</details>

### 求根與偏導檢查

重跑[零偏壓、換向與曲率](#零偏壓換向與曲率)的 2,450 點，飽和速度各用原值的 1、0.2731093749、0.1202532694 倍。最低速度試算暴露一個問題。若從式（354）的電流上界起算，只有 Newton 步超出括區才二分，8 個點在 64 次內仍未達殘差要求。它們都在 $V_{DS}=0.5$ V、$L=0.5$ 或 0.6 μm，Newton 步在區間內來回跳動。

記憶體試算另加一條保護。每步先按殘差符號縮小括區，若本次 $|R|$ 大於上一次的一半，或下一個 Newton 點超出括區，下一步取中點。用 $|R|\le4\times10^{-14}\max(|\mathcal I|,|\nu U_c j|,10^{-40}\,\mathrm V^2)$ 停止。三組原偏壓網格最多各需 5、8、12 次殘差評估。偏導仍取式（356），無須微分選步分支。

- 三組零汲壓電流皆為零，$g_0(0)=W C_{\rm ox}\mu_{\rm eff} h_s/L$ 的絕對差低於 $4\times10^{-18}$ S。源汲互換後，電流和偏導的反號誤差分別低於 $2\times10^{-16}$ A 和 $2\times10^{-16}$ S。
- 以 $10^{-5}$ V 中央差分核對 $g_m,g_{ds},g_{mb}$，三組最大絕對差低於 $2.6\times10^{-11}$ S。另在上述 20 條偏壓曲線恢復原輸出倍率，$g_{ds}$ 與同一步長差分的最大差低於 $8.2\times10^{-12}$ S。
- 以上只驗證直流試算。尚未選定新的基板效應或速度參數，未修改正式模型、共用數學核心或電路介面。完整端點自動微分與電路收斂仍待驗證。

## 可重跑的局部自動微分檢查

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
