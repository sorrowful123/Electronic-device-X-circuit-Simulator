# 基板反偏、垂直摻雜與通道電荷

**Researching · 2026-12-26 · `compact-ml`**　接續[分離輸運試算](compact-saturation.md#汲端電荷與速度飽和能否解釋轉折)，以 `499a956` 為基準。研究目標是同時解釋轉折位移和基板跨導。本文只討論 NMOS，$B=V_{SB}$ 表示反偏，$g_{mb}=\partial I_D/\partial V_B=-\partial I_D/\partial B$，其餘端點電壓固定。$V_{10}$ 是輸出電導第一次降至各自零汲壓值 10% 時的 $V_{DS}$。記 $\Delta V_{10}=V_{10}(2\,\mathrm V)-V_{10}(0)$。

**結論**　表面較重、深處較輕的試算剖面減少了 $g_{mb}$ 的偏差，也增大了電流誤差。十組高閘壓對照的 $\Delta V_{10}$ 仍與 BSIM3 示範卡異號。把這個剖面當作研究對照，保留原模型。剖面形狀與實際製程的對應關係尚未確認。

![左圖為平滑受體剖面，中圖為轉折電壓，右圖為基板跨導。非均勻摻雜使基板跨導降低，轉折電壓仍隨反偏下降。](figures/compact-vertical.png)

左圖的橫線從源端耗盡寬度畫到汲端耗盡寬度，取[隔離靜電效應](#何時能把轉折推向高汲壓)的 $h_d=0.1h_s$ 工作點。橫線沿深度軸標示範圍，縱向位置只供排版。中、右圖以 0.25 V 掃描反偏。橘線與紫線皆採局部耗盡斜率。紫線只在零汲壓、反偏 0 與 2 V 兩點匹配綠線的源端電荷。

## 兩種效應如何競爭

先用均勻摻雜、固定臨界表面電位 $\psi_T$ 的近似說明。$q>0$ 是基本電荷，$C_{\rm ox}$ 是單位面積氧化層電容，$\gamma=\sqrt{2q\varepsilon_{\rm si}N_A}/C_{\rm ox}$。

$$
V_{TH}(B)-V_{TH}(0)=\gamma(\sqrt{\psi_T+B}-\sqrt{\psi_T}).
\tag{371}
$$

$$
|Q_B|=\sqrt{2q\varepsilon_{\rm si}N_A\psi},
\tag{372}
$$

$$
C_{\rm dep}=\frac{d|Q_B|}{d\psi}
=\sqrt{\frac{q\varepsilon_{\rm si}N_A}{2\psi}}.
\tag{373}
$$

反偏增加時，源端可用的反轉電荷減少，較小的汲壓就能讓通道電荷降至很低。另一方面，耗盡層變寬後，表面電位每增加 1 V 所需的額外耗盡電荷也變少。沿通道的反轉電荷因而下降得較慢。哪項占優勢要看偏壓和電荷關係。

在[示範卡](../examples/bsim3_compare/demo.mod)的 $R_{ds}=0,\ \Lambda_{\rm BSIM}=1$ 分支，令 $U=V_{\rm gsteff}+2U_T$。由 [b3ld.c](../參考用/other/BSIM3v330/b3ld.c#L827) 可得

$$
\frac1{V_{DS,\rm sat}}=\frac{A_{\rm bulk}}U+\frac1{E_{\rm sat} L_{\rm eff}}.
\tag{374}
$$

$$
V_{DS,\rm sat}\ \longrightarrow\ \frac{U}{A_{\rm bulk}}
\quad (E_{\rm sat} L_{\rm eff}\to\infty).
\tag{375}
$$

在 $L=4.7$ μm、$V_{GS}=3.25$ V、$V_{DS}=1.81$ V，反偏由 0 增至 2 V 時，$U$ 從 2.556 降到 2.073 V（−18.9%），$A_{\rm bulk}$ 從 1.596 降到 1.206（−24.4%），`vdsat` 從 1.500 升至 1.612 V。這是內部飽和電壓。從輸出曲線獨立讀出的 $\Delta V_{10}$ 為 +102.1 mV。在同一長度把 $V_{GS}$ 降到 2 V 則為 −115.0 mV。用 1 mV 汲壓網格及五點電流差分複核，位移在閘壓 2.65 與 2.66 V 分別為 −0.28 和 +1.45 mV。方向取決於工作點。

### 割線與局部斜率

沿用 $h=-Q_{\rm inv}/C_{\rm ox}$、$y=\sqrt{\psi}$。均勻耗盡近似的局部斜率和割線斜率分別為

$$
n(\psi)=-\left.\frac{dh}{d\psi}\right|_K=1+\frac{\gamma}{2\sqrt{\psi}},
\qquad \nu=1+\frac{\gamma}{y_s+y_d}.
\tag{376}
$$

線性漂移極限下令 $\beta=W C_{\rm ox}\mu_{\rm eff}/L$。局部斜率的電流為 $\beta[\int_{\psi_s}^{\psi_d}h\,d\psi+U_T(h_s-h_d)]$。割線近似用梯形面積 $(\psi_d-\psi_s)(h_s+h_d)/2$ 取代積分。代入 $h=K-\psi-\gamma\sqrt{\psi}$，線性項的梯形誤差為零，平方根項給出

$$
I_{\rm local}-I_{\rm secant}
=-\frac{\beta\gamma}{6}(y_d-y_s)^3 .
\tag{377}
$$

兩者端點與遷移率相同，零汲壓電導相同。上述長通道曲線在 D-Avg 下，線性漂移時 $\Delta V_{10}$ 從 −275.1 變成 −253.0 mV，恢復速度飽和後從 −240.9 變成 −222.7 mV。下面一律採用局部斜率。

## 垂直摻雜的靜電約束

令 $z$ 從氧化層界面指向基板深處。固定摻雜剖面 $N_A(z)>0$，採一維耗盡近似，耗盡邊界 $z=w$ 處電場為零。忽略耗盡區內的自由載子和中性區內建電場。$\psi$ 是此耗盡區的電位降。定義 $D=|Q_B|/C_{\rm ox}$，單位為 V。對 Poisson 方程積分兩次得到

$$
D(w)=\frac q{C_{\rm ox}}\int_0^w N_A(z)\,dz,\qquad
\psi(w)=\frac q{\varepsilon_{\rm si}}\int_0^w zN_A(z)\,dz .
\tag{378}
$$

兩個積分對上限微分後都含邊界濃度 $N_A(w)$，相除便消去這一項。令 $\ell=\varepsilon_{\rm si}/C_{\rm ox}$，則

$$
m(\psi)=D'(\psi)=\frac{\ell}{w},\qquad
D''(\psi)=-\frac{\ell\varepsilon_{\rm si}}{q w^3 N_A(w)}<0,\qquad
n(\psi)=1+m(\psi).
\tag{379}
$$

因此 $C_{\rm dep}=\varepsilon_{\rm si}/w$ 仍成立。剖面透過 $w(\psi)$ 改變電容，耗盡電荷與斜率必須來自同一函數。均勻摻雜時回到式（372–373）。

### 何時能把轉折推向高汲壓

先將遷移率固定為常數，關閉汲壓造成的閘極修正、速度飽和與輸出倍率。保留幾何修正與熱擴散。用 $v$ 表示相對源端的電子準費米電位。沿用[端點方程](compact-saturation.md#汲端還有多少電荷能改變電流)，只替換耗盡項。

$$
K=\psi+D(\psi)+h,\qquad
h=h_0\exp\!\left(\frac{\psi-\psi_r-B-v}{U_T}\right),
\qquad \partial_B K=1.
\tag{380}
$$

設 $r=h/[h+(1+m)U_T]$。對式（380）微分可得

$$
\partial_v\psi=r,\qquad
\partial_v h=-(1+m)r,\qquad
\partial_B h=-mr,\qquad \partial_{V_{GS}}h=r.
\tag{381}
$$

將這些式子代入 $I_0=\beta\int_0^{V_{DS}} h\,dv$，用 $r\,dv=d\psi$ 換元，三個小訊號電導都能直接由端點得到。

$$
g_0=\beta h_d,\qquad g_m=\beta(\psi_d-\psi_s),\qquad
g_{mb}=\beta(D_d-D_s).
\tag{382}
$$

此時 $g_0/g_0(0)=h_d/h_s$。令 $0<\alpha<1$，$V_\alpha^{Q}$ 表示 $h_d=\alpha h_s$ 所需的汲壓。只在上述隔離條件下，$V_{0.1}^{Q}=V_{10}$。由式（380）的兩端相減，

$$
V_\alpha^{Q}
=U_T\ln(1/\alpha)+(1-\alpha)h_s-(D_d-D_s).
\tag{383}
$$

固定 $\alpha$，沿著 $h_d-\alpha h_s=0$ 對 $B$ 微分。把式（381）代入，得到

$$
\frac{d V_\alpha^{Q}}{dB}
=\frac{\alpha m_s r_s-m_d r_d}{(1+m_d)r_d}
=\frac{m_s(\alpha h_s+U_T)-m_d(h_s+U_T)}
{(1+m_d)[h_s+(1+m_s)U_T]} .
\tag{384}
$$

分母為正，故轉折往高汲壓移的充要條件為

$$
\boxed{\displaystyle
\frac{d V_\alpha^{Q}}{dB}>0\quad\Longleftrightarrow\quad
\frac{w_d}{w_s}>\frac{h_s+U_T}{\alpha h_s+U_T}.}
\tag{385}
$$

若耗盡區內 $0<N_{\min}\le N_A\le N_{\max}$，由式（378）可得 $\psi_s\le qN_{\max} w_s^2/(2\varepsilon_{\rm si})$，而 $\psi_d-\psi_s\ge qN_{\min}(w_d^2-w_s^2)/(2\varepsilon_{\rm si})$。再利用式（383），

$$
\frac{w_d}{w_s}\le
\sqrt{1+\frac{N_{\max}}{N_{\min}}\frac{\psi_d-\psi_s}{\psi_s}}
\le\sqrt{1+\frac{N_{\max}}{N_{\min}}\frac{(1-\alpha)h_s}{\psi_s}} .
\tag{386}
$$

在下節主例，取 $\alpha=0.1$。從 $B=0$ 到 2 V，$h_s$ 從 2.368 降到 1.993 V，$\psi_s$ 從 1.009 升至 3.005 V。由式（381）知 $h_s$ 遞減，式（380）給出 $\partial_B\psi_s=(h_s+U_T)/[h_s+(1+m_s)U_T]>0$。因此整段反偏掃描中，式（386）上界至多 **2.65**，式（385）要求的寬度比卻至少是 **8.96**。這個主例在隔離條件下無法翻轉方向。含速度飽和、偏壓相依遷移率或 DIBL 時要重新求 $g_0$，不能直接套用式（385）。

## 平滑剖面與對照

取表面濃度 $N_s$、深處濃度 $N_b$ 和深度尺度 $d$。下標 $s$ 在 $N_s$ 特指表面。選擇下式是為了讓濃度保持正值，且能解析計算式（378）。

$$
N_A(z)=N_b+\frac{N_s-N_b}{[1+(z/d)^2]^2}.
\tag{387}
$$

令 $t=w/d$，則

$$
\begin{aligned}
D &=\frac{qd}{C_{\rm ox}}
 \left[N_b t+\frac{N_s-N_b}{2}
 \left(\arctan t+\frac{t}{1+t^2}\right)\right],\\
\psi&=\frac{q d^2}{2\varepsilon_{\rm si}}\,
 t^2\left[N_b+\frac{N_s-N_b}{1+t^2}\right].
\end{aligned}
\tag{388}
$$

令 $Z=2\varepsilon_{\rm si}\psi/(qN_b d^2)$、$a=N_s/N_b-Z$、$H=\sqrt{a^2+4Z}$。正根可用等價形式計算，避免兩個接近的數相減。

$$
t^2=\begin{cases}
2Z/(H+a),&a\ge0,\\
(H-a)/2,&a<0.
\end{cases}
\tag{389}
$$

正電位下兩式描述同一光滑函數。這個換式只為浮點精度。沒有新增求耗盡寬度的 Newton 迭代。若用 Dual Number，可用式（379）核對偏導。接近零表面電位時耗盡近似失效，這裡沒有宣稱解決累積區問題。

主例取 $N_s=1.7\times10^{17}$、$N_b=6\times10^{16}$ cm$^{-3}$、$d=155$ nm。這些量級來自[示範卡](../examples/bsim3_compare/demo.mod)的 `nch`、`nsub` 和 [BSIM3 預設](../參考用/other/BSIM3v330/b3set.c#L113)的 `xt`。式（387）為另外選定的假設，這些卡片參數無法唯一決定材料剖面。式（378–389）計算時採 SI，$\varepsilon_{\rm si}=1.03594\times10^{-10}$ F/m，$q=1.60219\times10^{-19}$ C。

沿用[原參數表](compact-saturation.md#固定外層關係)的分離輸運欄及閘極輸入 $V_{\rm in}$。取 $K=V_{\rm in}+\psi_r+D(\psi_r)+h_0$。固定 $\psi_r=0.90$ V 和 $h_0=1.3327610371\,U_T$ 作為比較基準，局部斜率由式（379）重算。這只改動耗盡靜電，沒有重估平帶電壓、反轉層厚度與雜質散射。

### 把平均摻雜與深度分布分開

原均勻模型的 $\gamma$ 對應 $N_A=1.76779\times10^{17}$ cm$^{-3}$。另外做一組均勻對照，使零汲壓、$L=4.7$ μm、$V_{GS}=3.25$ V、反偏為 0 和 2 V 時，兩個源端電荷都和主例相等。令 $\psi_0,\psi_2$ 為主例此兩點的源端表面電位，$D_e(\psi)=\gamma_e\sqrt\psi$。由式（380）相減得

$$
\begin{aligned}
\gamma_e &= \frac{D(\psi_2)-D(\psi_0)}{\sqrt{\psi_2}-\sqrt{\psi_0}},\\
V_{R,e}-V_R&= D_e(\psi_r)-D(\psi_r)-D_e(\psi_0)+D(\psi_0).
\end{aligned}
\tag{390}
$$

得到 $\gamma_e=0.519919$ V$^{1/2}$、$N_e=1.198764\times10^{17}$ cm$^{-3}$，$V_{R,e}$ 增加 2.413 mV。對照的參數在其餘偏壓點保持不變。此步沒有使用 BSIM3 的電流或電導來擬合。

| 長通道條件 | 原均勻 | 匹配源端電荷的均勻對照 | 非均勻主例 |
|---|---:|---:|---:|
| 隔離靜電的 $\Delta V_{0.1}^{Q}$（mV） | −242.56 | −202.58 | −179.95 |
| 恢復高場的 $\Delta V_{10}$（mV） | −222.74 | −182.31 | −161.39 |
| 恢復高場的 $V_{10}(0)$（V） | 1.7543 | 1.8132 | 1.8138 |
| 恢復高場的 $V_{10}(2\,\mathrm V)$（V） | 1.5315 | 1.6309 | 1.6524 |

主例在 $h_d=0.1h_s$ 時，零反偏的源、汲端耗盡寬度分別為 96.9、185.1 nm，寬度比為 1.91。反偏 2 V 時分別為 194.5、258.6 nm，比值降至 1.33。汲端雖然更深，源端也已進入低摻雜區，因此兩端耗盡電容的相對差異反而縮小。

由式（383），源端電荷減少使主例的轉折降低 337.01 mV，耗盡電荷差減小補回 157.07 mV，淨位移為 −179.95 mV。匹配源端電荷後，隔離條件下分布形狀帶來的差值為 +22.63 mV。恢復高場後差值為 +20.92 mV，此時還包含垂直場改變遷移率的影響。三組零反偏的高場轉折都高於 BSIM3 的 1.396 V。

## 恢復速度飽和與平均遷移率

在[式（351–354）](compact-saturation.md#分開漂移與擴散)中保留相同的漂移速度函數與擴散係數。由 $dh/dx=-n(\psi)d\psi/dx$ 得到局部 $b=n(\psi)U_T$。沿表面電位積分時，不再在右側乘割線斜率。

$$
p=b+\frac{h p}{\sqrt{p^2+j^2}},\qquad
\int_{\psi_s}^{\psi_d} p\,d\psi=U_c j,\qquad
I_0=W C_{\rm ox} v_{\rm sat}j.
\tag{391}
$$

用 $\bar R$ 表示 $D+h/2$ 按 $h\,dv=(h+b)d\psi$ 加權的平均，仍用 $\mu_{\rm eff}=\mu_0/(1+\theta\bar R)$。零汲壓直接取端點值。對偏壓取微分，內部固定 $\psi$ 時只有 $h$ 透過 $K$ 改變，$b$ 不變。令 $p_h,p_j$ 分別為其餘局部變數固定時的偏導，則

$$
dj=\frac{p_d\,d\psi_d-p_s\,d\psi_s+
 dK\int_{\psi_s}^{\psi_d}p_h\,d\psi-j\,dU_c}
 {U_c-\int_{\psi_s}^{\psi_d}p_j\,d\psi},\qquad
d\psi_i=\frac{U_T\,dK+h_i\,dV_{iB}}{h_i+n_iU_T}.
\tag{392}
$$

式（353）的 $D_p>0$ 逐點成立，$p_j$ 與 $j$ 異號或為零。正向及反向時分母都至少為 $U_c>0$。這只說明輸運殘差的性質。式（355）的封閉積分要求固定 $b$，不能直接套在此處。數值積分作為驗算基準，其成本尚未與電路每步求值的需求比較。

### 二十條輸出曲線

採用[式（365）的十組反偏對照](compact-saturation.md#以相同判準追蹤基板反偏)。每組兩條曲線，$V_{DS}=0$ 至 3.3 V，間隔 10 mV。各條曲線以 $\|y-y_{\rm BSIM3}\|_2/\|y_{\rm BSIM3}\|_2$ 算相對誤差，再取中位數。BSIM3 用完整示範卡。下表緊湊模型一律關閉輸出倍率，均未重新擬合。這是診斷試算，不能據此推斷量測精度。

| 條件 | 長通道 $\Delta V_{10}$（mV） | $I_0$ | $g_m$ | $g_{mb}$ | $g_0$ |
|---|---:|---:|---:|---:|---:|
| 原均勻，割線 | −240.9 | 6.91% | 7.84% | 85.57% | 10.52% |
| 原均勻，局部 | −222.7 | 6.12% | 7.78% | 79.19% | 10.48% |
| 非均勻，155 nm | −161.4 | 10.35% | 14.11% | 47.94% | 13.41% |
| 非均勻，80 nm | −137.1 | 21.76% | 20.44% | 31.95% | 23.37% |
| 非均勻，40 nm | −130.1 | 26.85% | 24.47% | 29.65% | 28.15% |
| 交換表面與深處濃度，155 nm | −187.4 | 17.33% | 18.16% | 66.67% | 18.21% |

- 主例的十組位移介於 −171.92 與 −24.63 mV，BSIM3 為 +47.90 至 +102.11 mV。改用 5% 或 20% 判準，主例十組仍全為負。單獨恢復原輸出倍率後，長通道位移為 −161.58 mV，十組仍為負。
- 在 $V_{DS}=1.81$ V、零反偏的長通道例，原均勻局部模型、主例、BSIM3 的 $g_{mb}$ 依序為 260.15、221.58、136.89 μS，輸出電導為 74.16、116.04、19.66 μS。另一端取 $L=0.55$ μm、$V_{GS}=3$ V、$B=2$ V，三者 $g_{mb}$ 為 614.99、480.87、317.95 μS，輸出電導為 9.37、9.83、203.73 μS。
- **研究取捨**　暫不為此加入新的摻雜參數。若要區分體電荷效應與遷移率的基板偏壓依賴，可先在相同低汲壓檢查 $g_{mb}/g_m$ 與 $g_0(0)$，再用轉折及高汲壓曲線交叉檢驗。現有資料不足以反推真實垂直剖面。

### 數值檢查與重跑

式（391–392）在 $y=\sqrt{\psi}$ 上用 96 點 Gauss–Legendre，平均遷移率用 12 點。電流從線性漂移上界起算，沿用[殘差保護](compact-saturation.md#求根與偏導檢查)，相對容差 $6\times10^{-14}$。主例改為 156 和 24 點後，20 條曲線的電流最大差低於 $6\times10^{-15}$ A，三種電導最大差低於 $1.1\times10^{-12}$ S。

原均勻與表中四個非均勻剖面各用[同一組 2,450 點](compact-saturation.md#零偏壓換向與曲率)，輸運用 144 點。隔離靜電時以 40 點核對式（382），最大絕對差低於 $5\times10^{-15}$ S。恢復高場時，零汲壓電流為零，源汲互換後電流與偏導反號的差分別低於 $2\times10^{-16}$ A 和 $2\times10^{-16}$ S。三種電導與 $10^{-5}$ V 中央差分的最大差低於 $8.1\times10^{-12}$ S。完整四端 Dual Number、電荷守恆與電路 Newton 收斂尚未驗證。

另對上述五個剖面取 $B=0,0.25,0.5,1,1.5,1.75,2$ V 的長通道隔離工作點。式（378）直接求積與式（388）在 70 個源汲端點的 $D,\psi$ 最大差低於 $3\times10^{-15}$ V。式（384）與 $10^{-4}$ V 步長的中央差分最大差低於 $1.1\times10^{-10}$ V/V。

<details>
<summary>以二分法與中央差分獨立核對長通道三組位移和基板跨導</summary>

從倉庫根目錄以 Python 執行。下段只檢查上述強反轉案例。`D` 和 `B` 分別是 $V_{DS}$ 和 $V_{SB}$，濃度用 m$^{-3}$，長度參數 `L` 用 μm。輸出依序為位移（mV）與反偏 0、2 V 的 $g_{mb}$（μS）。BSIM3 參考曲線可沿用[示範卡掃描片段](compact-saturation.md#以相同判準追蹤基板反偏)，在 `id`、`gds` 後加取 `gm`、`gmbs`，保留原卡那一組。

```python
import numpy as np
from numpy.polynomial.legendre import leggauss
from examples.bsim3_compare.compare import COX, UT
from examples.bsim3_compare.reference import WIDTH

q, eps, v = 1.60219e-19, 1.03594e-10, 67543.486
h0 = 1.3327610371*UT
ns0 = (2*(1.3327610371-1)*np.sqrt(.90)*COX)**2/(2*q*eps)
profiles = [(ns0, ns0, 0.), (1.1987640264867338e23, 1.1987640264867338e23, .002412807761034),
            (1.7e23, 6e22, 0.)]
d = 155e-9

def dep(x, profile):
    ns, nb, _ = profile
    z = 2*eps*x/(q*nb*d*d)
    a = ns/nb-z
    b = np.hypot(a, 2*np.sqrt(z))
    t = np.sqrt(np.where(a >= 0, 2*z/(np.maximum(a, 0)+b), (b-a)/2))
    f = q*d/COX*(nb*t + .5*(ns-nb)*(np.arctan(t)+t/(1+t*t)))
    return f, 1+eps/(COX*d*t)

def nodes(k):
    x, w = leggauss(k)
    return (1+x[:, None])/2, w[:, None]/2

mob, field = nodes(12), nodes(96)

def current(D, B, profile, L=4.7, G=3.25):
    D = np.atleast_1d(D)
    r = np.exp(-L/(2*.085292860567))
    w = D**2/(np.hypot(D, .025)+.025)
    K = (G+B-.8405846781-profile[2]-.0822180697*(1/L-1)
         +(r+2*r*r)*(.3965381452+.0732483490*w)+.9+dep(.9, profile)[0]+h0)
    offset = .9+B+np.stack([np.zeros_like(D), D])
    lo = np.zeros_like(offset)
    hi = np.minimum(K, offset+UT*np.log(K/h0))
    for _ in range(56):
        x = (lo+hi)/2
        up = x+dep(x, profile)[0]+h0*np.exp((x-offset)/UT) > K
        hi, lo = np.where(up, x, hi), np.where(up, lo, x)
    ys, yd = np.sqrt((lo+hi)/2)

    def grid(rule):
        t, wt = rule
        y = ys+t*(yd-ys)
        f, n = dep(y*y, profile)
        return 2*y*wt, f, K-y*y-f, n*UT

    wt, f, h, b = grid(mob)
    weight = wt*(h+b)
    avg = (weight*(f+h/2)).sum(0)/weight.sum(0)
    Uc = L*1e-6*v*(1+.7048746518*avg)/.0662325092
    wt, _, h, b = grid(field)
    weight = wt*np.abs(yd-ys)
    lo = np.zeros_like(D)
    hi = (weight*(h+b)).sum(0)/Uc
    for _ in range(54):
        j = (lo+hi)/2
        p = h+b
        for _ in range(32):
            R = np.hypot(p, j)
            err = p-b-h*p/R
            if np.all(np.abs(err) < 2e-14*p):
                break
            p -= err/(1-h*j*j/R**3)
        else:
            raise ArithmeticError("p")
        up = (weight*p).sum(0) < j*Uc
        hi, lo = np.where(up, j, hi), np.where(up, lo, j)
    return WIDTH*COX*v*np.sign(D)*(lo+hi)/2

D = np.arange(331)/100
step = 1e-5
expected_gmb = [[260.15, 145.36], [227.37, 134.35], [221.58, 117.53]]
for P, expected, gm_ref in zip(profiles, [-222.74, -182.31, -161.39], expected_gmb):
    V, gmB = [], []
    for B in [0., 2.]:
        g = (current(D+step, B, P)-current(D-step, B, P))/(2*step)
        f = g/g[0]-.1
        i = np.flatnonzero(f <= 0)[0]
        V.append((i-1+f[i-1]/(f[i-1]-f[i]))/100)
        mb = (current(1.81, B-step, P)-current(1.81, B+step, P))/(2*step)
        gmB.append(1e6*mb[0])
    delta = 1e3*(V[1]-V[0])
    print(round(delta, 2), np.round(gmB, 2))
    assert abs(delta-expected) < .01
    np.testing.assert_allclose(gmB, gm_ref, rtol=0, atol=.01)
```

</details>
