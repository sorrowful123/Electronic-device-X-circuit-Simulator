# 第十一輪 MOS CVAE 實驗｜放大 Encoder 能分辨更多製程差異嗎？

2026-12-31 · `compact-ml` · [九頁報告](figures/cvae-d16-encoder/D16-encoder.pdf) · [Colab](../examples/mos_cvae/MOS_CVAE_D16_Encoder.ipynb) · [訓練程式](../examples/mos_cvae/d16_encoder.py)

**新元件的電流差異分數中位數從 0.8104 變成 0.8112。** 三個訓練種子中兩個改善、一個退步。加寬後兩批資料的低汲極偏壓 $g_m$ 都更接近 V1.1，高偏壓 $g_{ds}$ 誤差卻都上升。兩種極性分開看，只加寬 NMOS 值得再試。保留原版當電路基準。

## 只改兩層隱藏寬度

| 每個極性 | Encoder | Encoder 參數 | Decoder 參數 | 總參數 | Decoder / Encoder |
|---|---|---:|---:|---:|---:|
| E0，沿用[第十輪](mos-cvae-d16-weight.md) | 7 → 32 → 32 → 8 | 1,576 | 134,020 | 135,596 | 85.04 |
| E2，本輪 | 7 → 128 → 64 → 8 | 9,800 | 134,020 | 143,820 | 13.68 |

- 採用早期 split 實驗的隱藏寬度。沿用 D16 的單點輸入與四維 $z$，總參數只增 6.07%。兩個隱藏層都用 tanh，輸出 4 個 $\mu$ 和 4 個 $\log\sigma^2$。
- 每筆輸入為同設計、同偏壓標準化的 $\operatorname{asinh}(I_D/10^{-12}\mathrm{A})$，相對源極的三個電壓除以 3.3 V、溫度除以 300.15 K，再加上寬與長的兩個對數特徵。未知參數與元件編號均不輸入。每批同一顆的 16 筆觀測各自編碼，每筆對 16 個查詢點學習。
- 兩組使用相同的資料、種子、抽樣順序及 128 × 9 殘差 Decoder 初值，訓練時都會更新 Decoder。電導擬合權重 1，負電導懲罰 25，微分電容權重 0.25。三階段 120、20、60 輪，每個網路共 1,200 次 Adam 更新，使用末段總驗證損失最低的權重。

## 同款元件間的差異與同一顆元件的穩定性

同一設計各取 8 顆元件。在每個查詢偏壓 $v$，對 V1.1 和預測電流分別扣掉這 8 顆的平均，得到 $\Delta I_{i,v}$ 與 $\Delta\widehat I_{i,v}$。將 0.7 V 轉移及 2.5 V 輸出掃描共 50 點合併計算

$$
S = 1-\frac{\sum_{i,v}(\Delta I_{i,v}-\Delta\widehat I_{i,v})^2}
{\sum_{i,v}\Delta I_{i,v}^2}.
$$

完全重現相對差異時 $S=1$。若只給出同款平均，$S=0$。另固定元件和查詢，輪換 16 筆觀測，取電流預測在觀測間的變異數，跨查詢平均後開根號，再除以該元件的真值絕對峰值。這項波動越小越好，但模型若忽略觀測也會得到低波動，所以需要一起看 $S$。

| 測試資料 | 種子 17 的 $S$ | 種子 18 | 種子 19 | $S$ 中位數 | 換觀測的電流波動 |
|---|---:|---:|---:|---:|---:|
| 原卡 E0 → E2 | 0.7008 → 0.7319 | 0.6327 → 0.6665 | 0.6452 → 0.6298 | 0.6452 → 0.6665 | 0.377% → 0.323% |
| 新卡 E0 → E2 | 0.8104 → 0.8233 | 0.8150 → 0.7949 | 0.8063 → 0.8112 | 0.8104 → 0.8112 | 0.329% → 0.344% |

[逐設計結果](figures/cvae-d16-encoder/designs.csv) · [逐種子結果](figures/cvae-d16-encoder/variation.csv)

新卡的 $z$ 波動中位數由 0.0584 降至 0.0413，電流波動略升。兩個獨立訓練的 Decoder 對 $z$ 的敏感度可能不同。一筆電流對多個未知製程參數仍可能有多組解。這次測得的是端點電性的辨識能力，無法由此認定 $z$ 已辨識出各個物理參數。

## 電性與驗證曲線

每格按 E0 → E2 排列。固定 $|V_{DS}|$ 的轉移曲線，三個種子在兩批資料的 0.05 V 跨導誤差都下降，1.8 V 輸出電導誤差都上升。

| 新測試卡 | $I_D$ | $g_m$ | $g_{ds}$ | $g_{mb}$ | 負 $g_{ds}$ 點數 |
|---|---:|---:|---:|---:|---:|
| 0.05 V | 3.13% → 2.82% | 11.98% → 10.60% | 3.08% → 2.77% | 10.04% → 9.85% | 0 → 0 |
| 0.7 V | 1.72% → 1.56% | 6.89% → 6.46% | 6.35% → 6.48% | 6.43% → 5.80% | 260 → 449 |
| 1.8 V | 0.80% → 0.86% | 1.87% → 1.91% | 29.59% → 34.86% | 3.07% → 2.23% | 283 → 357 |
| 合併 | 1.82% → 1.79% | 5.41% → 5.35% | 4.69% → 4.25% | 4.98% → 4.89% | 260 → 449 |

合併只使用 0.7 V 轉移與 2.5 V 輸出掃描，因此會漏掉 1.8 V 的退步。1.8 V 的 $g_{ds}$ 絕對 RMSE 在新卡由 28.96 增至 32.41 µS，原卡由 29.54 增至 32.32 µS。兩組在 0.05 V 仍未完整重現 V1.1 的 $g_m$ 峰後下降。

![新卡 NMOS](figures/cvae-d16-encoder/unseen-nmos.png)
![新卡 PMOS](figures/cvae-d16-encoder/unseen-pmos.png)

[原卡 NMOS](figures/cvae-d16-encoder/original-nmos.png) · [原卡 PMOS](figures/cvae-d16-encoder/original-pmos.png) · [電性摘要](figures/cvae-d16-encoder/summary.csv) · [各種子電性](figures/cvae-d16-encoder/seeds.csv)

[各網路末段最佳權重](figures/cvae-d16-encoder/best.csv)的電導驗證損失顯示極性差異。NMOS 三個種子都下降，中位數 0.003289 → 0.003068。PMOS 三個種子都上升，中位數 0.004487 → 0.004950。兩種極性的 KL 均上升。圖中實線為三個種子的中位數，陰影為範圍，虛線為 Adam 重啟位置。[逐輪訓練與驗證損失](figures/cvae-d16-encoder/loss.csv)

![驗證損失](figures/cvae-d16-encoder/loss.png)

## 反相器與交叉配對

測得 E2 在原卡振盪後，追加兩種交叉配對並用第二批元件複查。四組共用已訓練的網路，不再調參。每批同一設計的 8 對反相器各做 33 個 0 至 3.3 V 的輸入掃描點，乘以三個訓練種子。V1.1 每批均為 0/792 失敗。

| NMOS | PMOS | 原卡失敗 | 新卡失敗 | 新卡 0.05 V 的 $g_m$ 誤差 | 新卡 1.8 V 的 $g_{ds}$ 誤差 |
|---|---|---:|---:|---:|---:|
| E0 | E0 | 0/792 | 0/792 | 11.98% | 29.59% |
| E2 | E2 | 8/792 | 8/792 | 10.60% | 34.86% |
| E2 | E0 | 0/792 | 0/792 | 10.85% | 29.26% |
| E0 | E2 | 7/792 | 7/792 | 11.69% | 32.12% |

30 次失敗全用到種子 17 的 E2 PMOS。兩側 E2 時都在 $V_{in}=1.65$ V，只換 PMOS 時則有部分移到 1.753125 V。這些試驗共用權重與元件，不能當成 30 個獨立的隨機事件。只換 NMOS 的配對雖全收斂，新卡 0.7 V 的負電導點仍由 260 增至 353，建議先當候選。

![原卡種子 17 第 1 對，輸入 1.65 V 時的 KCL 殘差和斜率](figures/cvae-d16-encoder/kcl.png)

種子 17 的第一對原卡在 $V_{out}=2.2883$ V 時，NMOS 和 PMOS 的電導分別為 +16.29 µS 和 −30.09 µS，合計 −13.80 µS。在 2.5383 V 時合計 +28.17 µS。兩點的 KCL 殘差分別為 +21.56 和 +21.17 µA。Newton 修正 $-F/F'$ 在兩點異號，限幅後為 +0.25 V 與 −0.25 V，重複往返直到 60 步。對所有失敗點的最後兩次修正以 20 µV 步長做五點差分，60 個位置的總斜率與自動微分最大相差 $3.82\times10^{-14}$ S。

[原卡](figures/cvae-d16-encoder/dc_trials.csv) · [交叉配對](figures/cvae-d16-encoder/cross.csv) · [新卡](figures/cvae-d16-encoder/unseen_dc.csv) · [配對電性](figures/cvae-d16-encoder/mixed.csv) · [振盪兩端](figures/cvae-d16-encoder/cycle.csv) · [局部掃描](figures/cvae-d16-encoder/kcl.csv)

## 方法與重跑

- `pilot` 使用 V1.1 合成資料。資料種子 20261230 提供 192 顆訓練與 64 顆驗證元件。原卡 20270211、新卡 20270311 各有 8 種既有設計各 8 顆。384 張參數卡無重複。只檢查同設計下新參數的泛化能力，實測晶片、新幾何尺寸、先驗生成與暫態精度仍待驗證。
- 轉移與輸出曲線用觀測索引 10 的後驗平均，固定 $z$ 求導。300.15 K、$|V_{SB}|=0.5$ V，每條曲線 25 點。以同顆 V1.1 曲線絕對峰值正規化 RMSE，依序在同設計內、跨設計及跨種子取中位數。合併時先合併兩條曲線的各設計中位數。負電導計 $g_{ds}<-10$ pS，單一轉移偏壓共 4,800 點。
- 在專案根目錄執行下列命令可重跑兩個模型與元件評估。E0 與 E2 權重分存 `wg1/device16x2{n,p}`、`wg1/device16x2E2{n,p}`，評估另存 `encoder/`。Colab 預設一個種子，啟用 `THREE_SEEDS` 即跑三個。反相器另用 [circuit.inverter_check](../examples/mos_cvae/circuit.py)，完整下載包內含評估腳本。

```bash
python -m examples.mos_cvae.d16_encoder --root /tmp/d16-encoder --profile pilot --seeds 17 18 19 --device cpu
python -B -W error -m unittest tests.test_mos_d16_encoder -v
```

在專案根目錄可按下例產生兩批反相器逐步紀錄。實驗統計中的原卡 E0 沿用[第十輪逐點資料](figures/cvae-d16-weight/dc_trials.csv)。下例直接從權重重算，`pair_index` 與報告相同，按 0 到 7 編號。

```python
from dataclasses import asdict
from pathlib import Path
import torch
from examples.mos_cvae import circuit, data, d16_encoder as exp, study

torch.set_num_threads(1)
root = Path("/tmp/d16-encoder")
for seed in (17, 18, 19):
    cfg = exp.preset("pilot", seed)
    run = root / "pilot" / f"s{seed}"
    nets = exp.load(run, cfg)
    e0, sc = nets["E0"]
    e2, sc2 = nets["E2"]
    assert all(torch.equal(sc[k], sc2[k]) for k in ("mean", "std"))
    nets["N2P0"] = study.Pair(e2.n, e0.p), sc
    nets["N0P2"] = study.Pair(e0.n, e2.p), sc
    for draw, test_seed in exp.draws(cfg).items():
        cards = data.read(root / "data", cfg.profile, test_seed, "test")
        for index in range(8):
            out = run / "dc" / draw / str(index)
            out.mkdir(parents=True, exist_ok=True)
            circuit.inverter_check(root / "data", out, 33, settings=asdict(cfg),
                                   networks=nets, test_data=cards, pair_index=index)
```
