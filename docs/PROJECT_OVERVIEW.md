# Electronic Device × Circuit Simulator

研究目標是從半導體內部的電場與載子輸運，追蹤到端點電流和外部電路的行為，並研究製程變異如何改變一批電晶體及電路的統計特性。

元件與電路模擬器也用來研究數值方法。開發上優先讓研究者指定方法、控制變因，並重現方法在哪些條件下成功或失敗。詳見[研究平台的設計原則](decisions/technical/TDR-0001-architecture.md#數值方法研究平台)與[二維靜電及一維 PN 的比較實例](DEVELOPMENT_STATUS.md#跨案例-krylov-比較)。

目前可透過[瀏覽器介面](../README.md#用顏色設定一維-poisson)為線段或實體區間指定材料與電荷、為端點指定電位，以[手動、規則式或自適應網格](../README.md#三種網格模式)求解一維 Poisson，或直接執行 [Python 範例](../README.md#求解一維-poisson)。[圖形使用者介面（GUI）](decisions/technical/TDR-0005-gui.md)也可操作[一維矽 PN 接面](../README.md#一維矽-pn-接面)，從偏壓曲線選點查看載子、電場與電流密度。

另可使用[獨立電路範例](../README.md#電路-dc-與暫態)做 DC 掃描及 RC、二極體的暫態比較。此處的二極體為簡化電路元件，M3 則獨立求解半導體內部的漂移擴散方程，尚未和電路聯立。

另有[二維 nMOS 低汲壓案例](../README.md#二維-nmos)，能從源汲極摻雜與閘壓計算四端電流，對照兩種閘長，並以同一網格重跑不同求解法。

## 三個同等重要、可各自執行的分支

| 分支 | 想回答的問題 |
| --- | --- |
| Circuit Simulator | 給定元件與連線，電路的節點電壓及支路電流如何變化？ |
| Compact Model & Neural Network | 如何由簡化緊湊模型生成訓練資料，再以 PyTorch 研究 MOSFET 樣本的分布？ |
| Device Simulator | 摻雜、材料、幾何與偏壓如何影響電位、載子和電流？ |

最上層的 Mixed-Mode Simulation 將元件物理與電路耦合。長期可用同一個電路比較物理元件、緊湊模型及不同製程樣本。詳見[架構](ARCHITECTURE.md)與[決策索引](decisions/README.md)。

## 第一個研究案例

以一維矽 PN 接面作為有限體積法與漂移擴散方程組的驗證對象。使用者應能檢查熱平衡分布、正逆偏 I–V 與總電流守恆。二維 Poisson 案例用來分離網格和離散誤差。[二維矽 PN 案例](DEVELOPMENT_STATUS.md#二維矽漂移擴散)用完整接觸檢查一維極限，再縮短接觸觀察橫向電流。雪崩崩潰留作後續挑戰。

上述是研究方向。請先看[實際進度與測試](DEVELOPMENT_STATUS.md)。[MVP 草案](superpowers/specs/2026-12-21-device-mvp-design.md)記錄候選數值方案，整份仍待審閱。切換對話時從 [AGENTS.md](../AGENTS.md) 與[最新交接](DEVELOPMENT_HANDOFF.md)開始。
