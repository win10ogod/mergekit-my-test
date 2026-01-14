# 原創合併算法：CEM 與 LMR（MergeKit 擴充）

**文件範圍：** 本文件完整規格化並推導兩個在本倉庫中實作的原創、資料無關（data-free）合併算子：

- **CEM** — Coherent Energy Merge（相干能量合併，`merge_method: cem`）
- **LMR** — Log-Mass-Ratio Merge（對數質量比合併，`merge_method: lmr`）

兩者皆在 **Task Vector 空間**（相對 `base_model`）運作，且不需要任何校準資料、梯度或激活值。

---

## 1. 記號與假設

### 1.1 記號

令：

- Base 模型參數（逐 tensor）：\(\theta_0\)
- 來源模型參數（同架構）：\(\theta_i\)，其中 \(i=1,\dots,M\)
- **Task Vector（相對 base 的差分）**：  
  \[
  \Delta_i \;:=\; \theta_i - \theta_0
  \]
- 使用者指定的逐模型標量權重：\(w_i\in\mathbb{R}\)（MergeKit YAML 中以 `weight` 提供）

定義 **加權 Task Vector**：
\[
v_i \;:=\; w_i\,\Delta_i
\]

下文所有運算皆為 **逐座標 elementwise**。對任意一個標量座標 \(k\)，記作 \(v_{i,k}\)、\(\Delta_{i,k}\) 等。

### 1.2 假設

1. **同源 checkpoint：** 所有 \(\theta_i\) 的 tensor 形狀與語義一致（同架構、同參數命名與排列）。
2. **可取得 base：** 存在 `base_model` 使得 \(\Delta_i\) 有明確定義。
3. **資料無關：** 不使用訓練資料、梯度、hessian、激活值等；僅以參數張量計算。
4. **數值穩定：** 使用 \(\varepsilon>0\) 避免除以 0 與對數奇異。

### 1.3 設計約束（以需求形式陳述）

算子設計目標包含：

- **(R1) 符號衝突抑制：** 若多個模型在某座標更新符號強烈相反，合併更新應收縮向 0（即回到 base）。
- **(R2) 尺度齊次：** 若所有 \(v_i\) 同時縮放 \(c\)，輸出合併 delta 亦縮放 \(c\)。
- **(R3) 置換對稱：** 模型輸入順序不影響結果。
- **(R4) 高效：** 可由張量原語（abs/sum/log/tanh/pow）組成，避免逐座標 Python 迴圈。

---

## 2. CEM：相干能量合併（`cem`）

### 2.1 定義

給定 \(p>0\)，定義逐模型逐座標能量：
\[
e_{i,k} \;:=\; \lvert v_{i,k}\rvert^{p}
\]

定義逐座標的 **能量分佈**（對每個 \(k\) 皆為一個在模型集合上的 simplex）：
\[
r_{i,k} \;:=\; \frac{e_{i,k}}{\sum_{j=1}^{M} e_{j,k} + \varepsilon}
\qquad\Rightarrow\qquad
\sum_{i=1}^{M} r_{i,k} \approx 1
\]

定義 **能量加權的帶符號均值**：
\[
\bar\delta_k \;:=\; \sum_{i=1}^{M} r_{i,k}\, v_{i,k}
\]

定義 **符號相干度**（以 \(r\) 為權重的符號期望的絕對值）：
\[
c_k \;:=\; \left\lvert \sum_{i=1}^{M} r_{i,k}\,\operatorname{sign}(v_{i,k}) \right\rvert
\qquad\text{其中 } c_k\in[0,1]
\]

定義 **有效貢獻者數**（inverse Simpson concentration）：
\[
n_{\text{eff},k} \;:=\; \frac{1}{\sum_{i=1}^{M} r_{i,k}^{2} + \varepsilon}
\qquad\text{其中 } n_{\text{eff},k}\in[1,M]
\]

將其正規化為 \(d_k\in[0,1]\)（當 \(M>1\)）：
\[
d_k \;:=\; \frac{n_{\text{eff},k}-1}{M-1}
\]

定義 **自適應相干指數**：
\[
\gamma_{\text{eff},k} \;:=\; \gamma_0 + \gamma_1\, d_k
\]
其中 \(\gamma_0\ge 0\)、\(\gamma_1\ge 0\)。

最後，CEM 的合併 delta（逐座標）定義為：
\[
\delta^{\star}_k \;:=\; c_k^{\,\gamma_{\text{eff},k}}\;\bar\delta_k
\]
合併後參數為：
\[
\theta_{\text{cem}} \;:=\; \theta_0 + \delta^{\star}
\]

### 2.2 形式化直觀

- \(r_{i,k}\) 使得座標 \(k\) 的合併更偏向該座標更新幅度較大的模型。
- \(c_k\) 量化「主要貢獻者在符號上是否一致」：一致則接近 1，對半相反則接近 0。
- \(n_{\text{eff},k}\) 衡量該座標是「單模型主導」或「多模型共同主導」。
- \(\gamma_{\text{eff},k}\) 隨多模型主導程度增加而增加，使得 **多方衝突** 被更強地收縮。

### 2.3 性質（可檢驗）

**P1（尺度齊次）**：對任意 \(c\)，令 \(v_{i,k}\leftarrow c v_{i,k}\)，則 \(r_{i,k}\) 不變、\(\bar\delta_k\) 乘上 \(c\)、\(c_k\) 不變，故 \(\delta_k^{\star}\) 乘上 \(c\)。

**P2（兩方完全衝突精確歸零）**：若 \(v_{1,k}=a\)、\(v_{2,k}=-a\) 且 \(a\ne 0\)，則 \(r_{1,k}=r_{2,k}=1/2\)、\(c_k=0\Rightarrow\delta_k^{\star}=0\)。

**P3（單模型退化）**：\(M=1\) 時，直接得到 \(\theta_0+v_1\)（除 \(v_{1,k}=0\) 的座標外）。

### 2.4 與既有方法的結構性不可等價性（摘要）

CEM 與以下合併家族在定義結構上不同，因此不等價：

- **線性/Task Arithmetic：** 輸出為 \(\sum_i \alpha_i v_{i,k}\)，其中 \(\alpha_i\) 不依賴 \(k\)。CEM 的 \(r_{i,k}\) 明確依賴 \(|v_{i,k}|\)，故一般情況無法等價為固定權重線性和。
- **TIES 類硬遮罩：** TIES 類方法以硬性 boolean mask 解決符號衝突；CEM 以連續相干度 \(c_k\in[0,1]\) 作收縮，不做硬選舉。
- **DARE/DELLA/Breadcrumbs 類剪枝：** 這些方法把剪枝作為核心定義的一部分；CEM 的核心算子不依賴隨機 drop 或預先剪枝。（本實作僅提供可選的最終 top-|δ| 剪枝作工程 knob。）

---

## 3. LMR：對數質量比合併（`lmr`）

### 3.1 定義

給定 \(p>0\)，定義能量：
\[
m_{i,k} := |v_{i,k}|^p
\]

將能量分解為正負符號的「質量」：
\[
P_k := \sum_{i=1}^{M} m_{i,k} \;\mathbf{1}[v_{i,k}\ge 0],
\qquad
N_k := \sum_{i=1}^{M} m_{i,k} \;\mathbf{1}[v_{i,k}< 0]
\]

定義 **對數質量比**：
\[
\ell_k := \log(P_k+\varepsilon) - \log(N_k+\varepsilon)
\]

以 \(\tanh\) 形成 **柔性方向**（bounded 且 odd）：
\[
s_k := \tanh(\kappa\,\ell_k)
\qquad\text{其中 } \kappa>0
\]

以 power-mean 定義 **幅度**（與方向估計解耦）：
\[
a_k := \left( \frac{1}{M}\sum_{i=1}^{M} m_{i,k} + \varepsilon \right)^{1/p}
\]

最後合併 delta：
\[
\delta_k^{\star} := s_k\,a_k
\]
合併後參數：
\[
\theta_{\text{lmr}} := \theta_0 + \delta^{\star}
\]

### 3.2 性質（可檢驗）

**P1（尺度齊次）**：\(v\) 同尺度縮放 \(c\) 時，\(\ell_k\) 不變、\(a_k\) 乘 \(|c|\)，故輸出乘 \(c\)。

**P2（正負能量平衡即歸零）**：\(P_k=N_k\Rightarrow\ell_k=0\Rightarrow s_k=0\Rightarrow\delta_k^{\star}=0\)。

### 3.3 與既有方法的結構性不可等價性（摘要）

LMR 的方向估計包含 \(\log(P_k)-\log(N_k)\) 與 \(\tanh\)，因此：

- 不可能等價為固定係數線性和（Task Arithmetic/Linear）。
- 不等價於硬符號選舉（TIES 類），因其採用能量質量的 log ratio 並以 \(\tanh\) 連續化。

---

## 4. 倉庫內實作位置

- `mergekit/merge_methods/cem.py`：CEM 實作並註冊 `cem`
- `mergekit/merge_methods/lmr.py`：LMR 實作並註冊 `lmr`
- `mergekit/merge_methods/__init__.py`：加入 import 以確保註冊
- `docs/merge_methods.md`：補充兩個方法的使用說明
- `docs/original_merge_algorithms.md`：英文本推導版本（同公式）

---

## 5. YAML 參數對應（最小示例）

```yaml
merge_method: cem   # 或 lmr
base_model: path/to/base
models:
  - model: path/to/model_a
    parameters: { weight: 0.6 }
  - model: path/to/model_b
    parameters: { weight: 0.4 }
parameters:
  # cem:
  p: 2.0
  gamma0: 1.0
  gamma1: 1.0
  # lmr:
  # kappa: 0.5
```

---

## 6. 原創性備註（可驗證範圍）

本文件所定義之 CEM 與 LMR 以「逐座標能量分佈／能量質量對數比」作為核心定義，與常見的 Task Arithmetic、TIES、DARE、Model Breadcrumbs、DELLA 等合併家族的定義形式不同（相關背景可參考其原始論文與 MergeKit/PEFT 的方法說明）。

原創性無法在數學上對所有既有與未公開文獻做全域證明；此處以 **結構性不可等價性** 與 **針對性文獻檢索** 作為支撐。
