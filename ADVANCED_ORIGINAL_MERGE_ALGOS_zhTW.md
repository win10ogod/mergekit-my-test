# 完全原創合併算法套件（CATS / GIBBS‑TILT / HOUSE / ORCHID / SVD‑CSG）

> 本文件描述本壓縮包內新增（或修正）的合併方法之數學定義、推導、假設、數值穩定性與實作要點。

## 1. 問題定義與記號

令 **base** 權重張量為 \(\theta_0\)，共有 \(M\) 個待合併模型之同名權重張量為 \(\theta_i\)（\(i=1,\dots,M\)）。
在 mergekit 的「以 base 為參照」語意下，定義任務位移（task delta）

\[
\Delta_i := \theta_i - \theta_0.
\]

合併輸出張量 \(\hat\theta\) 由某個合併規則 \(\mathcal{A}\) 產生：

\[
\hat\theta = \theta_0 + \widehat\Delta,\qquad \widehat\Delta := \mathcal{A}(\Delta_1,\dots,\Delta_M;\,w,\,\text{hyperparams}).
\]

其中 \(w\in\mathbb{R}^M\) 是 YAML 中每個模型的 `weight` 參數。
除非另行說明，本文件中所有推導皆以 **逐張量（per‑tensor）** 的方式進行（亦即不同層/權重名獨立計算）。

### 1.1 共同假設（mergekit 前提）

1. **同構性**：所有模型在該權重名上之形狀可對齊（mergekit 允許 embed 層經 `rectify_embed_sizes` 做尺寸補齊/裁切）。
2. **base 存在**：本套件新增方法（CATS / GIBBS‑TILT / HOUSE / ORCHID / SVD‑CSG）皆定義在「相對 base 的 delta」上，因此 YAML 必須提供 `base_model`。
3. **數值型別**：計算過程以 `float32` 做內部運算（避免 `float16/bfloat16` 下的溢位/精度問題），最後再 cast 回 base dtype。

---

## 2. CATS：Cyclic ArcTan Similarity（角度化循環相似度合併）

### 2.1 核心思想

對於每個純量 delta \(x\in\mathbb{R}\)，先做單調壓縮映射到角度域：

\[
\phi(x) := \arctan\left(\frac{x}{\tau}\right),\qquad \tau>0.
\]

此映射將 \(\mathbb{R}\) 壓到 \(( -\tfrac{\pi}{2}, \tfrac{\pi}{2})\)，使大幅度離群值在角度域的影響自然飽和。

### 2.2 目標函數

對單一座標（純量）而言，令 \(x_i\) 為第 \(i\) 個模型的 delta，令 \(\theta\) 為欲估計的「角度中心」。
定義循環相似度目標（加權最大化）：

\[
\max_{\theta\in(-\pi,\pi]} \; F(\theta) := \sum_{i=1}^M w_i\,\cos\bigl(\theta-\phi(x_i)\bigr).
\]

這是一個典型的「方向統計」式目標：最大化平均方向與樣本方向的 cosine 相似度。
（方向統計中 circular mean 可由向量和的 argument 給出。）

### 2.3 最優解推導（閉式）

令 \(c_i=\cos\phi(x_i)\)、\(s_i=\sin\phi(x_i)\)。

\[
F(\theta)=\sum_i w_i(\cos\theta\,c_i+\sin\theta\,s_i)=\cos\theta\,C+\sin\theta\,S,
\]
其中
\[
C:=\sum_i w_i c_i,\qquad S:=\sum_i w_i s_i.
\]

因此

\[
F(\theta)=R\cos(\theta-\theta^*),\qquad R:=\sqrt{C^2+S^2},\quad \theta^*:=\operatorname{atan2}(S,C).
\]

顯然在 \(R>0\) 時最大值於 \(\theta=\theta^*\) 取得，故

\[
\widehat\theta = \operatorname{atan2}\left(\sum_i w_i\sin\phi(x_i),\;\sum_i w_i\cos\phi(x_i)\right).
\]

回到實數 delta 域，CATS 定義輸出

\[
\widehat x := \tau\,\tan(\widehat\theta).
\]

將此純量規則逐元素套用到整個張量，即得 \(\widehat\Delta\)。

> 以上推導等價於 circular mean 的標準向量和公式：\(\bar\alpha = \operatorname{atan2}(\sum\sin\alpha_i,\sum\cos\alpha_i)\)。

### 2.4 小量極限驗算（線性一致性）

當所有 \(|x_i|\ll \tau\) 時，\(\phi(x_i)=\arctan(x_i/\tau)\approx x_i/\tau\)。
此時
\(
\sin\phi(x_i)\approx x_i/\tau,\; \cos\phi(x_i)\approx 1.
\)
故

\[
\widehat\theta \approx \operatorname{atan2}\left(\sum_i w_i \frac{x_i}{\tau},\;\sum_i w_i\right)
\approx \frac{\sum_i w_i x_i}{\tau\sum_i w_i},
\]

再由 \(\tan\widehat\theta\approx \widehat\theta\)，得到

\[
\widehat x \approx \frac{\sum_i w_i x_i}{\sum_i w_i}.
\]

因此 CATS 在「小 delta」區域與加權線性合併一階一致。

### 2.5 數值穩定性

由於 \(\tan\theta\) 在 \(|\theta|\to \pi/2\) 會發散，實作中對 \(\widehat\theta\) 做 \((\pm(\pi/2-\varepsilon))\) 夾制（`theta_clip`）。

### 2.6 複雜度

以每個張量元素數 \(N\) 計，時間 \(\mathcal{O}(MN)\)，記憶體以堆疊 delta 計約 \(\mathcal{O}(MN)\)。

---

## 3. GIBBS‑TILT：Gibbs‑tilted Residual Reweighting（分塊 Gibbs 自適應重加權）

### 3.1 分塊表示

將展平後的 delta 向量分成 \(B\) 維的 block：
\[
\Delta_i\in\mathbb{R}^N \Rightarrow \Delta_{i,b}\in\mathbb{R}^B,\quad b=1,\dots,\lceil N/B\rceil.
\]

### 3.2 基準（baseline）

以非負權重 \(w_i\ge 0\)（實作中會對負值做 clamp）定義基準 block：

\[
\mu_b := \sum_{i=1}^M w_i\,\Delta_{i,b}.
\]

### 3.3 自適應殘差能量

定義每個模型在 block \(b\) 的相對殘差能量：

\[
E_{i,b} := \frac{\|\Delta_{i,b}-\mu_b\|_2^2}{\|\mu_b\|_2^2+\varepsilon}.
\]

此量同時考慮「偏離基準」與「基準本身能量尺度」，使不同層/不同張量的尺度較一致。

### 3.4 Free‑energy 目標與閉式解

在每個 block \(b\)，令 \(a_{\cdot,b}\in\Delta_M\) 為在 \(M\) 個模型上的機率權重（simplex）。
考慮以下 free‑energy：

\[
\min_{a_{\cdot,b}\in\Delta_M}\; \sum_{i=1}^M a_{i,b} E_{i,b}\; +\; \frac{1}{\kappa}\,\mathrm{KL}(a_{\cdot,b}\,\|\,w),
\qquad \kappa>0,
\]
其中 \(w\) 視為先驗（已正規化且全為正，實作以 \(w+\varepsilon\) 避免 \(\log 0\)）。

此凸問題的 KKT 條件給出閉式解（softmax 形式）：

\[
a_{i,b}\;\propto\; w_i\,\exp\bigl(-\kappa E_{i,b}\bigr),
\qquad \sum_i a_{i,b}=1.
\]

最後輸出 block 由

\[
\widehat\Delta_b := \sum_{i=1}^M a_{i,b}\,\Delta_{i,b}
\]
組成。

### 3.5 極限驗算

1. \(\kappa\to 0\)：\(\exp(-\kappa E)\approx 1\)，故 \(a_{i,b}\approx w_i\)，退化為 baseline 加權平均。
2. \(\kappa\to +\infty\)：權重集中於最小 \(E_{i,b}\) 的模型，近似「blockwise 選模」。

### 3.6 複雜度

每個 block 需計算 \(M\) 次 \(\ell_2\) 殘差，總時間 \(\mathcal{O}(MN)\)，僅多常數因子。

---

## 4. HOUSE：Householder‑Reflected Robust Barycenter（分塊 Householder 反射 + log‑cosh 重心）

### 4.1 Householder 反射

給定非零向量 \(u\in\mathbb{R}^B\)，Householder 矩陣定義為

\[
H(u) := I - 2\frac{uu^\top}{u^\top u}.
\]

其性質（可直接代數驗算）：
\[
H(u)^\top=H(u),\qquad H(u)^{-1}=H(u),\qquad H(u)^\top H(u)=I.
\]

故它是「正交且自反（involutory）」的反射變換，並保持能量 \(\|Hx\|_2=\|x\|_2\)。

### 4.2 由 base 建構每個 block 的反射方向

HOUSE 對每個 block \(b\) 取 base block \(\theta_{0,b}\)，建構

\[
v_b := \frac{\theta_{0,b}}{\|\theta_{0,b}\|_2+\varepsilon},\qquad
u_b := v_b + s_b e_1,
\]
其中 \(e_1=(1,0,\dots,0)\)，\(s_b:=\operatorname{sign}((v_b)_1)\) 用於避免 \(v_b\approx -e_1\) 時的消失。
若 \(\|u_b\|_2\) 過小，實作回退到 \(u_b=e_1\)。

### 4.3 反射域的 robust barycenter（log‑cosh）

令 \(x_{i,b}=\Delta_{i,b}\) 為 delta block。
先反射：

\[
y_{i,b} := H(u_b)\,x_{i,b}.
\]

接著在反射域逐元素求解以下一維凸問題（對每個座標 \(k\)）：

\[
\min_{y}\; \sum_{i=1}^M w_i\,\rho\bigl(y - (y_{i,b})_k\bigr),
\qquad \rho(t):=\frac{1}{\beta^2}\log\cosh(\beta t),\;\beta>0.
\]

其一階條件為
\[
\sum_i w_i\,\psi\bigl(y-(y_{i,b})_k\bigr)=0,
\qquad \psi(t)=\rho'(t)=\frac{1}{\beta}\tanh(\beta t).
\]

二階導數
\(
\rho''(t)=\mathrm{sech}^2(\beta t)\in(0,1]
\)
使得目標對 \(y\) 嚴格凸，解唯一。

### 4.4 Newton 更新式（實作完全對應）

定義
\[
g(y)=\sum_i w_i\tanh(\beta(y-y_i)),\qquad
h(y)=\sum_i w_i\beta\bigl(1-\tanh^2(\beta(y-y_i))\bigr).
\]

Newton 迭代為

\[
y\leftarrow y - \frac{g(y)}{h(y)+\varepsilon}.
\]

實作採用以加權平均作初值，迭代 `iters` 次（預設 2 次）。

### 4.5 能量匹配（可選）

由於後續仍要反射回原域，HOUSE 提供「每個 block 的二階能量」匹配：

\[
E_b^{\text{target}} := \sum_i w_i\|y_{i,b}\|_2^2,
\qquad
E_b^{\text{out}} := \|\hat y_b\|_2^2,
\]
\[
\hat y_b \leftarrow \hat y_b\sqrt{\frac{E_b^{\text{target}}}{E_b^{\text{out}}+\varepsilon}}.
\]

### 4.6 反射回原域

\[
\widehat\Delta_b := H(u_b)\,\hat y_b.
\]

由於 \(H^{-1}=H\)，反射回原域不需要另算逆。

---

## 5. ORCHID 與 SVD‑CSG（本包同時提供作對照）

### 5.1 ORCHID（已修正 easy_define 型別註記相容性）

ORCHID 以 blockwise Walsh‑Hadamard 正交旋轉做「座標混合」，再以 log‑cosh barycenter 做 robust 聚合，最後可選能量匹配。

本次修正重點：

* 移除 `from __future__ import annotations`，避免 mergekit 的 `easy_define` 以 runtime type‑introspection 檢查參數註記時失敗。

### 5.2 SVD‑CSG

SVD‑CSG 以「模型數 \(M\) 很小」的事實，在 \(M\times M\) 的 Gram 矩陣上做 SVD/eigendecomposition，將合併限制在共識子空間並對非共識方向做光滑 gate。

---

## 6. 新穎性與既有方法差異（可驗算點）

以下列出 mergekit/文獻中常見的基準方法族：線性（model soups）、task arithmetic、TIES、DARE、Breadcrumbs、DELLA 等。
它們的共同特徵多為「線性加權 +（可選）稀疏化/共識規則」。

本包新增三個方法族的結構差異：

1. **CATS**：以 \(\arctan\) 將 \(\mathbb{R}\) 映到角度，再以 circular objective 最大化 cosine 相似度，閉式解經 `atan2` 回推，最後用 `tan` 回到實數。這不是線性/稀疏化家族的特例。
2. **GIBBS‑TILT**：在每個 block 上以 free‑energy（殘差期望 + KL 正則）導出 softmax 權重，並且權重是 **blockwise、依殘差動態改變** 的；而非靜態的 YAML 權重。
3. **HOUSE**：以 base‑dependent 的 Householder 正交反射做確定性座標混合（每個 block 不同），並在反射域求 robust barycenter 後再反射回來；其變換由 base 決定，屬於資料無關但張量相依的正交預處理。

### 6.1 Web 檢索（非全域完備證明）

本次以關鍵詞（含 CATS / GIBBS‑TILT / HOUSE 的名稱與主要閉式更新樣式）在公開搜尋引擎與常見學術索引做檢索，未發現與本文件「完整目標函數 + 完整閉式更新式」完全一致的條目。
但公開檢索無法形式化涵蓋全部未收錄/付費/內部文獻，因此此處僅能給出「已檢索範圍內未見同式」的經驗性背書。

---

## 7. 使用方式（YAML 範例）

以下假設你要合併兩個模型 `A`、`B` 且以 `base` 為參照：

```yaml
base_model: base
models:
  - model: A
    parameters:
      weight: 0.5
  - model: B
    parameters:
      weight: 0.5

merge_method: cats
parameters:
  tau: 0.02
  normalize_weights: true
```

將 `merge_method` 改成下列之一即可：

* `cats`：參數 `tau`, `theta_clip`, `normalize_weights`
* `gibbs_tilt`：參數 `block_size`, `kappa`, `normalize_weights`, `eps`
* `house`：參數 `block_size`, `beta`, `iters`, `energy_match`, `eps`
* `orchid`：參數 `block_size`, `beta`, `iters`, `energy_match`, `eps`
* `svd_csg`：參數見程式 `SvdCsgMerge.parameters()`

---

## 8. 參考文獻（用於背景背書）

* MergeKit 工具與框架：arXiv:2403.13257
* Task arithmetic：arXiv:2212.04089
* TIES：arXiv:2306.01708
* DARE：arXiv:2311.03099
* Model Breadcrumbs：arXiv:2312.06795
* DELLA：arXiv:2406.11617
* Circular mean（角度平均）基本公式：Wikipedia Circular mean
* Householder 反射基本公式：Wikipedia Householder transformation / Cornell CS 講義
* log‑cosh loss 的統計性質：arXiv:2208.04564
* softmax 與熵正則化背景：arXiv:1704.00805
