# SVD-CSG 合併算法說明書

本文件定義一個新的 checkpoint 合併方法 **SVD-CSG（Consensus Spectral Gating）**，用於在**不使用資料、不使用梯度**的條件下，將多個與同一祖先（或近似同源）模型相鄰的模型參數合併為單一模型。本方法以 **SVD / 特徵分解**為核心工具，但合併的目標函數與方向性門控（gating）定義為本文件所提出的形式。

---

## 1. 問題設定

### 1.1 目標

給定：

- 一個基底（reference / base）模型 
  \(\mathcal{M}_0\)，其第 \(\ell\) 個權重張量記為 \(\mathbf{B}^{(\ell)}\)。
- \(k\) 個待合併模型 \(\mathcal{M}_1,\ldots,\mathcal{M}_k\)，其對應權重張量記為 \(\mathbf{W}^{(\ell)}_i\)。

欲在**逐張量（per-tensor）**的層級，構造合併後模型 \(\mathcal{M}_\star\) 的權重張量 \(\mathbf{W}^{(\ell)}_\star\)。

### 1.2 基本假設

為了使「純參數空間」合併成立，本方法採用下列假設（若不成立，合併結果不具可解釋性或可能直接失效）：

1. **架構一致性**：所有模型在張量命名、形狀、語義上對齊；對應的 \(\mathbf{W}^{(\ell)}_i\) 代表同一層同一參數。
2. **參數對齊（alignment）已成立**：例如 embedding / lm_head 的 token 對齊由外部機制（如 mergekit 的 tokenizer permutation）處理。
3. **共享參考點可用**：存在一個 \(\mathbf{B}^{(\ell)}\) 可作為差分參考（通常是 base model）。
4. **合併為逐張量獨立**：不同張量之間的耦合（例如跨層縮放不變性）不在本方法的顯式處理範圍內。

---

## 2. 記號與張量展平

### 2.1 向量化算子

對任意張量 \(\mathbf{X} \in \mathbb{R}^{d_1\times\cdots\times d_p}\)，定義向量化（展平）

\[
\operatorname{vec}(\mathbf{X}) \in \mathbb{R}^{m},\qquad m = \prod_{j=1}^{p} d_j.
\]

同時定義反向映射 \(\operatorname{unvec}(\cdot)\)，將 \(\mathbb{R}^m\) 的向量還原回原張量形狀。

### 2.2 任務向量（delta / task vector）

對每個模型 \(i\in\{1,\ldots,k\}\)，定義該張量的差分：

\[
\mathbf{\Delta}^{(\ell)}_i = \mathbf{W}^{(\ell)}_i - \mathbf{B}^{(\ell)}.
\]

並定義其向量化：

\[
\mathbf{d}^{(\ell)}_i = \operatorname{vec}(\mathbf{\Delta}^{(\ell)}_i) \in \mathbb{R}^{m}.
\]

後續推導中，為避免符號膨脹，省略 \((\ell)\) 角標，理解為「針對單一固定張量」。

---

## 3. 基準合併（Baseline）

給定 per-model 權重 \(w_i\)（由設定檔提供），先定義權重向量：

\[
\mathbf{w} = [w_1,\ldots,w_k]^\top \in \mathbb{R}^{k}.
\]

若啟用 `normalize_weights=true`，則以 \(\sum_i w_i\) 正規化使其和為 1：

\[
\mathbf{w}\;\leftarrow\;\frac{\mathbf{w}}{\sum_{i=1}^{k} w_i}.
\]

定義基準差分（等價於 Task Arithmetic 的逐張量加權和）：

\[
\mathbf{\delta}_0 = \sum_{i=1}^{k} w_i\,\mathbf{d}_i \in \mathbb{R}^{m}.
\]

對應回張量空間：\(\operatorname{unvec}(\mathbf{\delta}_0)\)。

---

## 4. SVD-CSG 的核心構造

### 4.1 差分子空間矩陣

將所有差分向量堆疊成矩陣（以「列向量」方式書寫，便於 Gram 矩陣計算）：

\[
\mathbf{D} =
\begin{bmatrix}
\mathbf{d}_1^\top\\
\vdots\\
\mathbf{d}_k^\top
\end{bmatrix}
\in \mathbb{R}^{k\times m}.
\]

注意：\(k\) 通常遠小於 \(m\)，因此 \(k\times k\) 的小矩陣分解可在逐張量場景中穩定執行。

### 4.2 Gram 矩陣與特徵分解

定義 Gram 矩陣：

\[
\mathbf{G} = \mathbf{D}\,\mathbf{D}^\top \in \mathbb{R}^{k\times k}.
\]

\(\mathbf{G}\) 為半正定對稱矩陣。對其做特徵分解：

\[
\mathbf{G} = \mathbf{V}\,\operatorname{diag}(\lambda_1,\ldots,\lambda_k)\,\mathbf{V}^\top,
\]

其中 \(\mathbf{V}\in\mathbb{R}^{k\times k}\) 正交，\(\lambda_j\ge 0\) 為特徵值。

定義「奇異值」：

\[
\sigma_j = \sqrt{\lambda_j}.
\]

此處的 \(\sigma_j\) 與 \(\mathbf{D}\) 的薄 SVD（thin SVD）之奇異值對應：

\[
\mathbf{D}^\top = \mathbf{U}\,\operatorname{diag}(\sigma_1,\ldots,\sigma_k)\,\mathbf{V}^\top,
\]

其中 \(\mathbf{U}\in\mathbb{R}^{m\times k}\) 具有正交列（\(\mathbf{U}^\top\mathbf{U}=\mathbf{I}\)）。本方法實作上不顯式構造 \(\mathbf{U}\)，而是僅用 \(\mathbf{G}\) 的特徵分解得到 \(\sigma,\mathbf{V}\)。

### 4.3 與常見「逐元素」合併的結構差異

本方法在單一張量 \(\ell\) 內的合併可被視為「先降維到模型數量 \(k\) 的子空間，再在該子空間內進行方向性門控」的流程，與「直接在 \(m\) 維參數空間逐元素決策」的流程不同。

在符號層級，SVD-CSG 的關鍵差異點是：

1. 以 \(\mathbf{G}=\mathbf{D}\mathbf{D}^\top\) 將輸入差分之兩兩內積（互相關）壓縮為 \(k\times k\) 的矩陣，並在該矩陣上做特徵分解獲得 \(\mathbf{V}\) 與 \(\{\sigma_j\}\)。
2. 在 \(\mathbf{V}\) 所張成的 \(k\) 維子空間內，針對每個光譜方向 \(j\) 計算方向共識指標 \(q_j\)，並定義方向性門控 \(g_j\)（第 5 節）。
3. 門控是在「方向」層級施加：每個 \(j\) 對應一個由多模型差分共同誘導的子空間方向，而非對每一個參數元素單獨做符號或大小的判斷。

因此，本方法的抑制行為（suppression）是以「模型差分子空間內的整體方向一致性」作為決策依據，而非以單一元素的符號一致性作為依據。

---

## 5. 光譜座標下的「共識—能量」門控

### 5.1 基準權重在光譜座標的表示

令

\[
\mathbf{z} = \mathbf{V}^\top\mathbf{w} \in \mathbb{R}^{k}.
\]

若以 \(\mathbf{D}^\top\) 的薄 SVD 書寫，則基準差分可表示為：

\[
\mathbf{\delta}_0 = \mathbf{D}^\top\mathbf{w}
            = \mathbf{U}\,\operatorname{diag}(\sigma)\,\mathbf{V}^\top\mathbf{w}
            = \mathbf{U}\,\mathbf{c},
\]

其中定義光譜係數向量

\[
\mathbf{c} = \operatorname{diag}(\sigma)\,\mathbf{z}
          = \sigma \odot \mathbf{z}.
\]

（\(\odot\) 表示逐元素乘法。）

### 5.2 方向性共識指標（CSG 定義 1）

對每個光譜方向 \(j\)，定義一個**加權符號參與比**（weighted signed participation ratio）：

\[
q_j = \frac{\sum_{i=1}^{k} w_i\,V_{i,j}}{\sum_{i=1}^{k} w_i\,|V_{i,j}| + \varepsilon}.
\]

性質：

- \(q_j\in[-1,1]\)（當 \(\varepsilon\to 0\) 且分母非零時）。
- \(|q_j|\) 越接近 1，表示在第 \(j\) 個子空間方向上，各模型在 \(\mathbf{V}\) 的符號/方向較一致；\(|q_j|\) 越小，表示相互抵消或方向分歧。

此定義是本方法用於「在子空間層級評估方向一致性」的核心量。

### 5.3 共識門控（CSG 定義 2）

定義共識門控（consensus gate）：

\[
u_j = (|q_j| + \varepsilon)^{\beta},\qquad \beta\ge 0.
\]

邊界行為：

- \(\beta=0\Rightarrow u_j\approx 1\)（對所有方向近似不抑制）。
- \(\beta\) 增大時，\(|q_j|<1\) 的方向被更強抑制。

### 5.4 奇異值能量強調（CSG 定義 3）

定義奇異值平均

\[
\bar\sigma = \frac{1}{k}\sum_{j=1}^{k}\sigma_j.
\]

定義能量強調因子：

\[
s_j = \left(\frac{\sigma_j}{\bar\sigma + \varepsilon}\right)^{\alpha},\qquad \alpha\in\mathbb{R}.
\]

直觀對應：

- \(\alpha=0\Rightarrow s_j=1\)（不依能量改變方向權重）。
- \(\alpha>0\) 強調較大 \(\sigma_j\) 的方向；\(\alpha<0\) 反向強調較小 \(\sigma_j\) 的方向。

### 5.5 合成門控與光譜係數變換

定義總門控：

\[
g_j = u_j\,s_j.
\]

並定義門控後光譜係數：

\[
\hat c_j = c_j\,g_j.
\]

向量形式：

\[
\hat{\mathbf{c}} = \mathbf{c}\odot\mathbf{g}.
\]

---

## 6. 從光譜係數回到合併差分

### 6.1 以 \(\mathbf{U}\) 表示（概念式）

門控後差分向量：

\[
\mathbf{\delta}_1 = \mathbf{U}\,\hat{\mathbf{c}}.
\]

但在逐張量實作中，通常不希望顯式構造 \(\mathbf{U}\in\mathbb{R}^{m\times k}\)。因此改寫為僅使用 \(\mathbf{D},\mathbf{V},\sigma\)。

### 6.2 僅用 \(\mathbf{D},\mathbf{V},\sigma\) 的可計算形式

由薄 SVD：\(\mathbf{D}^\top = \mathbf{U}\,\operatorname{diag}(\sigma)\,\mathbf{V}^\top\)。右乘 \(\mathbf{V}\) 得：

\[
\mathbf{D}^\top\mathbf{V} = \mathbf{U}\,\operatorname{diag}(\sigma).
\]

若定義

\[
\mathbf{t} = \operatorname{diag}(\sigma)^{-1}\hat{\mathbf{c}},
\]

則

\[
\mathbf{U}\hat{\mathbf{c}}
= \mathbf{U}\,\operatorname{diag}(\sigma)\,\mathbf{t}
= (\mathbf{D}^\top\mathbf{V})\,\mathbf{t}.
\]

因此

\[
\mathbf{\delta}_1 = \mathbf{D}^\top\,\mathbf{a},\qquad
\mathbf{a} = \mathbf{V}\,\mathbf{t}
= \mathbf{V}\,(\hat{\mathbf{c}}\oslash(\sigma+\varepsilon)).
\]

其中 \(\oslash\) 為逐元素除法。

展開回原始 delta 向量：

\[
\mathbf{\delta}_1
= \sum_{i=1}^{k} a_i\,\mathbf{d}_i.
\]

此式說明：**SVD-CSG 的輸出差分仍位於輸入差分的線性張成空間內**，但係數 \(a_i\) 是經由「光譜門控」後反投影得到。

---

## 7. 範數匹配（Norm Matching）與最終合併

### 7.1 範數匹配

定義 L2 範數

\[
n_0 = \|\mathbf{\delta}_0\|_2,\qquad n_1 = \|\mathbf{\delta}_1\|_2.
\]

定義縮放因子

\[
r = \left(\frac{n_0}{n_1+\varepsilon}\right)^{\rho},\qquad \rho\ge 0.
\]

並令

\[
\mathbf{\delta} = r\,\mathbf{\delta}_1.
\]

其中 \(\rho\) 控制匹配強度：

- \(\rho=1\)：使門控後差分的 L2 範數貼近基準差分。
- \(\rho=0\)：不做範數匹配。

### 7.2 最終合併公式

定義全域縮放 \(\lambda\)（對應設定 `lambda`），則該張量合併輸出為：

\[
\mathbf{W}_\star = \mathbf{B} + \lambda\,\operatorname{unvec}(\mathbf{\delta}).
\]

---

## 8. 退化情形與一致性檢查

### 8.1 退化到基準加權和

若取 \(\alpha=0\)、\(\beta=0\)、\(\rho=1\)（且 \(\varepsilon\) 足夠小），則

- \(u_j \approx 1\)
- \(s_j = 1\)
- \(\hat{\mathbf{c}}=\mathbf{c}\)
- \(\mathbf{a}=\mathbf{w}\)
- \(\mathbf{\delta}_1 = \mathbf{\delta}_0\)

因此輸出退化為

\[
\mathbf{W}_\star = \mathbf{B} + \lambda\,\sum_i w_i\,\mathbf{\Delta}_i.
\]

即「Task Arithmetic / delta space 線性加權」。此為本方法的基本一致性檢查。

### 8.2 只有一個模型（k=1）

\(\mathbf{G}\) 為 1×1，\(\mathbf{V}=[1]\)。本方法在此情形等價於對單一差分做可選的縮放與範數匹配。

---

## 9. 參數定義（與 mergekit 實作對照）

在 mergekit 中，本方法名稱為 `svd_csg`。

### 9.1 全域參數（global parameters）

- `normalize_weights`：是否將 per-model `weight` 正規化使其和為 1。
- `lambda`：最終差分縮放 \(\lambda\)。
- `alpha`：奇異值能量強調指數 \(\alpha\)。
- `beta`：共識門控指數 \(\beta\)。
- `rho`：範數匹配指數 \(\rho\)。
- `eps`：\(\varepsilon\)，數值穩定常數。
- `min_singular_value`：下界 \(\sigma\) 的保護值，用於避免除以極小奇異值造成係數爆炸。

### 9.2 per-model 參數（tensor_parameters）

- `weight`：對應 \(w_i\)。

### 9.3 數值穩定性處理（實作對應）

實作中為避免 \(\sigma_j\) 過小導致 \(\hat{\mathbf{c}}\oslash\sigma\) 發散，定義保護奇異值：

\[
\sigma^{\text{safe}}_j = \max(\sigma_j, \sigma_{\min}),\qquad \sigma_{\min}=\texttt{min\_singular\_value}.
\]

並以 \(\sigma^{\text{safe}}\) 取代 \(\sigma\) 進行除法：

\[
\mathbf{a} = \mathbf{V}\,(\hat{\mathbf{c}}\oslash(\sigma^{\text{safe}}+\varepsilon)).
\]

此外，所有內積、Gram 矩陣與係數累積在實作中以 float32 計算，再於輸出階段轉回張量原本 dtype，以減少低精度 dtype（例如 float16/bfloat16）下的分解誤差與累積誤差。

---

## 10. 計算複雜度

對單一張量（元素數 \(m\)，模型數 \(k\)）：

1. 計算 \(k\) 個差分：\(O(km)\)
2. 建立 \(\mathbf{D}\) 並計算 Gram：\(O(k^2 m)\)
3. 分解 \(k\times k\) 對稱矩陣：\(O(k^3)\)
4. 重建差分：\(O(km)\)

由於 \(k\) 通常遠小於 \(m\)，實務上成本主要在 \(O(k^2 m)\) 的 Gram 計算。

---

## 11. mergekit 設定檔範例

以下示例展示用 `svd_csg` 合併多模型（需指定 `base_model`）：

```yaml
merge_method: svd_csg
base_model: some-org/base-model
models:
  - model: some-org/model-a
    parameters:
      weight: 0.45
  - model: some-org/model-b
    parameters:
      weight: 0.35
  - model: some-org/model-c
    parameters:
      weight: 0.20
parameters:
  lambda: 1.0
  alpha: 0.5
  beta: 2.0
  rho: 1.0
  normalize_weights: true
  eps: 1e-8
  min_singular_value: 1e-6
```

---

## 12. 參考資料（框架與相關背景）

本方法的數學定義如上，以下僅列出 mergekit 框架與常見合併背景的參考：

- MergeKit framework：Arcee's MergeKit（arXiv:2403.13257）
- Task Arithmetic：Editing Models with Task Arithmetic（arXiv:2212.04089）
