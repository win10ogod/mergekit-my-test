# CERES & EASE：原創合併算法說明書（zh-TW）

本文檔描述兩個全新設計、可直接在 mergekit 中使用的 **資料無關（data-free）** 權重合併算法：

- **EASE**：Energy–Agreement Shrinkage Estimator（能量–一致性收縮估計）
- **CERES**：Cubic Energy-Regularized Ensemble Shrinkage（立方能量正則化集成收縮）

同時，本壓縮包亦包含先前已加入的比較基線方法（ORCHID、CATS、GIBBS_TILT、HOUSE、SVD_CSG、CEM、BCEM），便於橫向對比。

---

## 1. 問題設定與記號

針對單一權重張量（可是一維、二維或更高階張量），設：

- 基底（base）權重：  
  \[
  \mathbf{B}\in\mathbb{R}^{d_1\times\cdots\times d_k}
  \]
- 待合併的第 \(i\) 個模型權重：  
  \[
  \mathbf{T}_i
  \]
- 對應的權重（merge 權重）：  
  \[
  w_i\ge 0,\qquad \sum_{i=1}^{m}w_i=1
  \]

定義「相對於 base 的 delta」：
\[
\Delta_i \triangleq \mathbf{T}_i-\mathbf{B}
\]

合併的輸出權重為：
\[
\mathbf{O}\triangleq \mathbf{B}+\delta
\]
其中 \(\delta\) 是合併後的 delta。

---

## 2. 形狀不一致（shape mismatch）的處理規則

### 2.1 共同前綴子張量（common-submatrix / common-subtensor）

若 \(\mathbf{T}_i\) 與 \(\mathbf{B}\) 的 shape 不一致，本實作採取**保守且不改架構**的策略：

- 設每個維度的可重疊長度為
  \[
  s_j=\min\bigl(\mathrm{shape}(\mathbf{B})_j,\ \mathrm{shape}(\mathbf{T}_i)_j\bigr)
  \]
- 定義切片（prefix slice）
  \[
  \mathcal{S}=\{0{:}s_1\}\times\cdots\times\{0{:}s_k\}
  \]

僅在 \(\mathcal{S}\) 上計算 delta：
\[
(\Delta_i)_{\mathcal{S}}=(\mathbf{T}_i)_{\mathcal{S}}-(\mathbf{B})_{\mathcal{S}}
\]

\(\mathcal{S}\) 之外視為 **零 delta**（即輸出維持 base 原值）：
\[
(\Delta_i)_{\neg\mathcal{S}}=\mathbf{0}
\]

因此輸出張量永遠與 base 同 shape，且不會產生警告訊息（預設靜默）。

### 2.2 為什麼選擇這個規則

- **不做任何上採樣／下採樣／插值**：避免引入額外假設。
- **最大限度保留可對齊部分**：在架構不同或頭數（head）不同時，仍可在重疊區域做穩健融合。
- **輸出架構嚴格等同 base**：避免生成無法載入的 checkpoint。

---

## 3. EASE：Energy–Agreement Shrinkage Estimator

### 3.1 設計動機

多模型合併時，常見失敗型態不是「平均不準」，而是 **不同模型 delta 的互相干擾**。EASE 的核心是：

1. 先取加權平均 delta（保留共同方向）  
2. 再用「跨模型一致性（agreement）」估計共同訊號能量  
3. 將平均 delta 依照該共同能量做**收縮（shrinkage）**，降低干擾能量

### 3.2 以 block 為單位的估計

將向量化後的 delta 拆成 blocks（每個 block 含 \(B\) 個參數）。針對 block \(b\)：

- 加權平均：
  \[
  \mu_b \triangleq \sum_{i=1}^{m} w_i\,\Delta_{i,b}
  \]
- 其能量：
  \[
  A_b\triangleq\|\mu_b\|_2^2
  \]
- 權重平方加權的能量和：
  \[
  B_b\triangleq\sum_{i=1}^{m} w_i^2\,\|\Delta_{i,b}\|_2^2
  \]
- 權重平方和：
  \[
  c\triangleq\sum_{i=1}^{m} w_i^2
  \]

### 3.3 一致性能量估計（shared energy）

利用二次矩恆等式（加權內積展開）：
\[
\Bigl\|\sum_i w_i\Delta_{i,b}\Bigr\|_2^2
=\sum_i w_i^2\|\Delta_{i,b}\|_2^2
+2\sum_{i<j}w_iw_j\langle\Delta_{i,b},\Delta_{j,b}\rangle
\]

因此：
\[
A_b-B_b=2\sum_{i<j}w_iw_j\langle\Delta_{i,b},\Delta_{j,b}\rangle
\]

又因
\[
\sum_{i<j}w_iw_j=\frac{1-c}{2}
\]
可構造「跨模型一致」的能量估計（取非負以穩健化）：
\[
S_b \triangleq \max\Bigl(\frac{A_b-B_b}{1-c},\,0\Bigr)
\]

直觀解釋：

- 若各模型 delta **高度一致**：內積多為正，\(S_b\approx A_b\)，縮放接近 1
- 若各模型 delta **高度衝突**：內積大量抵消，\(A_b\) 很小、\(B_b\) 仍大，則 \(S_b\to 0\)

### 3.4 EASE 的輸出公式

EASE 直接以共同能量比率收縮平均向量：
\[
\delta_b=\mu_b\cdot\Bigl(\frac{S_b}{A_b+\varepsilon}\Bigr)^{\eta/2}
\]
其中：

- \(\eta\in[0,1]\) 是收縮強度（\(\eta=0\) 等同純平均）
- \(\varepsilon\) 是數值穩定項

此外，實作提供 `max_scale`（預設 1.0）避免「放大」平均 delta。

### 3.5 EASE 的驗算（必要邊界情形）

1. **所有模型 delta 完全相同**：  
   \(\Delta_{i,b}=s_b\Rightarrow \mu_b=s_b\)，且
   \[
   A_b=\|s_b\|^2,\quad B_b=c\|s_b\|^2,\quad S_b=\|s_b\|^2
   \Rightarrow \delta_b=s_b
   \]

2. **delta 僅為互不相關的雜訊**（均值近 0）：  
   \(\mu_b\approx 0\Rightarrow A_b\approx 0\)，  
   且 \(B_b>0\)，因此 \(S_b\to 0\Rightarrow \delta_b\to 0\)。輸出趨近 base。

3. **兩模型互為相反向**（強烈衝突）：  
   若 \(w_1=w_2=\tfrac12\)、\(\Delta_{2,b}=-\Delta_{1,b}\)，則 \(\mu_b=0\Rightarrow \delta_b=0\)。

---

## 4. CERES：Cubic Energy-Regularized Ensemble Shrinkage

### 4.1 CERES 與 EASE 的差異

EASE 使用明確的比率式縮放。CERES 進一步引入「能量正則化」的懲罰項，令縮放係數 \(\alpha_b\) 來自一個 **可推導的最佳化問題**，其一階條件會導出 **立方方程**。

CERES 的設計重點：

- 保留 EASE 的「一致性能量估計」 \(S_b\)
- 但縮放係數由「同時貼近平均、同時貼近共同能量」的原則自動決定

### 4.2 CERES 的 blockwise 目標函數

對每個 block \(b\)，令輸出 delta 為 \(\delta_b=\alpha_b\mu_b\)（只縮放方向，不旋轉）並定義：

\[
J_b(\alpha)
= A_b(\alpha-1)^2
+\lambda(\alpha^2A_b-S_b)^2,\qquad \lambda\ge 0
\]

兩項意義：

1. \(A_b(\alpha-1)^2\)：偏離純平均的代價  
2. \(\lambda(\alpha^2A_b-S_b)^2\)：輸出能量偏離「共同能量估計」的代價

### 4.3 立方方程的推導

對 \(\alpha\) 微分並令其為 0：

\[
\frac{dJ_b}{d\alpha}
=2A_b(\alpha-1)
+4\lambda A_b\alpha(\alpha^2A_b-S_b)=0
\]

在 \(A_b>0\) 下除以 \(2A_b\)：

\[
(\alpha-1)+2\lambda\alpha(\alpha^2A_b-S_b)=0
\]

整理為無二次項的立方方程：

\[
2\lambda A_b\alpha^3+(1-2\lambda S_b)\alpha-1=0
\]

CERES 在實作中以向量化 Newton 迭代（`newton_steps` 預設 6）求得每個 block 的非負根，並用 `max_scale`（預設 1.0）避免放大。

### 4.4 CERES 的邊界檢查

- \(\lambda=0\)：方程退化為 \(\alpha=1\)，CERES = 加權平均  
- 若 \(S_b\to 0\)（強衝突）：\(\alpha_b\) 會被壓到接近 0，使輸出趨近 base  
- 若 \(S_b\approx A_b\)（高一致）：\(\alpha_b\) 會趨近 1（甚至在未限制下可略大於 1，但預設 clamp）

---

## 5. 新穎性主張（可檢驗的差異點）

以下主張針對「算法結構」與「推導路徑」的可比對差異：

1. **EASE 的 shared-energy 估計式 \(S_b=\max((A_b-B_b)/(1-c),0)\)**  
   - 其使用的是「加權平均能量」與「權重平方能量」之差，並以 \((1-c)\) 正規化，直接對應跨模型內積（agreement）項。  
   - 常見合併法（如 delta 平均、sign-consensus、trim 等）通常不會出現這個特定的能量分解與正規化結構。

2. **CERES 的立方方程來源於特定的能量正則化目標 \(J_b(\alpha)\)**  
   - 以「同時貼近平均、同時貼近共享能量」的雙項平方懲罰構成，並在 block 層級導出無二次項立方方程。  
   - 這使 CERES 的縮放係數不是任意 heuristic，而是由可重現的一階最適條件決定。

> 注意：本文檔提供的是「結構性差異」與「推導的自洽性」。是否能在任何文獻中找到完全相同的封閉形式，理論上無法被有限時間的檢索絕對證明；但本設計刻意採用了「agreement energy + cubic penalty」的組合以最大化形式上的獨特性。

---

## 6. mergekit 使用方式（YAML 範例）

### 6.1 使用 EASE

```yaml
merge_method: ease
base_model: /path/to/base
models:
  - model: /path/to/modelA
    parameters: { weight: 0.5 }
  - model: /path/to/modelB
    parameters: { weight: 0.5 }

parameters:
  block_size: 256
  eta: 1.0
  max_scale: 1.0
  eps: 1e-8
```

### 6.2 使用 CERES

```yaml
merge_method: ceres
base_model: /path/to/base
models:
  - model: /path/to/modelA
    parameters: { weight: 0.5 }
  - model: /path/to/modelB
    parameters: { weight: 0.5 }

parameters:
  block_size: 256
  lam: 0.25
  newton_steps: 6
  max_scale: 1.0
  eps: 1e-8
```

---

## 7. 實作位置（程式碼）

本壓縮包中新增/更新的檔案位置：

- `mergekit/merge_methods/ease.py`
- `mergekit/merge_methods/ceres.py`
- `mergekit/merge_methods/shape_utils.py`（預設靜默的 common-submatrix）
- `mergekit/merge_methods/__init__.py`（註冊匯入）

---

## 8. 既有比較基線（簡述）

這些方法一併保留在壓縮包中，便於對比：

- `orchid`：以快速正交混合 + 穩健統計聚合為核心
- `cats`：角度（phase）聚合與幅度分離的平滑合併
- `gibbs_tilt`：以溫度參數控制的重加權聚合
- `house`：基於 Householder 反射構造的方向一致性聚合
- `svd_csg`：以小尺度（模型數）Gram 結構提取的低秩共識
- `cem / bcem`：矩匹配（含 block 版本）式的能量一致化合併

CERES/EASE 的目標是提供更「理論可推導、形式更獨特、且對衝突更敏感」的主算法選項。

