# Mergekit 所有合併算法範例

本目錄包含 mergekit 支援的所有合併算法的 YAML 配置範例。

## 算法分類總覽

### 一、基礎方法
| 檔案 | 算法 | 說明 | 模型數 |
|------|------|------|--------|
| 01_linear.yaml | `linear` | 線性加權平均 | ≥1 |
| 02_slerp.yaml | `slerp` | 球面線性插值 | =2 |
| 03_passthrough.yaml | `passthrough` | 層直通/拼接 | ≥1 |

### 二、任務算術系列 (需要 base_model)
| 檔案 | 算法 | 稀疏化 | 共識 |
|------|------|--------|------|
| 04_task_arithmetic.yaml | `task_arithmetic` | 無 | 無 |
| 05_ties.yaml | `ties` | magnitude | sum |
| 06_dare_ties.yaml | `dare_ties` | random | sum |
| 07_dare_linear.yaml | `dare_linear` | random | 無 |
| 08_breadcrumbs.yaml | `breadcrumbs` | magnitude_outliers | 無 |
| 09_della.yaml | `della` | della_magprune | sum |

### 三、幾何方法
| 檔案 | 算法 | 特點 | 模型數 |
|------|------|------|--------|
| 10_karcher.yaml | `karcher` | 黎曼均值 | ≥1 |
| 11_model_stock.yaml | `model_stock` | 角度自適應 | ≥3 |
| 12_multislerp.yaml | `multislerp` | 多模型球面插值 | ≥2 |
| 13_nuslerp.yaml | `nuslerp` | 改進的多模型 SLERP | ≥2 |

### 四、能量匹配系列 (新算法)
| 檔案 | 算法 | 數學基礎 | 優化方法 |
|------|------|---------|---------|
| 14_svd_csg.yaml | `svd_csg` | 譜門控 | 特徵分解 |
| 15_ease.yaml | `ease` | 能量收縮 | 解析解 |
| 16_ceres.yaml | `ceres` | 三次正則化 | 牛頓法 |
| 17_cem.yaml | `cem` | 逐參數能量匹配 | 牛頓法 |
| 18_bcem.yaml | `bcem` | 區塊能量匹配 | 牛頓法 |
| 19_orchid.yaml | `orchid` | Hadamard + log-cosh | 牛頓法 |

### 五、穩健聚合系列
| 檔案 | 算法 | 核心技術 | 特點 |
|------|------|---------|------|
| 20_cats.yaml | `cats` | 圓周均值 | 有界影響 |
| 21_house.yaml | `house` | Householder 反射 | 確定性混合 |
| 22_gibbs_tilt.yaml | `gibbs_tilt` | Gibbs 重加權 | 自適應選擇 |
| 23_sce.yaml | `sce` | 符號共識 | 方差加權 |
| 24_nearswap.yaml | `nearswap` | 差異敏感 | 保守交換 |
| 25_arcee_fusion.yaml | `arcee_fusion` | Arcee 專有 | - |

---

## 數學公式速查

### 線性合併
```
θ_out = Σ w_i θ_i
```

### 任務算術
```
θ_out = θ_base + Σ w_i (θ_i - θ_base)
```

### SLERP
```
θ_out = sin((1-t)Ω)/sin(Ω) · θ_0 + sin(tΩ)/sin(Ω) · θ_1
```

### EASE
```
S_b = max((A_b - B_b)/(1 - Σw_i²), 0)
δ_b = μ_b · (S_b / A_b)^(η/2)
```

### CERES
```
J(α) = A_b(α-1)² + λ(α²A_b - S_b)²
三次方程: 2λA_b α³ + (1-2λS_b)α - 1 = 0
```

### ORCHID
```
y_i = H(s ⊙ x_i) / √B
min Σ w_i (1/β) log cosh(β(y - y_i))
```

### CATS
```
θ = arctan(x / τ)
θ* = atan2(Σ w_i sin θ_i, Σ w_i cos θ_i)
x* = τ tan(θ*)
```

---

## 使用方法

```bash
# 基本用法
mergekit-yaml config.yaml output_dir

# 常用選項
mergekit-yaml config.yaml output_dir \
  --cuda \                    # 使用 GPU
  --lazy-unpickle \           # 懶加載節省記憶體
  --low-cpu-memory            # 低記憶體模式
```

## 選擇建議

| 場景 | 推薦算法 |
|------|---------|
| 快速合併 | `linear` |
| 兩模型插值 | `slerp`, `nearswap` |
| 多模型通用 | `ties`, `dare_ties` |
| 抵抗干擾 | `cats`, `orchid`, `house` |
| 能量保持 | `ease`, `ceres`, `bcem` |
| 譜分析 | `svd_csg` |
| 幾何平均 | `karcher`, `model_stock` |
| 層堆疊 | `passthrough` |
