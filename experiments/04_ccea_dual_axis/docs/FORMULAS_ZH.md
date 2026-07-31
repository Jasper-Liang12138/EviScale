# CCEA 双轴实验核心公式

设来源集合为：

$$
S=\{B,R,K\},
$$

候选来源和证据来源满足：

$$
C\subseteq S,\qquad E\subseteq C,\qquad
k_c=|C|,\qquad k_E=|E|.
$$

合法组合集合：

$$
\Omega_{k_c,k_E}
=
\{(C,E):E\subseteq C,\ |C|=k_c,\ |E|=k_E\}.
$$

组合数量：

$$
|\Omega_{k_c,k_E}|
=
\binom{3}{k_c}\binom{k_c}{k_E}.
$$

在 $1\leq k_E\leq k_c\leq3$ 且不包含 $k_E=0$ 时：

$$
\sum_{k_c=1}^{3}\sum_{k_E=1}^{k_c}
\binom{3}{k_c}\binom{k_c}{k_E}
=19.
$$

第 $i$ 题的 Candidate Set：

$$
\mathcal{A}_i(C)
=
\bigcup_{s\in C,\ a_i^{(s)}\neq\varnothing}
\{a_i^{(s)}\}.
$$

Coverage：

$$
c_i(C)
=
\mathbf{1}[y_i\in\mathcal{A}_i(C)],
$$

$$
\operatorname{Coverage}(C)
=
\frac{1}{N}\sum_{i=1}^{N}c_i(C).
$$

CCEA 最终决策：

$$
\widehat y_i(C,E)
=
D(\mathcal{A}_i(C),\mathcal{E}_i(E)).
$$

Accuracy：

$$
a_i(C,E)
=
\mathbf{1}[\widehat y_i(C,E)=y_i],
$$

$$
\operatorname{Accuracy}(C,E)
=
\frac{1}{N}\sum_{i=1}^{N}a_i(C,E).
$$

Selection Regret：

$$
r_i(C,E)
=
c_i(C)-a_i(C,E),
$$

$$
\operatorname{SelectionRegret}(C,E)
=
\frac{1}{N}\sum_{i=1}^{N}r_i(C,E).
$$

由于最终答案不能超出 Candidate Set：

$$
r_i(C,E)
=
\mathbf{1}[
y_i\in\mathcal{A}_i(C)
\land
\widehat y_i(C,E)\neq y_i
].
$$

核心分解：

$$
\boxed{
\operatorname{Accuracy}
=
\operatorname{Coverage}
-
\operatorname{SelectionRegret}
}.
$$

等价错误分解：

$$
\boxed{
1-\operatorname{Accuracy}
=
(1-\operatorname{Coverage})
+
\operatorname{SelectionRegret}
}.
$$

证据来源受限后的 proposal 集合：

$$
P_i(E)
=
\{p\in P_i:\operatorname{source}(p)\in E\}.
$$

原 Fusion Group $G_{ij}$ 在子集中的剩余成员：

$$
G_{ij}^{(E)}
=
G_{ij}\cap P_i(E).
$$

Evidence Pool：

$$
\mathcal{E}_i(E)
=
\{
\operatorname{canonical}(G_{ij}^{(E)})
:
G_{ij}^{(E)}\neq\varnothing
\}.
$$

Trace-only Clause Verdict 保守重放：

$$
v_{ij}^{(E)}
=
\begin{cases}
v_{ij},
&
D_{ij}\neq\varnothing
\land
D_{ij}\subseteq\operatorname{IDs}(\mathcal{E}_i(E)),
\\
\mathrm{NEI},
&
\text{decisive Evidence 被删除},
\\
v_{ij},
&
v_{ij}=\mathrm{NEI}.
\end{cases}
$$

AND：

$$
T_{\mathrm{AND}}
=
\begin{cases}
\mathrm{CONTRADICTED},&\exists j:t_j=\mathrm{CONTRADICTED},\\
\mathrm{ENTAILED},&\forall j:t_j=\mathrm{ENTAILED},\\
\mathrm{NEI},&\text{otherwise}.
\end{cases}
$$

OR：

$$
T_{\mathrm{OR}}
=
\begin{cases}
\mathrm{ENTAILED},&\exists j:t_j=\mathrm{ENTAILED},\\
\mathrm{CONTRADICTED},&\forall j:t_j=\mathrm{CONTRADICTED},\\
\mathrm{NEI},&\text{otherwise}.
\end{cases}
$$

Macro Average：

$$
\operatorname{Macro}(k_c,k_E)
=
\frac{1}{|\Omega_{k_c,k_E}|}
\sum_{(C,E)\in\Omega_{k_c,k_E}}m(C,E).
$$

Candidate Axis：

$$
\operatorname{Coverage}(1,1)
\rightarrow
\operatorname{Coverage}(2,1)
\rightarrow
\operatorname{Coverage}(3,1).
$$

Evidence Axis：

$$
\operatorname{SelectionRegret}(3,1)
\rightarrow
\operatorname{SelectionRegret}(3,2)
\rightarrow
\operatorname{SelectionRegret}(3,3).
$$

Trace-only 结果：

| 配置 | Coverage | Accuracy | Selection Regret |
|---|---:|---:|---:|
| $(1,1)$ | 71.00% | 71.00% | 0.00% |
| $(2,1)$ | 77.33% | 72.67% | 4.67% |
| $(2,2)$ | 77.33% | 73.00% | 4.33% |
| $(3,1)$ | 80.00% | 72.33% | 7.67% |
| $(3,2)$ | 80.00% | 73.00% | 7.00% |
| $(3,3)$ | 80.00% | 76.00% | 4.00% |

