---
layout: post
title: "一次无偏的 SMC 就够了：把推理时扩展固化进扩散模型"
date: 2026-12-14
permalink: /blog/one-sweep-is-enough/zh/
lang: zh-CN
translation: true
alt:
  url: /blog/one-sweep-is-enough/
  lang: en
  label: "English"
math: true
lead_on_page: false
lead: "推理时扩展用一群粒子把扩散模型引向高奖励，但每次采样都要重新为这群粒子付费。我们只跑一次这样的采样，在它的加权端点上训练，减掉训练流程自身带来的漂移，最后把结果放进一个网络。"
excerpt: "推理时扩展用一群粒子把扩散模型引向高奖励，但每次采样都要重新为这群粒子付费。我们只跑一次这样的采样，在它的加权端点上训练，减掉训练流程自身带来的漂移，最后把结果放进一个网络。"
---

## TL;DR

- **一次 SMC 就是倾斜模型的完整训练集。**奖励倾斜只按端点给采样路径重新加权。所以，把一次无偏 SMC 的加权端点用前向核重新加噪，得到的就是倾斜后路径分布的样本，微调也就变成在这些端点上做普通的去噪训练。训练时不需要 rollout，不需要奖励的梯度，也不需要让梯度反向穿过采样器。
- **在带引导的采样器自己的样本上微调会漂移，而且漂移占了更新的大部分。**完全不加奖励，同一个训练流程就会把 Stable Diffusion v1.5 的 ImageReward 从 −0.26 拉低到 −0.42。沿基座模型的轨迹测量，EBC 更新中可复现的部分约有 750 nats 的路径 KL，单是漂移就约有 700，两者几乎平行。直接放大原始更新，生成的图就不再跟随 prompt。
- **null 控制变量能去掉这个漂移。**我们用同样的方式在不加权的样本上再训练一个网络，然后在噪声空间里把它减掉。训练算力对齐时，修正后的模型比最好的 on-policy 基线在训练 prompt 上高 0.76 ImageReward，在留出 prompt 上高 0.28，三次运行的符号都一致。它还可以蒸馏成单个网络。
{: .tldr}

## 1. 设定与定义

推理时扩展（inference-time scaling）方法，例如 FK steering [3]、TDS [4] 和 URGE [5]，不用训练就能把预训练扩散模型引向高奖励。做法是同时跑 $$N$$ 条轨迹，按奖励加权，再重采样，也就是序贯蒙特卡洛（SMC）。代价是每张图都要 $$N$$ 条轨迹和大量奖励调用，而且跑完什么都没留下，下一张图还得从头来。我们想只跑一次 SMC，把结果留在模型里。

记 $$\mathbb P$$ 为预训练采样器的路径分布：一条链 $$x_T,\dots,x_0$$，从高斯噪声 $$x_T$$ 出发，到样本 $$x_0$$ 结束。它的输出分布，也就是 $$x_0$$ 的分布，记为 $$\hat p$$。采样器由噪声预测 $$\epsilon_\theta(x_t,t)$$ 驱动。使用无分类器引导（classifier-free guidance，CFG）[2] 时，$$\epsilon_\theta$$ 指引导后的组合 $$\epsilon_u+s\,(\epsilon_c-\epsilon_u)$$，其中 $$\epsilon_u$$ 和 $$\epsilon_c$$ 是无条件预测和条件预测。prompt 是每个网络的输入，下文省略不写。

给定奖励 $$r$$ 和强度 $$\lambda$$，目标是倾斜分布 $$q$$，对应的路径分布记为 $$\mathbb Q$$：

$$
q(x_0)\;\propto\;\hat p(x_0)\,e^{\lambda r(x_0)},\qquad
\frac{\mathrm d\mathbb Q}{\mathrm d\mathbb P}=\frac{e^{\lambda r(x_0)}}{Z}.
$$

前向核给样本加噪：$$x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon$$，其中 $$\epsilon\sim\mathcal N(0,I)$$。

**训练流程**（trainer）指一套固定下来的微调流程：LoRA 结构、损失、初始化、训练安排和随机数流都不变。给它一组带权样本，它输出一个网络。我们会用到同一个训练流程的两个输出 $$\epsilon_{\mathrm{EBC}}$$ 和 $$\epsilon_{\mathrm{null}}$$，定义见后文。网络之间的差总是在同一个状态 $$(x_t,t)$$ 上取。

## 2. 一次 SMC 就是完整的训练集

### 2.1 倾斜只作用在端点上

密度 $$\mathrm d\mathbb Q/\mathrm d\mathbb P$$ 只通过端点 $$x_0$$ 依赖于路径。给定端点之后，它就约掉了：

$$
\mathbb Q(\mathrm dx_{1:T}\mid x_0)=\mathbb P(\mathrm dx_{1:T}\mid x_0).
$$

也就是说，给定终点，倾斜后的路径与终止于同一点的基座路径同分布。倾斜后的路径分布因此拆成两个因子，来源各不相同：

$$
\mathbb Q(\mathrm dx_{0:T})=
\class{t-a}{\underbrace{q(\mathrm dx_0)}_{\text{端点：来自 SMC}}}\;
\class{t-c}{\underbrace{\mathbb P(\mathrm dx_{1:T}\mid x_0)}_{\text{桥：来自基座}}}.
$$

奖励只进入第一个因子。所以，只要一个采样器给出的加权粒子对 $$q$$ 是相合的，就能得到整条倾斜路径的样本：先按权重选一个端点，再从桥里抽一个状态。我们只保留端点，因此 SMC 的谱系最后塌缩到少数几个祖先也没有影响。

### 2.2 在加权端点上去噪

如果采样器恰好是其前向加噪过程的时间反转 [6]，桥就是前向核。这时，加噪后的端点就是 $$\mathbb Q$$ 下 $$x_t$$ 的样本。设一次 SMC 的加权端点为 $$\{(x_0^i,w^i)\}$$，倾斜采样器的噪声预测就是下面这个去噪损失的极小点：

$$
\mathcal L_{\mathrm{EBC}}(\phi)=\sum_i w^i\;\mathbb E_{t,\epsilon}\Big\Vert \epsilon_\phi\big(\sqrt{\bar\alpha_t}\,x_0^i+\sqrt{1-\bar\alpha_t}\,\epsilon,\;t\big)-\epsilon\Big\Vert ^2 .
$$

这就是普通的扩散模型训练。训练中不需要 rollout，不需要奖励的梯度，也不需要让梯度反向穿过采样器。奖励只在 SMC 里调用。

这个损失本身不是新的。迭代重要性微调（iterative importance fine-tuning，IIF）[7] 用的是同一个去噪损失，样本来自正在训练的模型并按重要性加权，采样和训练交替进行很多轮。我们的区别在于样本的来源：从基座出发跑一次带重采样的 SMC，推断问题一次解决，之后不再采样。我们把这个流程叫作“端点–桥固化”（Endpoint-Bridge Consolidation，EBC）。下表列出它和后面要比较的微调方法之间的区别。

<div class="table-scroll">
<table class="grid">
<thead>
<tr><th>方法</th><th>在什么上训练</th><th>何时采新样本</th></tr>
</thead>
<tbody>
<tr><td>On-policy：DPOK [8]、RTB [9]、Adjoint Matching [10]</td><td>正在训练的模型的 rollout</td><td>每次更新</td></tr>
<tr><td>IIF [7]</td><td>正在训练的模型的样本，按重要性加权</td><td>每一轮</td></tr>
<tr><td>奖励梯度：ReFL [13]、DRaFT [14]、AlignProp [15]</td><td>奖励本身，其梯度反向穿过采样器的最后一步或全部步骤；目标是最大化 \(r\)，而不是从 \(q\) 采样</td><td>每次更新</td></tr>
<tr><td>RWR [11]、RAFT [12]</td><td>基座的样本，按奖励加权或筛选</td><td>不采</td></tr>
<tr><td>EBC</td><td>从基座出发的一次 SMC 的加权端点</td><td>不采</td></tr>
</tbody>
</table>
</div>

<figure>
<div class="fig-scroll">
<img class="fig-light" src="/images/blog/ebc/fig_sweep-light.svg" alt="三幅图：一次 SMC 的粒子路径，从加权端点出发的前向加噪路径，以及基座与目标的密度。" width="1370" height="410">
<img class="fig-dark" src="/images/blog/ebc/fig_sweep-dark.svg" alt="" width="1370" height="410">
</div>
<figcaption><strong>图 1.</strong> 一次 SMC 的加权端点就足够训练。这是一个一维例子，基座网络是精确的：\(\hat p\) 有两个等重的峰，\(r(x)=x\)，所以 \(q\) 的大部分质量落在右边的峰上。路径从噪声（\(\tau=t/T=1\)）走到样本（\(\tau=0\)）。(a) 一次 SMC。粒子按基座演化，在少数几步重采样（细线处）；灰色是被淘汰的谱系，圆点大小表示端点的权重。(b) 给加权端点加噪，得到 \(\mathcal L_{\mathrm{EBC}}\) 的训练样本对；(a) 里的路径不再使用。(c) 加权端点代表了 \(q\)。</figcaption>
</figure>

以上推导假设采样器是其前向过程的精确反转。下一节讨论这个假设不成立时会发生什么。

## 3. 在自己的样本上微调，为什么会漂移

### 3.1 前向核不是采样器的桥

实际的采样器并不是精确反转。CFG 是最极端的情形：$$s=7.5$$ 时，引导后的预测并不是它所生成的分布在任何噪声水平上的 score。用前向核代替采样器真正的桥，$$\mathcal L_{\mathrm{EBC}}$$ 的极小点就是从 $$q$$ 出发的前向过程的反转。在连续时间下，它的输出分布是 $$q$$，但路径分布不是 $$\mathbb Q$$。

现在令 $$\lambda=0$$。权重全部相等，理想的结果是什么都不变。但这时的极小点是从 $$\hat p$$ 出发的前向加噪的反转，它与采样器相差

$$
\Delta=\epsilon^{\mathrm{fwd}}_{\hat p}-\epsilon_\theta .
$$

$$\Delta$$ 由采样器和损失决定。它与奖励无关，也不是优化没做好：在精确的极小点上，它仍然存在。凡是在模型自己的样本上做去噪微调的方法都会学到它，EBC、IIF、RWR 和 RAFT 都不例外，迭代式的方法每一轮还会再学一遍。在连续时间极限下，$$\Delta$$ 只改变路径，样本仍服从 $$\hat p$$。实际中样本也会变，下面的测试就能看到。

### 3.2 null 测试

null 测试是一个空白对照：把训练流程用在基座不加权的样本上。在引导强度为 7.5 的 Stable Diffusion v1.5 上，训练 prompt 的 ImageReward 从 −0.26 降到 −0.42，留出 prompt 的从 −0.12 降到 −0.50。HPS 分别从 .275 降到 .267、从 .274 降到 .265。

这个变化是有方向的。在中间噪声水平上，引导后噪声预测的变化与引导方向 $$\epsilon_c-\epsilon_u$$ 几乎反平行，余弦为 −0.93 到 −0.97。也就是说，漂移在抵消引导。EBC 自身的变化也带着它：两个变化之间的余弦为 0.8 到 0.95。

### 3.3 测量更新里的漂移

为了比较噪声预测的不同变化 $$u$$，我们用它沿基座轨迹的路径 KL 能量：

$$
\mathcal E(u)=\frac12\sum_t w_t\;\mathbb E_{\mathbb P}\big\Vert u(x_t,t)\big\Vert ^2 ,
$$

其中 $$w_t$$ 是噪声预测在单步均值里的系数与该步标准差之比的平方。把采样器的噪声预测换成 $$\epsilon_\theta+u$$，$$\mathcal E(u)$$ 就是 $$\mathbb P$$ 相对于新路径分布的 KL 散度。设两次训练得到的变化是 $$u$$ 和 $$u'$$，它们的平均能量可以拆成两次共有的部分和单次特有的部分：

$$
\tfrac12\big(\mathcal E(u)+\mathcal E(u')\big)=
\class{t-a}{\underbrace{\tfrac12\langle u,u'\rangle}_{\text{可复现}}}+
\class{t-b}{\underbrace{\tfrac14\Vert u-u'\Vert ^2}_{\text{单次特有}}}.
$$

<div class="table-scroll">
<table class="grid">
<thead>
<tr><th>噪声预测的变化</th><th class="num">能量</th><th class="num">可复现</th><th class="num">单次特有</th></tr>
</thead>
<tbody>
<tr><td>EBC，\(\epsilon_{\mathrm{EBC}}-\epsilon_\theta\)</td><td class="num">875</td><td class="num">749</td><td class="num">126</td></tr>
<tr><td>null，\(\epsilon_{\mathrm{null}}-\epsilon_\theta\)</td><td class="num">742</td><td class="num">698</td><td class="num">44</td></tr>
<tr><td>两者之差，\(\epsilon_{\mathrm{EBC}}-\epsilon_{\mathrm{null}}\)</td><td class="num">182</td><td class="num">15.7</td><td class="num">167</td></tr>
</tbody>
</table>
</div>

单位是 nats，在 8 个训练 prompt 的 96 条基座轨迹上用两次训练测得。EBC 的变化与 null 的变化，可复现部分几乎平行，余弦为 0.99，大小也接近：749 和 698 nats。EBC 能稳定学到的东西，大部分是这个训练流程对任何数据都会做的事。

两者之差的可复现部分是 15.7 nats。我们用重要性采样估计了这些 prompt 上的 $$\mathrm{KL}(\hat p\,\Vert \,q)$$，它等于精确倾斜沿基座路径的能量，结果同样是 15.7 nats。大小相等并不说明方向正确；逐个 prompt 来看，这两个量的相关系数是 0.65。

这里有两点限制。测量的规模很小；而且在单次运行里，两者之差大部分是噪声，182 nats 中有 167 是该次运行特有的。

### 3.4 案例：放大原始更新

考虑采样器 $$\epsilon_\theta+\beta\,(\epsilon_{\mathrm{EBC}}-\epsilon_\theta)$$。$$\beta=1$$ 就是 EBC 本身，它在训练 prompt 上的 ImageReward 是 0.54。到 $$\beta=2$$ 时，CLIP 分数从 0.27 降到 0.17，ImageReward 降到 −1.57：生成的图不再跟随 prompt。

问题不在奖励那一部分。放大后的更新由漂移主导，而漂移在抵消引导；两部分混在同一个网络里，就没法只放大其中一部分。所以要做减法。

## 4. null 控制变量

### 4.1 减掉训练流程

设 $$\epsilon_{\mathrm{null}}$$ 是同一个训练流程在不加权的基座样本上的输出。原始更新可以精确地拆开：

$$
\epsilon_{\mathrm{EBC}}-\epsilon_\theta=
\class{t-a}{\underbrace{\big(\epsilon_{\mathrm{EBC}}-\epsilon_{\mathrm{null}}\big)}_{\text{奖励权重带来的}}}+
\class{t-b}{\underbrace{\big(\epsilon_{\mathrm{null}}-\epsilon_\theta\big)}_{\text{训练流程的漂移}}}.
$$

第二项与 $$\lambda$$ 无关。null 控制变量去掉这一项，采样时用

$$
\epsilon_{\mathrm{cv}}=\epsilon_\theta+\beta\,\big(\epsilon_{\mathrm{EBC}}-\epsilon_{\mathrm{null}}\big),
$$

其中 $$\beta=1$$ 是单纯的修正，$$\beta>1$$ 是沿同一方向的强度旋钮。

倾斜为零时，无论训练到什么程度，这个修正都是精确的。如果两个网络出自同一个训练流程，样本又来自同一个分布，它们之差的均值就是零，对任何 $$\beta$$，修正后的采样器都还是基座。我们在 Stable Diffusion 上用两个独立训练的 null 网络检验了这一点。在噪声空间里取它们的差，基座不变：ImageReward 变化 +0.03，95% 区间为 −0.10 到 0.19，HPS 变化 +0.001。

倾斜不为零时，这个修正不是倾斜采样器的相合估计。两个网络都拟合到最优时，它保留的是前向过程反转的倾斜，再把采样器自身的不自洽 $$\Delta$$ 放回去。由此产生的偏差是倾斜的二阶量，采样器自洽时为零。在一个引导强度为 7.5 的一维模型里，它是 $$\mathrm{KL}(\hat p\,\Vert \,q)$$ 的 0.3% 到 4%。在 Stable Diffusion 上，它被第 3.3 节的训练噪声盖住，我们分辨不出来。

减法必须在噪声空间里做。在权重空间里把两个 LoRA 更新相减，只在一阶上与 $$\epsilon_{\mathrm{cv}}$$ 一致。用两个独立的 null 网络来试，权重空间的减法会让 Stable Diffusion 偏移 814 nats 的路径 KL，并拉低 HPS。

### 4.2 用流形来理解

把基座的输出分布写成一个流形 $$\mathcal M$$（基座模型的图像流形）加上它上面的一个密度。$$q$$ 和 $$\hat p$$ 的支撑相同，所以奖励倾斜不应该离开 $$\mathcal M$$，只应该把 $$\mathcal M$$ 上的密度换成另一个。三个网络都由两部分组成：把噪声带到 $$\mathcal M$$ 上的方式，以及 $$\mathcal M$$ 上的密度。

<div class="table-scroll">
<table class="grid">
<thead>
<tr><th>网络</th><th>训练数据</th><th>到达 \(\mathcal M\) 的方式</th><th>\(\mathcal M\) 上的密度</th></tr>
</thead>
<tbody>
<tr><td>\(\epsilon_\theta\)</td><td>–</td><td>基座的</td><td>\(\hat p\)</td></tr>
<tr><td>\(\epsilon_{\mathrm{null}}\)</td><td>不加权的基座样本</td><td>训练流程的</td><td>\(\hat p\)</td></tr>
<tr><td>\(\epsilon_{\mathrm{EBC}}\)</td><td>加权的 SMC 端点</td><td>训练流程的</td><td>\(q\)</td></tr>
</tbody>
</table>
</div>

$$\epsilon_{\mathrm{EBC}}$$ 和 $$\epsilon_{\mathrm{null}}$$ 只有最后一列不同，所以它们的差近似是沿 $$\mathcal M$$ 朝高奖励方向的移动。$$\epsilon_{\mathrm{EBC}}$$ 和 $$\epsilon_\theta$$ 最后两列都不同，所以它们的差里还带着两种到达方式之间的错配。

<figure>
<div class="fig-scroll">
<img class="fig-light" src="/images/blog/ebc/fig_manifold-light.svg" alt="圆上的四幅图：基座与倾斜后的密度，指向圆外的原始修正，沿圆移动的控制变量修正，以及两者的样本。" width="1370" height="380">
<img class="fig-dark" src="/images/blog/ebc/fig_manifold-dark.svg" alt="" width="1370" height="380">
</div>
<figcaption><strong>图 2.</strong> 原始更新指向流形之外，修正后的更新沿流形移动。这是一个网络精确的二维例子，\(\mathcal M\) 是单位圆，奖励在最右端最大。我们<strong>假设</strong>训练流程拟合的是被标准差 0.1 的噪声模糊过的数据，所以两个微调网络把状态拉向 \(\mathcal M\) 的力度都比基座弱。(a) \(\hat p\) 和 \(q\) 沿 \(\mathcal M\) 的密度。(b, c) 箭头表示噪声水平为 0.17 时各更新移动状态的方向，两图尺度相同。在 \(\mathcal M\) 之外，原始更新背离 \(\mathcal M\)；修正后的更新里两股拉力相互抵消，只剩沿 \(\mathcal M\) 的移动。(d) 只用 \(\epsilon_{\mathrm{EBC}}\) 采样，样本到 \(\mathcal M\) 的平均距离是 0.06；修正后的采样器是 0.001。两者都有 94% 的质量落在右半边，与 \(q\) 一致。</figcaption>
</figure>

这张图只是示意，其中训练流程的误差是假设的。修正后的更新也只在低噪声时沿切向：噪声高时，圆的曲率会让它也带上法向分量。在 Stable Diffusion 上，我们没有测量过法向与切向的拆分。

### 4.3 部署时只用一个网络

$$\epsilon_{\mathrm{cv}}$$ 每步要调用三次网络。我们把它蒸馏进一个 LoRA [17]：先在教师经过的状态上，让学生的引导后预测回归到 $$\epsilon_{\mathrm{cv}}$$，再在学生自己经过的状态上做一轮 DAgger [16]。我们不用“在教师的样本上去噪”的方式蒸馏，那样会把 $$\Delta$$ 带回来。

整个流程共五步。

1. 对每个 prompt，从基座出发跑一次 SMC，保留加权端点；另外抽一批不加权的基座样本。
2. 在加权端点上用 $$\mathcal L_{\mathrm{EBC}}$$ 训练 $$\epsilon_{\mathrm{EBC}}$$。
3. 用同一个训练流程，在不加权的样本上训练 $$\epsilon_{\mathrm{null}}$$。
4. 组合得到 $$\epsilon_{\mathrm{cv}}=\epsilon_\theta+\beta\,(\epsilon_{\mathrm{EBC}}-\epsilon_{\mathrm{null}})$$。
5. 把 $$\epsilon_{\mathrm{cv}}$$ 蒸馏进一个 LoRA。

## 5. 实验

### 5.1 设定

我们沿用 URGE [5] 的设定：Stable Diffusion v1.5 [1]，100 步 DDPM 链，引导强度 7.5，以 ImageReward [13]（IR）为奖励，$$\lambda=10$$，prompt 取自 GenEval [19] 的双物体类别，50 个用于训练，49 个留出。HPS v2 [18] 从不参与优化，用来检查模型有没有钻奖励的空子（reward hacking）。算力以 UNet 前向当量（FE）计。on-policy 基线用的算力是 EBC 的两倍，相当于 EBC 加 null 的成本，学习率经过扫描挑选。

### 5.2 对齐算力的比较

<div class="table-scroll">
<table class="results">
<thead>
<tr><th></th><th>训练</th><th>每步</th><th colspan="2">训练 prompt</th><th colspan="2">留出 prompt</th></tr>
<tr><th>方法</th><th>FE</th><th>UNet</th><th>IR</th><th>HPS</th><th>IR</th><th>HPS</th></tr>
</thead>
<tbody>
<tr><td>SD v1.5（基座）</td><td>–</td><td>1</td><td>−0.26</td><td>.275</td><td>−0.12</td><td>.274</td></tr>
<tr><td>DPOK（2×）</td><td>1.64M</td><td>1</td><td>0.01 <small>± .13</small></td><td>.277</td><td>−0.01 <small>± .07</small></td><td>.276</td></tr>
<tr><td>RTB（2×）</td><td>1.64M</td><td>1</td><td>−0.26 <small>± .03</small></td><td>.276</td><td>−0.12 <small>± .01</small></td><td>.274</td></tr>
<tr><td>Adjoint Matching（2×）</td><td>1.64M</td><td>1</td><td>−0.40 <small>± .38</small></td><td>.272</td><td>−0.29 <small>± .20</small></td><td>.273</td></tr>
<tr><td>RWR</td><td>0.79M</td><td>1</td><td>−0.15 <small>± .08</small></td><td>.268</td><td>−0.36 <small>± .07</small></td><td>.265</td></tr>
<tr><td>RAFT</td><td>0.79M</td><td>1</td><td>−0.15 <small>± .11</small></td><td>.271</td><td>−0.28 <small>± .06</small></td><td>.268</td></tr>
<tr><td>IIF（一次运行）</td><td>0.82M</td><td>1</td><td>−2.04</td><td>.222</td><td>−2.09</td><td>.220</td></tr>
<tr class="sep"><td>null 测试（无倾斜）</td><td>0.79M</td><td>1</td><td>−0.42 <small>± .09</small></td><td>.267</td><td>−0.50 <small>± .08</small></td><td>.265</td></tr>
<tr><td>只用 EBC</td><td>0.82M</td><td>1</td><td>0.54 <small>± .07</small></td><td>.278</td><td>0.02 <small>± .12</small></td><td>.272</td></tr>
<tr class="ours"><td>EBC + null 控制变量（β = 3）</td><td>1.61M</td><td>3</td><td>0.77 <small>± .03</small></td><td>.286</td><td>0.27 <small>± .09</small></td><td>.280</td></tr>
<tr class="ours"><td>蒸馏成一个 LoRA</td><td>1.95M</td><td>1</td><td>0.57 <small>± .10</small></td><td>.285</td><td>0.33 <small>± .13</small></td><td>.282</td></tr>
</tbody>
</table>
</div>

表中是三次训练的均值，IR 附标准差。作为参照，SMC 本身在训练 prompt 上的 IR 是 1.55；基座 4 选 1 取最好的样本是 0.80，16 选 1 是 1.34。

与最好的 on-policy 基线 DPOK 相比，EBC 加 null 控制变量在训练 prompt 上高 0.76 IR，95% 区间为 0.57 到 0.95；在留出 prompt 上高 0.28，区间为 0.07 到 0.49。两组 prompt 上的 HPS 也都更高，三次运行的符号都一致。蒸馏后的学生分别高 0.56 和 0.34。

提升能迁移到新的 prompt，靠的是控制变量。只用 EBC 时，训练 prompt 上有提升，留出 prompt 上仍在基座附近，HPS 还更低。我们实现的 IIF 在这个算力下崩溃了，这一项只跑过一次：它的路径权重退化，每个 prompt 有 8 个样本，有效样本量只剩 1。

这个提升有两点局限。一是图像的多样性下降：同一个训练 prompt 的图像之间，平均 CLIP 距离在蒸馏后的学生上比基座低 15%，在三个网络的版本上低 23%。二是优势在算力效率，不在长期训练的极限：在 MNIST 上的一个较小的实验里，算力加到约十倍时 RTB 会超过 EBC。

### 5.3 只靠放大解释不了这个提升

我们的主要结果用了 $$\beta=3$$，而基线训练完就直接使用。对 DPOK、RTB 和 Adjoint Matching 来说，null 模型就是基座本身，因为 $$\lambda=0$$ 时它们在基座处的梯度为零。所以它们的控制变量就是沿自身更新方向的外推。这补不上差距：同样用 $$\beta=2$$ 或 $$3$$ 放大之后，三者在训练 prompt 上仍比 EBC 加 null 控制变量低 0.38 到 1.62 IR。这项比较只用了一次训练。

### 5.4 同样的修正对其他训练方法也有效

RWR 和 RAFT 用同一个去噪损失，在加权或筛选过的基座样本上微调，所以 null 网络也是它们的对照。不修正时，两者在留出 prompt 上都低于基座。以 $$\beta=2$$ 修正后，留出 prompt 的 IR 在 RWR 上提高 0.44，在 RAFT 上提高 0.26，每次运行都有提高。不过，修正后的模型最后也只是接近基座。修正去掉的是训练流程的漂移，奖励的提升还得来自数据：在训练 prompt 上，EBC 的 SMC 端点比修正后的 RWR 和 RAFT 分别多带来 0.53 和 0.61 IR。

### 5.5 奖励梯度方法靠离开流形换取高奖励

ReFL、DRaFT 和 AlignProp 让奖励的梯度反向穿过采样器。它们要求奖励可微，目标是最大化奖励，而不是从 $$q$$ 采样。在 on-policy 基线的算力下，ReFL 在训练 prompt 上的 IR 达到 1.78，远高于表中所有模型。

我们统计有多少图像落在基座的图像流形上。流形这样估计：在 CLIP 空间里，以同一 prompt 的基座样本为中心取近邻球 [20]。在训练 prompt 上，新抽的基座样本有 79% 落在流形上，EBC 加 null 控制变量的图像有 77%。三种奖励梯度方法在每次运行里都不超过 10%。在相同的 IR 下，它们的 HPS 也低于基座直接从 $$N$$ 个样本里挑最好的所能达到的水平。

<figure class="fig-photo">
<div class="fig-cols" lang="en"><span>a photo of a bench and a sports ball</span><span>a photo of a toothbrush and a snowboard</span><span>a photo of a toaster and an oven</span><span>a photo of a tennis racket and a wine glass</span></div>
<img src="/images/blog/ebc/samples-v2.jpg" alt="四个 prompt 的生成图像，排成三行。" width="1044" height="784">
<figcaption><strong>图 3.</strong> ReFL 画出了两个物体，但画风总是同一种过饱和的样子。挑选的四个训练 prompt 各一张图，prompt 原文写在各列上方。从上到下：Stable Diffusion v1.5；EBC 加 null 控制变量（\(\beta=3\)）；ReFL，算力为 EBC 的两倍。</figcaption>
</figure>

## 6. 三条可以带走的直觉

EBC 只是一个模型上的一个方法。下面三点，换到别的地方应该也用得上。

### 6.1 先不带奖励，把训练流程空跑一遍

微调带来的变化，等于奖励的作用加上训练流程自己的作用，只有空白对照能把两者分开。IIF 带奖励时 IR 落到 −2.04，不带奖励时也落到 −2.01（各只跑过一次），可见让它崩溃的不是奖励。RWR 和 RAFT 在留出 prompt 上低于基座，减掉训练流程自身的漂移之后就不再低于基座（第 5.4 节）。这个对照只多花一次训练，在怪罪奖励或方法之前，值得先做。

同样的比较也解释了强度旋钮为什么有效。出自同一个训练流程的两个网络带着相同的误差，相减时误差抵消，剩下的方向才可以放大。Autoguidance [21] 放大的也是两个网络之差，那里的两个网络是一个模型，以及它的一个更小、训练更少的版本。

### 6.2 Reward hacking 有一部分就是离开流形

在训练 prompt 上，只用 EBC 时有 57% 的图落在基座的图像流形上，加上 null 控制变量后是 80%（两者都测过的那一次运行）。数据和奖励完全相同。在相同的 IR 下，HPS 也从低于基座“$$N$$ 选最优”的水平，变成不低于它。

留在流形上，奖励仍有提升的空间：基座 16 选 1 的 IR 是 1.34，选出的图有 72% 在流形上。离开流形也不保证换来奖励：算力用到 EBC 的一半时，ReFL 的一次运行 IR 只有 −0.65，比基座还低，流形上只剩 2% 的图。

但这只是一部分。ReFL 的奖励并不全是钻空子得来的：图 3 里它确实画出了两个物体。从 $$q$$ 采样本身也不是保险。在较早的一个 CIFAR-10 实验里，奖励含有一个无界的颜色项，SMC 采出来的就是纯色方块。$$q$$ 和 $$\hat p$$ 的支撑相同，但奖励足够强时，它的质量会移到基座几乎从不生成的图像上。

### 6.3 SMC 的样本同时带着形状和分布

一组加权粒子说明了两件事：流形在哪里，以及 $$q$$ 的质量在流形上怎样分布。两部分的大小相差很远。可复现的更新，EBC 有 749 nats，从没见过权重的 null 网络也有 698 nats；两者之差才带着奖励的信息，只有 15.7 nats（第 3.3 节）。把 null 的部分理解为到达 $$\mathcal M$$ 的方式，把差理解为 $$\mathcal M$$ 上的密度，沿用的是第 4.2 节的图景；在 Stable Diffusion 上我们还没有测量过这个拆分。

这个图景也能说明 SMC 塌缩时丢掉了什么。奖励集中在少数几个 mode 上时，有用的粒子很少，重采样不断复制它们，其余的 mode 就消失了。在 CIFAR-10 上，目标由两个类别组成，用 512 个粒子跑一次几乎只剩一类，类别比例的误差是 0.43；用 2048 个粒子，误差是 0.12。活下来的粒子仍然是基座能生成的样本。丢掉的主要是各个 mode 之间的比例，也就是分布，而不是形状。

这提示了一个方向：用大量便宜的不加权样本学形状，把加权样本只花在学分布上。我们还没有试过。

## 参考文献

<ol class="refs">
<li>Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, Björn Ommer. High-Resolution Image Synthesis with Latent Diffusion Models. <a href="https://arxiv.org/abs/2112.10752">arXiv:2112.10752</a>, 2021.</li>
<li>Jonathan Ho, Tim Salimans. Classifier-Free Diffusion Guidance. <a href="https://arxiv.org/abs/2207.12598">arXiv:2207.12598</a>, 2022.</li>
<li>Raghav Singhal, Zachary Horvitz, Ryan Teehan, et al. A General Framework for Inference-time Scaling and Steering of Diffusion Models. <a href="https://arxiv.org/abs/2501.06848">arXiv:2501.06848</a>, 2025.</li>
<li>Luhuan Wu, Brian L. Trippe, Christian A. Naesseth, David M. Blei, John P. Cunningham. Practical and Asymptotically Exact Conditional Sampling in Diffusion Models. <a href="https://arxiv.org/abs/2306.17775">arXiv:2306.17775</a>, 2023.</li>
<li>Chenyang Wang, Weizhong Wang, Yinuo Ren, Jose Blanchet, Yiping Lu. Simple Approximation and Derivative Free Inference-Time Scaling for Diffusion Models via Sequential Monte Carlo on Path Measures. <a href="https://arxiv.org/abs/2605.17850">arXiv:2605.17850</a>, 2026.</li>
<li>Jonathan Ho, Ajay Jain, Pieter Abbeel. Denoising Diffusion Probabilistic Models. <a href="https://arxiv.org/abs/2006.11239">arXiv:2006.11239</a>, 2020.</li>
<li>Alexander Denker, Shreyas Padhy, Francisco Vargas, Johannes Hertrich. Iterative Importance Fine-tuning of Diffusion Models. <a href="https://arxiv.org/abs/2502.04468">arXiv:2502.04468</a>, 2025.</li>
<li>Ying Fan, Olivia Watkins, Yuqing Du, et al. DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models. <a href="https://arxiv.org/abs/2305.16381">arXiv:2305.16381</a>, 2023.</li>
<li>Siddarth Venkatraman, Moksh Jain, Luca Scimeca, et al. Amortizing intractable inference in diffusion models for vision, language, and control. <a href="https://arxiv.org/abs/2405.20971">arXiv:2405.20971</a>, 2024.</li>
<li>Carles Domingo-Enrich, Michal Drozdzal, Brian Karrer, Ricky T. Q. Chen. Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control. <a href="https://arxiv.org/abs/2409.08861">arXiv:2409.08861</a>, 2024.</li>
<li>Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, Sergey Levine. Training Diffusion Models with Reinforcement Learning. <a href="https://arxiv.org/abs/2305.13301">arXiv:2305.13301</a>, 2023. RWR 基线的出处。</li>
<li>Hanze Dong, Wei Xiong, Deepanshu Goyal, et al. RAFT: Reward rAnked FineTuning for Generative Foundation Model Alignment. <a href="https://arxiv.org/abs/2304.06767">arXiv:2304.06767</a>, 2023.</li>
<li>Jiazheng Xu, Xiao Liu, Yuchen Wu, et al. ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation. <a href="https://arxiv.org/abs/2304.05977">arXiv:2304.05977</a>, 2023. 奖励模型和 ReFL 的出处。</li>
<li>Kevin Clark, Paul Vicol, Kevin Swersky, David J. Fleet. Directly Fine-Tuning Diffusion Models on Differentiable Rewards. <a href="https://arxiv.org/abs/2309.17400">arXiv:2309.17400</a>, 2023.</li>
<li>Mihir Prabhudesai, Anirudh Goyal, Deepak Pathak, Katerina Fragkiadaki. Aligning Text-to-Image Diffusion Models with Reward Backpropagation. <a href="https://arxiv.org/abs/2310.03739">arXiv:2310.03739</a>, 2023.</li>
<li>Stéphane Ross, Geoffrey J. Gordon, J. Andrew Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. <a href="https://arxiv.org/abs/1011.0686">arXiv:1011.0686</a>, 2010.</li>
<li>Edward J. Hu, Yelong Shen, Phillip Wallis, et al. LoRA: Low-Rank Adaptation of Large Language Models. <a href="https://arxiv.org/abs/2106.09685">arXiv:2106.09685</a>, 2021.</li>
<li>Xiaoshi Wu, Yiming Hao, Keqiang Sun, et al. Human Preference Score v2: A Solid Benchmark for Evaluating Human Preferences of Text-to-Image Synthesis. <a href="https://arxiv.org/abs/2306.09341">arXiv:2306.09341</a>, 2023.</li>
<li>Dhruba Ghosh, Hanna Hajishirzi, Ludwig Schmidt. GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment. <a href="https://arxiv.org/abs/2310.11513">arXiv:2310.11513</a>, 2023.</li>
<li>Tuomas Kynkäänniemi, Tero Karras, Samuli Laine, Jaakko Lehtinen, Timo Aila. Improved Precision and Recall Metric for Assessing Generative Models. <a href="https://arxiv.org/abs/1904.06991">arXiv:1904.06991</a>, 2019.</li>
<li>Tero Karras, Miika Aittala, Tuomas Kynkäänniemi, Jaakko Lehtinen, Timo Aila, Samuli Laine. Guiding a Diffusion Model with a Bad Version of Itself. <a href="https://arxiv.org/abs/2406.02507">arXiv:2406.02507</a>, 2024.</li>
</ol>
