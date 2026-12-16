---
layout: post
title: "One unbiased sweep is enough: consolidating inference-time scaling into a diffusion model"
date: 2026-12-14
permalink: /blog/one-sweep-is-enough/
math: true
alt:
  url: /blog/one-sweep-is-enough/zh/
  lang: zh-CN
  label: "中文版"
lead_on_page: false
lead: "Inference-time scaling steers a diffusion model toward a reward with an ensemble of particles, and pays for the ensemble again at every sample. We train on the weighted endpoints of a single such sweep, remove the drift that the trainer adds, and put the result into one network."
excerpt: "Inference-time scaling steers a diffusion model toward a reward with an ensemble of particles, and pays for the ensemble again at every sample. We train on the weighted endpoints of a single such sweep, remove the drift that the trainer adds, and put the result into one network."
---

## TL;DR

- **One SMC sweep is a complete training set for the tilted model.** A reward tilt reweights sampling paths by their endpoint only. The weighted endpoints of one unbiased sweep, noised again by the forward kernel, are therefore draws of the tilted path law, and fine-tuning reduces to ordinary denoising on them. Training uses no rollouts, no reward gradient and no backpropagation through the sampler.
- **Fine-tuning a guided sampler on its own samples drifts, and the drift dominates the update.** With no reward at all, the same trainer lowers ImageReward on Stable Diffusion v1.5 from −0.26 to −0.42. Along base trajectories, the reproducible part of EBC's update has about 750 nats of path KL, and the drift alone has about 700, almost parallel to it. Amplifying the raw update loses the prompt.
- **A null control variate removes the drift.** We train a second network in the same way on unweighted samples and subtract it in noise space. At matched training compute, the corrected model is ahead of the best on-policy baseline by 0.76 ImageReward on the training prompts and by 0.28 on held-out prompts, with the same sign in each of three runs, and it distills into a single network.
{: .tldr}

## 1. Setting and Definitions

Inference-time scaling methods such as FK steering [3], TDS [4] and URGE [5] steer a pretrained diffusion model toward a reward without training. They run $$N$$ trajectories of the model, weight them by the reward and resample them, which is sequential Monte Carlo (SMC). Every image then costs $$N$$ trajectories and many reward calls, and nothing is kept for the next image. We want to run SMC once and keep the result in the model.

We write $$\mathbb P$$ for the path law of the pretrained sampler: a chain $$x_T,\dots,x_0$$ that starts from Gaussian noise $$x_T$$ and ends at the sample $$x_0$$. Its output law, the law of $$x_0$$, is $$\hat p$$. The sampler is driven by a noise prediction $$\epsilon_\theta(x_t,t)$$. With classifier-free guidance [2], $$\epsilon_\theta$$ is the guided combination $$\epsilon_u+s\,(\epsilon_c-\epsilon_u)$$ of the unconditional and conditional predictions. The prompt is an argument of every network and is omitted.

Given a reward $$r$$ and a strength $$\lambda$$, the target is the tilted law $$q$$, with path law $$\mathbb Q$$:

$$
q(x_0)\;\propto\;\hat p(x_0)\,e^{\lambda r(x_0)},\qquad
\frac{\mathrm d\mathbb Q}{\mathrm d\mathbb P}=\frac{e^{\lambda r(x_0)}}{Z}.
$$

The forward kernel noises a sample, $$x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon$$ with $$\epsilon\sim\mathcal N(0,I)$$.

A *trainer* is a fixed fine-tuning procedure: one LoRA architecture, loss, initialization, schedule and stream of random numbers. It maps a weighted set of samples to a network. We use two outputs of one trainer, $$\epsilon_{\mathrm{EBC}}$$ and $$\epsilon_{\mathrm{null}}$$, defined below. Differences of networks are always taken at the same state $$(x_t,t)$$.

## 2. One Sweep Is a Complete Training Set

### 2.1 The Tilt Acts Only on the Endpoint

The density $$\mathrm d\mathbb Q/\mathrm d\mathbb P$$ depends on a path only through its endpoint $$x_0$$. Conditioning on the endpoint cancels it:

$$
\mathbb Q(\mathrm dx_{1:T}\mid x_0)=\mathbb P(\mathrm dx_{1:T}\mid x_0).
$$

A tilted path, given where it ends, is distributed like a base path that ends there. The tilted path law therefore factorizes into two parts with different sources:

$$
\mathbb Q(\mathrm dx_{0:T})=
\class{t-a}{\underbrace{q(\mathrm dx_0)}_{\text{endpoint: from SMC}}}\;
\class{t-c}{\underbrace{\mathbb P(\mathrm dx_{1:T}\mid x_0)}_{\text{bridge: from the base}}}.
$$

The reward enters only the first factor. Any sampler that returns weighted particles consistent for $$q$$ therefore yields draws of whole tilted paths: pick an endpoint by its weight, then draw a state from the bridge. Only endpoints are kept, so it does not matter that the lineages of an SMC sweep collapse onto a few ancestors.

### 2.2 Denoising on the Weighted Endpoints

For a sampler that is the exact time reversal of its forward noising process [6], the bridge is the forward kernel. A noised endpoint is then a draw of $$x_t$$ under $$\mathbb Q$$, and the noise prediction of the tilted sampler minimizes the denoising loss on the weighted endpoints $$\{(x_0^i,w^i)\}$$ of one sweep:

$$
\mathcal L_{\mathrm{EBC}}(\phi)=\sum_i w^i\;\mathbb E_{t,\epsilon}\Big\Vert \epsilon_\phi\big(\sqrt{\bar\alpha_t}\,x_0^i+\sqrt{1-\bar\alpha_t}\,\epsilon,\;t\big)-\epsilon\Big\Vert ^2 .
$$

This is ordinary diffusion training. It needs no rollout during training, no reward gradient and no backpropagation through the sampler. The reward is called only inside the sweep.

The loss itself is not new. Iterative importance fine-tuning (IIF) [7] trains with the same denoising loss on importance-weighted samples of the model being trained, and alternates sampling and training for many rounds. The difference here is the source of the samples. One SMC sweep from the base, with resampling, solves the inference problem once, and nothing is sampled again. We call the procedure Endpoint-Bridge Consolidation (EBC). The table places it among the fine-tuning methods we compare with.

<div class="table-scroll">
<table class="grid">
<thead>
<tr><th>Family</th><th>Trains on</th><th>New samples during training</th></tr>
</thead>
<tbody>
<tr><td>On-policy: DPOK [8], RTB [9], Adjoint Matching [10]</td><td>rollouts of the model being trained</td><td>at every update</td></tr>
<tr><td>IIF [7]</td><td>importance-weighted samples of the model being trained</td><td>at every round</td></tr>
<tr><td>Reward gradient: ReFL [13], DRaFT [14], AlignProp [15]</td><td>the reward, backpropagated through the last or all steps of the sampler; maximizes \(r\) rather than sampling \(q\)</td><td>at every update</td></tr>
<tr><td>RWR [11], RAFT [12]</td><td>reward-weighted or reward-selected samples of the base</td><td>none</td></tr>
<tr><td>EBC</td><td>weighted endpoints of one SMC sweep from the base</td><td>none</td></tr>
</tbody>
</table>
</div>

<figure>
<div class="fig-scroll">
<img class="fig-light" src="/images/blog/ebc/fig_sweep-light.svg" alt="Three panels: particle paths of one SMC sweep, forward noising paths from its weighted endpoints, and the base and target densities." width="1370" height="410">
<img class="fig-dark" src="/images/blog/ebc/fig_sweep-dark.svg" alt="" width="1370" height="410">
</div>
<figcaption><strong>Figure 1.</strong> The weighted endpoints of one sweep are enough to train on. A one-dimensional example with an exact base network: \(\hat p\) has two equal modes and \(r(x)=x\), so \(q\) puts most of its mass on the right mode. Paths run from noise (\(\tau=t/T=1\)) down to the sample (\(\tau=0\)). (a) One SMC sweep. The particles follow the base and are resampled at a few steps (thin lines); gray lineages die out, and dot size is the weight of an endpoint. (b) Noising the weighted endpoints gives the training pairs of \(\mathcal L_{\mathrm{EBC}}\). The paths in (a) are not used. (c) The weighted endpoints represent \(q\).</figcaption>
</figure>

The argument assumed that the sampler is the exact reversal of its forward process. The next section is about what happens when it is not.

## 3. When Fine-Tuning on Your Own Samples Drifts

### 3.1 The Forward Kernel Is Not the Sampler's Bridge

Real samplers are not exact reversals. Classifier-free guidance is the extreme case: the guided prediction with $$s=7.5$$ is not the score of any noised marginal of the law it generates. With the forward kernel in place of the sampler's bridge, the minimizer of $$\mathcal L_{\mathrm{EBC}}$$ is the reversal of the forward process started at $$q$$. In continuous time its output law is $$q$$. Its path law is not $$\mathbb Q$$.

Now set $$\lambda=0$$. The weights are uniform, and the ideal outcome is no change. The minimizer is instead the reversal of forward noising started at $$\hat p$$, which differs from the sampler by

$$
\Delta=\epsilon^{\mathrm{fwd}}_{\hat p}-\epsilon_\theta .
$$

$$\Delta$$ is a property of the sampler and of the loss. It does not come from the reward, and it is not an optimization failure: it is present at the exact minimizer. Every method that fine-tunes by denoising on a model's own samples learns it, including EBC, IIF, RWR and RAFT, and an iterative method learns it again in every round. In the continuous-time limit $$\Delta$$ changes the paths and leaves the samples at $$\hat p$$. In practice the samples change as well, as the next test shows.

### 3.2 The Null Test

The null test runs the trainer on unweighted samples of the base. On Stable Diffusion v1.5 with guidance 7.5, it lowers ImageReward from −0.26 to −0.42 on the training prompts and from −0.12 to −0.50 on held-out prompts. HPS falls from .275 to .267 and from .274 to .265.

The change has a direction. At intermediate noise levels, the change of the guided noise prediction is almost anti-parallel to the guidance direction $$\epsilon_c-\epsilon_u$$, with cosine −0.93 to −0.97. The drift acts against guidance. EBC's own change shares it: the cosine between the two changes is 0.8 to 0.95.

### 3.3 Measuring the Drift Inside the Update

To compare changes $$u$$ of the noise prediction, we use their path-KL energy along base trajectories,

$$
\mathcal E(u)=\frac12\sum_t w_t\;\mathbb E_{\mathbb P}\big\Vert u(x_t,t)\big\Vert ^2 ,
$$

where $$w_t$$ is the squared ratio of the noise prediction's coefficient in the step mean to the step's standard deviation. $$\mathcal E(u)$$ is the KL divergence from $$\mathbb P$$ to the path law of the sampler with prediction $$\epsilon_\theta+u$$. For two training runs with changes $$u$$ and $$u'$$, the mean energy splits into a part that both runs share and a part that is specific to a run:

$$
\tfrac12\big(\mathcal E(u)+\mathcal E(u')\big)=
\class{t-a}{\underbrace{\tfrac12\langle u,u'\rangle}_{\text{reproducible}}}+
\class{t-b}{\underbrace{\tfrac14\Vert u-u'\Vert ^2}_{\text{run-specific}}}.
$$

<div class="table-scroll">
<table class="grid">
<thead>
<tr><th>Change of the noise prediction</th><th class="num">Energy</th><th class="num">Reproducible</th><th class="num">Run-specific</th></tr>
</thead>
<tbody>
<tr><td>EBC, \(\epsilon_{\mathrm{EBC}}-\epsilon_\theta\)</td><td class="num">875</td><td class="num">749</td><td class="num">126</td></tr>
<tr><td>Null, \(\epsilon_{\mathrm{null}}-\epsilon_\theta\)</td><td class="num">742</td><td class="num">698</td><td class="num">44</td></tr>
<tr><td>Difference, \(\epsilon_{\mathrm{EBC}}-\epsilon_{\mathrm{null}}\)</td><td class="num">182</td><td class="num">15.7</td><td class="num">167</td></tr>
</tbody>
</table>
</div>

The numbers are in nats, measured on 96 base trajectories of 8 training prompts with two training runs. The reproducible parts of the EBC change and of the null change are almost parallel, with cosine 0.99, and they are of nearly the same size: 749 and 698 nats. What EBC learns reproducibly is mostly what the trainer does to any data.

The reproducible part of the difference has 15.7 nats. Our importance-sampling estimate of $$\mathrm{KL}(\hat p\,\Vert \,q)$$ on these prompts, which is the energy of the exact tilt along base paths, is also 15.7 nats. Equal size does not show that the direction is right; across prompts the two quantities have correlation 0.65.

Two limits apply. The measurement is small. And in a single run the difference is mostly noise: 167 of its 182 nats are specific to the run.

### 3.4 A Case Study: Amplifying the Raw Update

Consider the sampler $$\epsilon_\theta+\beta\,(\epsilon_{\mathrm{EBC}}-\epsilon_\theta)$$. At $$\beta=1$$ it is EBC itself, which reaches an ImageReward of 0.54 on the training prompts. At $$\beta=2$$ the CLIP score falls from 0.27 to 0.17 and ImageReward to −1.57: the images no longer follow the prompt.

The reward's part of the update is not at fault. The amplified update is dominated by the drift, which acts against guidance, and the two parts cannot be amplified separately while they sit in one network. That is the reason to subtract.

## 4. The Null Control Variate

### 4.1 Subtracting the Trainer

Let $$\epsilon_{\mathrm{null}}$$ be the output of the same trainer on unweighted base samples. The raw update splits exactly:

$$
\epsilon_{\mathrm{EBC}}-\epsilon_\theta=
\class{t-a}{\underbrace{\big(\epsilon_{\mathrm{EBC}}-\epsilon_{\mathrm{null}}\big)}_{\text{what the reward weights add}}}+
\class{t-b}{\underbrace{\big(\epsilon_{\mathrm{null}}-\epsilon_\theta\big)}_{\text{the trainer's drift}}}.
$$

The second term does not depend on $$\lambda$$. The null control variate drops it and samples with

$$
\epsilon_{\mathrm{cv}}=\epsilon_\theta+\beta\,\big(\epsilon_{\mathrm{EBC}}-\epsilon_{\mathrm{null}}\big),
$$

where $$\beta=1$$ is the plain correction and $$\beta>1$$ is a strength knob along the same direction.

At zero tilt the correction is exact for any state of training. If both networks come from the same trainer and from samples of the same law, their difference has mean zero, and the corrected sampler is the base for every $$\beta$$. We checked this on Stable Diffusion with two independently trained null networks. Their noise-space difference leaves the base unchanged: ImageReward moves by +0.03, with 95% interval −0.10 to 0.19, and HPS by +0.001.

At nonzero tilt the correction is not a consistent estimator of the tilted sampler. At the optimum of both fits it keeps the tilt of the forward-process reversal and puts the sampler's own inconsistency $$\Delta$$ back on top of it. The resulting bias is second order in the tilt and vanishes for a self-consistent sampler. In a one-dimensional model of guidance 7.5 it is 0.3% to 4% of $$\mathrm{KL}(\hat p\,\Vert \,q)$$. On Stable Diffusion we cannot resolve it under the training noise of Section 3.3.

The subtraction has to be taken in noise space. Subtracting the two LoRA updates in weight space agrees with $$\epsilon_{\mathrm{cv}}$$ only to first order. With two independent null networks it moves Stable Diffusion by 814 nats of path KL and lowers HPS.

### 4.2 A Manifold Picture

Write the base's output law as a manifold $$\mathcal M$$, the base model's image manifold, and a density on it. A reward tilt should not leave $$\mathcal M$$. It should only move the density to another one on $$\mathcal M$$, since $$q$$ has the same support as $$\hat p$$. Each of the three networks combines a way of carrying noise onto $$\mathcal M$$ with a density on it:

<div class="table-scroll">
<table class="grid">
<thead>
<tr><th>Network</th><th>Trained on</th><th>Way onto \(\mathcal M\)</th><th>Density on \(\mathcal M\)</th></tr>
</thead>
<tbody>
<tr><td>\(\epsilon_\theta\)</td><td>–</td><td>the base's</td><td>\(\hat p\)</td></tr>
<tr><td>\(\epsilon_{\mathrm{null}}\)</td><td>unweighted base samples</td><td>the trainer's</td><td>\(\hat p\)</td></tr>
<tr><td>\(\epsilon_{\mathrm{EBC}}\)</td><td>weighted SMC endpoints</td><td>the trainer's</td><td>\(q\)</td></tr>
</tbody>
</table>
</div>

$$\epsilon_{\mathrm{EBC}}$$ and $$\epsilon_{\mathrm{null}}$$ differ only in the last column, so their difference is approximately a move along $$\mathcal M$$ toward high reward. $$\epsilon_{\mathrm{EBC}}$$ and $$\epsilon_\theta$$ differ in the last two columns, so their difference also keeps the mismatch between two ways of reaching $$\mathcal M$$.

<figure>
<div class="fig-scroll">
<img class="fig-light" src="/images/blog/ebc/fig_manifold-light.svg" alt="Four panels on a circle: the base and tilted densities, the raw correction pointing off the circle, the control-variate correction pointing along it, and samples of both." width="1370" height="380">
<img class="fig-dark" src="/images/blog/ebc/fig_manifold-dark.svg" alt="" width="1370" height="380">
</div>
<figcaption><strong>Figure 2.</strong> The raw update points off the manifold; the corrected update moves along it. A two-dimensional example with exact networks, where \(\mathcal M\) is the unit circle and the reward is largest on the right. The trainer is <em>modelled</em> as fitting its data blurred by noise of standard deviation 0.1, so both fine-tuned networks pull toward \(\mathcal M\) more weakly than the base. (a) The densities of \(\hat p\) and \(q\) along \(\mathcal M\). (b, c) Arrows show the direction in which each update moves the state at noise level 0.17, on one scale. Off \(\mathcal M\), the raw update points away from \(\mathcal M\). In the corrected update the two pulls cancel and the move along \(\mathcal M\) remains. (d) Samples of \(\epsilon_{\mathrm{EBC}}\) alone lie at mean distance 0.06 from \(\mathcal M\), samples of the corrected sampler at 0.001. Both put 94% of their mass on the right half, as \(q\) does.</figcaption>
</figure>

The figure is an illustration. The trainer's error in it is an assumption. The corrected update is tangent only at low noise: at high noise the curvature of the circle gives it a normal part as well. We have not measured the split into normal and tangent parts on Stable Diffusion.

### 4.3 One Network at Deployment

$$\epsilon_{\mathrm{cv}}$$ costs three network calls per step. We distill it into one LoRA [17] by regressing the student's guided prediction onto $$\epsilon_{\mathrm{cv}}$$ at the states that the teacher visits, followed by one DAgger round [16] at the states that the student visits. We do not distill by denoising on the teacher's samples, which would bring $$\Delta$$ back.

The whole procedure has five steps.

1. For each prompt, run one SMC sweep from the base and keep the weighted endpoints. Also draw unweighted base samples.
2. Train $$\epsilon_{\mathrm{EBC}}$$ by $$\mathcal L_{\mathrm{EBC}}$$ on the weighted endpoints.
3. Train $$\epsilon_{\mathrm{null}}$$ with the same trainer on the unweighted samples.
4. Form $$\epsilon_{\mathrm{cv}}=\epsilon_\theta+\beta\,(\epsilon_{\mathrm{EBC}}-\epsilon_{\mathrm{null}})$$.
5. Distill $$\epsilon_{\mathrm{cv}}$$ into one LoRA.

## 5. Experiments

### 5.1 Setting

We follow the setting of URGE [5]: Stable Diffusion v1.5 [1] with a 100-step DDPM chain and guidance 7.5, ImageReward [13] (IR) as the reward, $$\lambda=10$$, and the two-object prompts of GenEval [19], 50 for training and 49 held out. HPS v2 [18] is never optimized and serves as a check on reward hacking. Compute is counted in UNet forward-equivalents (FE). The on-policy baselines get twice EBC's compute, which is the cost of EBC plus the null, and a learning rate picked in a sweep.

### 5.2 Matched Compute

<div class="table-scroll">
<table class="results">
<thead>
<tr><th></th><th>training</th><th>UNets</th><th colspan="2">training prompts</th><th colspan="2">held-out prompts</th></tr>
<tr><th>method</th><th>FE</th><th>/ step</th><th>IR</th><th>HPS</th><th>IR</th><th>HPS</th></tr>
</thead>
<tbody>
<tr><td>SD v1.5 (base)</td><td>–</td><td>1</td><td>−0.26</td><td>.275</td><td>−0.12</td><td>.274</td></tr>
<tr><td>DPOK (2×)</td><td>1.64M</td><td>1</td><td>0.01 <small>± .13</small></td><td>.277</td><td>−0.01 <small>± .07</small></td><td>.276</td></tr>
<tr><td>RTB (2×)</td><td>1.64M</td><td>1</td><td>−0.26 <small>± .03</small></td><td>.276</td><td>−0.12 <small>± .01</small></td><td>.274</td></tr>
<tr><td>Adjoint Matching (2×)</td><td>1.64M</td><td>1</td><td>−0.40 <small>± .38</small></td><td>.272</td><td>−0.29 <small>± .20</small></td><td>.273</td></tr>
<tr><td>RWR</td><td>0.79M</td><td>1</td><td>−0.15 <small>± .08</small></td><td>.268</td><td>−0.36 <small>± .07</small></td><td>.265</td></tr>
<tr><td>RAFT</td><td>0.79M</td><td>1</td><td>−0.15 <small>± .11</small></td><td>.271</td><td>−0.28 <small>± .06</small></td><td>.268</td></tr>
<tr><td>IIF (one run)</td><td>0.82M</td><td>1</td><td>−2.04</td><td>.222</td><td>−2.09</td><td>.220</td></tr>
<tr class="sep"><td>null test (no tilt)</td><td>0.79M</td><td>1</td><td>−0.42 <small>± .09</small></td><td>.267</td><td>−0.50 <small>± .08</small></td><td>.265</td></tr>
<tr><td>EBC alone</td><td>0.82M</td><td>1</td><td>0.54 <small>± .07</small></td><td>.278</td><td>0.02 <small>± .12</small></td><td>.272</td></tr>
<tr class="ours"><td>EBC + null CV (β = 3)</td><td>1.61M</td><td>3</td><td>0.77 <small>± .03</small></td><td>.286</td><td>0.27 <small>± .09</small></td><td>.280</td></tr>
<tr class="ours"><td>distilled into one LoRA</td><td>1.95M</td><td>1</td><td>0.57 <small>± .10</small></td><td>.285</td><td>0.33 <small>± .13</small></td><td>.282</td></tr>
</tbody>
</table>
</div>

Numbers are means over three training runs, with the standard deviation of IR. For reference, the SMC sweep itself reaches an IR of 1.55 on the training prompts, the base's best of 4 samples 0.80 and its best of 16 samples 1.34.

Against DPOK, the best on-policy baseline, EBC with the null control variate is ahead by 0.76 IR on the training prompts, with 95% interval 0.57 to 0.95, and by 0.28 on held-out prompts, with interval 0.07 to 0.49. HPS is higher on both prompt sets, and the sign is the same in each of the three runs. The distilled student is ahead by 0.56 and 0.34.

The control variate is what makes the gain transfer. EBC alone gains on the training prompts and stays near the base on held-out prompts, with lower HPS. Our implementation of IIF collapses at this compute, in the one run we have: its path weights degenerate to an effective sample size of 1 of 8 per prompt.

The gain has two limits. The images become less varied: the mean CLIP distance between images of one training prompt is 15% below the base's for the student and 23% below for the three-network model. And the advantage is in compute, not in the limit of long training. In a smaller experiment on MNIST, RTB overtakes EBC at about ten times the compute.

### 5.3 Amplification Alone Does Not Explain the Gain

Our main result uses $$\beta=3$$, while the baselines are used as trained. For DPOK, RTB and Adjoint Matching the null model is the base itself, because their gradients vanish at the base when $$\lambda=0$$. Their control variate is therefore the extrapolation along their own update. It does not close the gap. Amplified by the same $$\beta=2$$ or $$3$$, all three stay behind EBC with the null control variate by 0.38 to 1.62 IR on the training prompts. This comparison uses one training run.

### 5.4 The Correction Carries Over to Other Trainers

RWR and RAFT fine-tune by the same denoising loss on weighted or selected base samples, so the null network is their control as well. Uncorrected, both fall below the base on held-out prompts. With the correction at $$\beta=2$$, held-out IR rises by 0.44 for RWR and by 0.26 for RAFT, in every run. The corrected models end close to the base, however. The correction removes the trainer's drift, and the reward has to come from the data: on the training prompts, EBC's SMC endpoints give 0.53 and 0.61 more IR than corrected RWR and RAFT.

### 5.5 Reward Gradients Raise the Reward by Leaving the Manifold

ReFL, DRaFT and AlignProp backpropagate the reward through the sampler. They need a differentiable reward and maximize it rather than sample $$q$$. At the budget of the on-policy baselines, ReFL reaches an IR of 1.78 on the training prompts, far above every model in the table.

We count the images that lie on the base's image manifold, estimated by nearest-neighbor balls around base samples of the same prompt in CLIP space [20]. On the training prompts these are 79% of fresh base samples and 77% of the images of EBC with the null control variate. For the three reward-gradient methods the share is at most 10% in every run. At equal IR, their HPS is also below what the base reaches by picking the best of $$N$$ samples.

<figure class="fig-photo">
<div class="fig-cols" lang="en"><span>a photo of a bench and a sports ball</span><span>a photo of a toothbrush and a snowboard</span><span>a photo of a toaster and an oven</span><span>a photo of a tennis racket and a wine glass</span></div>
<img src="/images/blog/ebc/samples-v2.jpg" alt="A grid of generated images for four prompts in three rows." width="1044" height="784">
<figcaption><strong>Figure 3.</strong> ReFL draws both objects, but always in the same over-saturated style. One image for each of four selected training prompts, written above the columns. Rows, top to bottom: Stable Diffusion v1.5; EBC with the null control variate (\(\beta=3\)); ReFL at twice EBC's compute.</figcaption>
</figure>

## 6. Three Intuitions to Take Away

EBC is one method on one model. These three points should be useful beyond it.

### 6.1 Run the Trainer Without the Reward First

The change that fine-tuning makes is the effect of the reward plus the effect of the trainer, and only a blank control tells them apart. IIF ends at an IR of −2.04 with the reward and at −2.01 without it, in the one run we have of each, so the reward is not what breaks it. RWR and RAFT fall below the base on held-out prompts, and no longer do once the trainer's own drift is subtracted (Section 5.4). The control costs one extra training run, and it is worth making before blaming the reward or the method.

The same comparison explains why the strength knob works. Two networks from one trainer share its errors. The errors cancel in the difference, and what remains can be amplified. Autoguidance [21] also amplifies the difference of two networks, there a model and a smaller, less-trained version of it.

### 6.2 Part of Reward Hacking Is Leaving the Manifold

On the training prompts, 57% of the images of EBC alone lie on the base's image manifold, and 80% with the null control variate, in the run where we measured both. The data and the reward are the same. At equal IR, HPS goes from below what the base reaches by picking the best of $$N$$ samples to no lower than it.

Staying on the manifold leaves room for reward: the best of 16 base samples has an IR of 1.34, and 72% of these images are on it. Leaving it does not guarantee reward: at half of EBC's compute, one run of ReFL has an IR of −0.65, below the base, with 2% of its images on the manifold.

This is only a part of the story. Not all of ReFL's reward is hacked: in Figure 3 it does draw both objects. And sampling $$q$$ is not a protection by itself. In an earlier experiment on CIFAR-10 with an unbounded color term in the reward, SMC returned plain blocks of color. $$q$$ has the same support as $$\hat p$$, but a strong enough reward moves its mass to images that the base almost never draws.

### 6.3 SMC Samples Carry a Shape and a Density

A set of weighted particles says where the manifold is, and how $$q$$ spreads its mass over it. The two parts have very different sizes. The reproducible update has 749 nats for EBC and 698 for the null network, which never sees a weight; their difference, which carries the reward, has 15.7 (Section 3.3). Reading the null's part as the way onto $$\mathcal M$$ and the difference as the density on it follows the picture of Section 4.2. We have not measured this split on Stable Diffusion.

The picture also says what is lost when SMC collapses. If the reward is concentrated on a few modes, few particles carry useful weight, resampling copies them, and modes disappear. On CIFAR-10, with a target made of two classes, a sweep of 512 particles kept almost only one class, with an error of 0.43 in the class proportions. With 2048 particles the error was 0.12. The particles that survive are still samples that the base can draw. What is lost is mostly the proportions between modes: the density, not the shape.

This suggests a direction: learn the shape from many cheap unweighted samples, and spend the weighted ones on the density only. We have not tested it.

## References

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
<li>Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, Sergey Levine. Training Diffusion Models with Reinforcement Learning. <a href="https://arxiv.org/abs/2305.13301">arXiv:2305.13301</a>, 2023. Source of the reward-weighted regression baseline.</li>
<li>Hanze Dong, Wei Xiong, Deepanshu Goyal, et al. RAFT: Reward rAnked FineTuning for Generative Foundation Model Alignment. <a href="https://arxiv.org/abs/2304.06767">arXiv:2304.06767</a>, 2023.</li>
<li>Jiazheng Xu, Xiao Liu, Yuchen Wu, et al. ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation. <a href="https://arxiv.org/abs/2304.05977">arXiv:2304.05977</a>, 2023. Source of both the reward and ReFL.</li>
<li>Kevin Clark, Paul Vicol, Kevin Swersky, David J. Fleet. Directly Fine-Tuning Diffusion Models on Differentiable Rewards. <a href="https://arxiv.org/abs/2309.17400">arXiv:2309.17400</a>, 2023.</li>
<li>Mihir Prabhudesai, Anirudh Goyal, Deepak Pathak, Katerina Fragkiadaki. Aligning Text-to-Image Diffusion Models with Reward Backpropagation. <a href="https://arxiv.org/abs/2310.03739">arXiv:2310.03739</a>, 2023.</li>
<li>Stéphane Ross, Geoffrey J. Gordon, J. Andrew Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. <a href="https://arxiv.org/abs/1011.0686">arXiv:1011.0686</a>, 2010.</li>
<li>Edward J. Hu, Yelong Shen, Phillip Wallis, et al. LoRA: Low-Rank Adaptation of Large Language Models. <a href="https://arxiv.org/abs/2106.09685">arXiv:2106.09685</a>, 2021.</li>
<li>Xiaoshi Wu, Yiming Hao, Keqiang Sun, et al. Human Preference Score v2: A Solid Benchmark for Evaluating Human Preferences of Text-to-Image Synthesis. <a href="https://arxiv.org/abs/2306.09341">arXiv:2306.09341</a>, 2023.</li>
<li>Dhruba Ghosh, Hanna Hajishirzi, Ludwig Schmidt. GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment. <a href="https://arxiv.org/abs/2310.11513">arXiv:2310.11513</a>, 2023.</li>
<li>Tuomas Kynkäänniemi, Tero Karras, Samuli Laine, Jaakko Lehtinen, Timo Aila. Improved Precision and Recall Metric for Assessing Generative Models. <a href="https://arxiv.org/abs/1904.06991">arXiv:1904.06991</a>, 2019.</li>
<li>Tero Karras, Miika Aittala, Tuomas Kynkäänniemi, Jaakko Lehtinen, Timo Aila, Samuli Laine. Guiding a Diffusion Model with a Bad Version of Itself. <a href="https://arxiv.org/abs/2406.02507">arXiv:2406.02507</a>, 2024.</li>
</ol>
