#set document(title:"When does splitting a softmax help? Moment tests, language models and Gaussian critical windows")
#set page(paper:"a4", margin:(x:23mm,y:23mm),
 header:context if counter(page).get().first()>1 {set text(8.6pt,fill:rgb("345d72")); [WHEN DOES SPLITTING A SOFTMAX HELP? #h(1fr) SHARED OUTPUT TABLES #line(length:100%,stroke:0.4pt+rgb("a1bbc4"))]},
 footer:context {set text(9pt,fill:rgb("345d72"));[Research manuscript  /  companion to v1.1 #h(1fr) #counter(page).display("1 / 1",both:true)]})
#set text(font:"Libertinus Serif",size:12pt,lang:"en")
#set par(justify:true,leading:0.68em)
#set heading(numbering:"1.")
#show heading.where(level:1): set text(17pt,fill:rgb("123f5b"))
#show heading.where(level:2): set text(12pt,fill:rgb("006962"))
#show link: set text(fill:rgb("115f81"))
#let note(body)=block(fill:rgb("edf5f5"),stroke:(left:2pt+rgb("216865")),width:100%,inset:9pt,body)
#let hd(t)=text(weight:"bold",fill:rgb("174861"),t)
#let th(..args)=table.cell(fill:rgb("e8f1f5"),..args)
#set table(stroke:none,inset:(x:5pt,y:3.7pt))
#let old=link("https://github.com/Myles-Li/shared-softmax-kl/blob/v1.1/paper.pdf")[Sharing or widening a softmax? (v1.1)]
#align(center)[#text(22pt,weight:"bold",fill:rgb("123e5e"))[When does splitting a softmax help?] \
#v(4pt)
#text(14pt)[Moment tests, language models and Gaussian critical windows]]
#v(6pt)
#hd[Abstract.] A frozen language model already scores every token. Can a second prediction made with the same output table improve the first? We characterize all profitable symmetric splits about a fixed midpoint, including the effect of the gate. A second-moment test is necessary at every amplitude and sufficient at small amplitude. A pooled version works after normalizing each context. Both equivalences were checked in Lean. We implement a split using current and running mean logits. On three draft–teacher pairs with teachers of 1.5 or 1.7 billion parameters, a positive diagnostic often coexists with very small gains. Simple temperature changes explain most of the observed improvement in speculative acceptance. We find no reliable reason to pay for a second branch in these tests.

A separate analysis of independent Gaussian tables resolves a finer two-branch window. Under stated quantitative spin-glass estimates the residual law on even supports below the vocabulary log scale is a positive part of a shifted normal. At intermediate odd sizes an imbalance penalty survives. Under a common budget a new rounding scale appears at the cube root of the log ratio. We also give a small-error reduction on the original loss scale below the softmax turnover. This theory assumes oracle access and has different hypotheses from the experiments.

= One table, two predictions
Suppose a model puts too little probability on both ends of a list of candidate words. Raising one end by a linear change in scores may lower the other. Mixing two opposite changes can raise both. Whether this helps depends on which words the target actually favors. A test that works for the actual table is useful even if a Gaussian approximation to that table fails.

#note[*Three distinct questions.* Sections 2–4 ask what a split can express with the center held fixed. Sections 5–9 ask what a small learned correction achieves on unseen prefixes. The last part allows the entire predictor to adapt to random rows and asks what remains at a critical width. Each part specifies the information available to the predictor.]

#link("https://arxiv.org/abs/1711.03953")[Yang et al.] introduced Mixture of Softmaxes. #link("https://proceedings.iclr.cc/paper_files/paper/2026/file/d9b42c5f263a3f7486e50b84d6bbc0d3-Paper-Conference.pdf")[Basri and Jacobs] study the joint constraints of relative probabilities and outside mass. We study an exact test for changing a particular predictor and refine the finite-budget analysis of #old. We use natural logarithms.

#pagebreak()
= A moment comparison at a fixed midpoint

Let $P_i=frac(exp(z_i),sum_l exp(z_l))$ on a finite vocabulary and let $T$ be any target probability vector. A token score $u_i$ can include an intercept. Define
$ M(t) = sum_i P_i cosh(t u_i), quad Q_i (t) = frac(P_i cosh(t u_i),M(t)). $
This is exactly a mixture of the two softmaxes with logits $z plus.minus t u$. If $Z_+$ and $Z_-$ are their normalizers, the positive gate is $Z_+/(Z_+ + Z_-)$. Conversely with nonzero amplitude and a fixed score difference, changing a constant in $u$ realizes every interior gate. For gate $g$ and unshifted normalizers $A_+,A_-$ add $ln(frac(g A_-,(1-g) A_+))/(2t)$ to $u$. Thus the midpoint refers to logits before the two normalizations. No token bias is needed for a constant.

#hd[Theorem 1 (all amplitudes).] Write $E_R$ for averaging under $R$. The following three statements are equivalent.
+ Some real $t$ satisfies $D(T parallel Q(t)) < D(T parallel P)$.
+ $E_T u^2 > E_P u^2$.
+ Every sufficiently small positive $t$ gives a strict improvement.

*Proof.* The improvement in forward Kullback–Leibler divergence is
$ G(t)= E_T ln cosh(t u) - ln E_P cosh(t u). $
The function $s mapsto ln cosh sqrt(s)$ is increasing and concave for $s>=0$. Its derivative at $s=x^2>0$ is $tanh(x)/(2x)$, decreasing because $sinh(x) cosh(x)>=x$. This is the quadratic bound underlying the variational logistic approximation of Jaakkola and Jordan, see #link("https://arxiv.org/pdf/1711.06999#page=3")[Durante and Rigon, equation (6)]. The function $s mapsto cosh sqrt(s)$ is increasing and convex by its power series. Both extend continuously to zero. Hence
$ G(t) <= ln cosh(abs(t) sqrt(E_T u^2)) - ln cosh(abs(t) sqrt(E_P u^2)). $
Conversely $G(0)=G'(0)=0$ and $G''(0)=E_T u^2-E_P u^2$. This suffices on a finite vocabulary. $square$

#hd[Table test.] Take $z=W h$, $u=W v+b bold(1)$. The test is a largest-eigenvalue sign check on the difference of uncentered moment matrices for rows $(W_i,1)$. At an unconstrained single-head KL optimum the teacher and model word-vector means coincide by differentiation. The intercept then cancels and one may compare covariances. With a norm constraint one must check that the proposed pair is feasible. At a boundary, the tangent alone can be misleading. A positive eigenvalue asserts no minimum size of the gain.

#pagebreak()
= When training must reuse the split

For contexts $j$ with weights $w_j>=0$ summing to one, let $P_j,T_j,u_j$ have the preceding meaning and write $G_j$ for their gains.

#hd[Theorem 2 (one common amplitude).] Assume $E_(P_j) u_j^2=1$ for every context. A common amplitude can give positive weighted gain exactly when
$ sum_j w_j E_(T_j) u_j^2 > 1. $
*Proof.* The denominator term in every context is at least $ln cosh t$. Apply the concave bound to the numerator terms under the joint law $w_j T_(j i)$. For the converse, sum the second derivatives at zero. $square$

For a vector of features $X$ center within each context under $P_j$. Factor its student covariance as $C_j C_j^top$ with $C_j$ invertible. For $Y=C_j^(-1)(X-E_(P_j) X)$ any shared unit vector $v$ defines $u_j=v^top Y$. Use the leading eigenvector of
$ sum_j w_j E_(T_j) Y Y^top - I. $
The coordinate convention matters. We use lower triangular Cholesky factors with positive diagonals and the same order of features. In a singular context one may restrict the feature space and recheck the hypothesis. A ridge does not automatically preserve the theorem. The calculation needs the teacher only for fitting and evaluation. Selecting a direction on one set of prefixes gives no certificate on another set.

#hd[Counterexample without normalization.] In each of two equally likely contexts take $P=(.99,.01)$ and $T=(0,1)$. Take the score pairs $(0,4)$ and $(100,99)$. The pooled energy difference is negative since $16<199$. At $t=ln 2$ the product of the two target likelihood ratios exceeds one. Indeed, for $C_n=(2^n+2^(-n))/2$, it is
$ frac(100 C_4,99+C_4) frac(100 C_99,99 C_100+C_99)>1. $
Large common offsets can dominate the pooled quadratic test and have a much smaller effect at a finite amplitude.

#hd[Finite steps.] For any specified score, $G(t)$ is an exact scalar check with two weighted reductions. A conservative lower bound is $E_T ln cosh(t u) - E_P (cosh(t u)-1)$. Its curvature at zero is the same. In practice the largest absolute score can be enormous even when the student variance is one. The finite vocabulary justifies differentiating at zero for each instance. It gives no uniform Taylor remainder as the vocabulary or model varies.

#pagebreak()
= What the test leaves open

#hd[A moving midpoint.] Let a one-dimensional table have entries $-2,-1,0,1,2$. At the zero query $P$ is uniform. Take $T=(6,0,13,0,6)/25$. Both means vanish, so $P$ minimizes single-query KL by convexity. Its variance is $2$, while the target variance is $48/25$. No split at this midpoint can help, even with an arbitrary interior gate. Yet mixing $P$ with weight $.01$ on the query $ln 4$ improves KL. If $a_i=4^(W_i)$ the product
$ product_i (.99+.01 dot frac(5 a_i,sum_l a_l))^(25 T_i) $
is greater than one in rational arithmetic. The midpoint moved to $(ln 4)/2$. The script #raw("window.py") checks both counterexamples exactly.

#hd[The global test is classical.] Given an admissible component family containing $P$, no probability mixture of its members can improve on $P$ if and only if
$ E_T (R_i/P_i) <= 1 quad "for every component" R. $
For sufficiency use $ln x<=x-1$ and linearity. Necessity follows by taking the one-sided derivative toward $R$. This is the supporting-plane condition of #link("https://doi.org/10.1214/aos/1176346059")[Lindsay, The geometry of mixture likelihoods]. For an unconstrained exponential family it compares entire moment generating functions. #link("https://papers.neurips.cc/paper_files/paper/2002/file/2d3acd3e240c61820625fff66a19938f-Paper.pdf")[Fukumizu, Akaho and Amari] studied local splitting via critical lines in mixture likelihoods. Theorem 1 replaces the global search with a moment test only for the specified geometry. In particular, it can reject a stationary split even when a remote mixture improves the model.

#hd[A predictor with one table multiplication.] Write $z_s=W h_s$ and $m_s=(sum_(l<=s) z_l)/s$ for the running mean through the current input. Both belong to the same column space. Center both under the original model and call the resulting two coordinates $X_i$. For prefix features $f$ and learned coefficients, we use
$ z_i + X_i^top A f + ln cosh(v^top X_i + b^top f). $
This exactly encodes a learned midpoint and a split. All normalizing gates are implicit. The mean can be maintained with a vocabulary-length accumulator, although prefill requires the earlier logits or a separate projection of the mean hidden vector. The test of Section 2 applies conditional on a fixed $A$. The jointly trained correction moves $A$. We evaluate a second variant with a log count as an extra coordinate. That variant and learned vocabulary biases can leave the original column space.



#pagebreak()
= Tests on two model families

We use five frozen base checkpoints, #link("https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B")[SmolLM2] 135M, 360M and 1.7B and #link("https://huggingface.co/Qwen/Qwen2.5-1.5B")[Qwen2.5] 0.5B and 1.5B. We pair each smaller checkpoint with the largest of its own family and verify identical tokenizers and input IDs within each family. We also fit the large models directly to observed next tokens. There is no cross-family vocabulary mapping.

*Data.* We use separate Python 3.11.9 documentation and source files for fitting (40), validation (12) and testing (40). For transfer we use 18 English works from the NLTK Gutenberg archive. Each file contributes three disjoint token windows from the first 32,000 bytes, 192 input tokens plus one label each. Score input offsets 17 through 191 in steps of three, giving 177 positions per file. This yields 7,080 training, 2,124 validation, 7,080 test and 3,186 transfer positions per tokenizer. The contexts are held out from the corrections. Pretraining overlap is possible. The same source file can tokenize differently in the two families.

*Implementation.* The custom causal decoders use BF16 weights and full unmasked vocabularies of 49,152 and 151,936 rows. We compared nine 192-token prefixes per checkpoint against Transformers 4.53.3 using the same precision and attention backend. The final hidden tensors agreed entrywise. Cache and prefill kernels can have different roundoff. For the offline comparisons we freeze the same scores for all methods. Training uses a vocabulary quadrature rule, retaining the label and 127 other high-mass entries under the average student and teacher, then 256 stratified draws from the remainder with importance weights. In label training the proposal is the original model. Every test metric uses the full vocabulary. Float32 scoring and approximate fitting make small differences particularly fragile.

*Methods.* Temperature rescales all logits. Adaptive temperature predicts the change in scale from four inputs, a constant, rescaled entropy, shifted maximum probability and centered expected log count. Counts include the current input. History applies the same features to both current and mean logits. Split adds six parameters to its eight as in Section 4. We compare to a 14-parameter affine correction using extra context features, a diagonal scaling of log probabilities, vocabulary biases, a rank-four update, a sign-reversed nonlinear correction and count-based variants. The wider search includes an unconstrained quadratic correction, which can inflate tiny probabilities. We retain its failures.

#pagebreak()
= Learning from full teacher distributions

#hd[Protocol.] We fit each objective separately, using Adam, 40 updates of 768 sampled prefixes and validation every four updates. The basic linear fits start at zero. Nonlinear fits and the low-rank adapter have three starts with checkpoint selection on validation. This gives some alternatives more search than the simplest linear baselines. A separate comparison uses the same 24-unit hidden network, initialization schedule and 80 updates for every method. It reads the normalized final hidden state plus the four context features, with distinct output constraints. We average its three validation-selected runs. All learned coefficients use only student data at prediction time.

#hd[Forward KL to the teacher.] Entries are nats per held-out position, lower is better. Columns are draft sizes. The last column uses Qwen. The others use SmolLM2.
#align(center)[#table(columns:(56mm,28mm,28mm,28mm),align:(left,right,right,right),
th[Correction],th[135M],th[360M],th[0.5B],
[Original],[0.650434],[0.353105],[0.351599],
[Adaptive temperature],[0.650168],[0.352402],[0.351379],
[History],[0.650045],[0.352528],[0.351437],
[Split],[0.649914],[0.352146],[0.351490],
[Affine, 14 parameters],[0.650249],[0.352674],[0.351512],
[Diagonal],[0.646325],[0.352475],[0.351371],
[Rank four with bias and counts],[0.648465],[0.352452],[0.351599],
[Hidden network, affine],[0.650528],[0.352999],[0.351414],
[Hidden network, split],[0.650286],[0.352766],[0.351352])]
The 360M split beats history by 0.000382 nats on average, winning on 28 of 40 files. A paired file bootstrap gives a descriptive 95% interval for the reduction of 0.000136 to 0.000632. At 135M the corresponding interval crosses zero. At 0.5B the estimated change reverses sign. The seeds, file pairs and corrections are related. These exploratory intervals are unadjusted for multiplicity and cannot establish a deployment gain.

The teacher KL can also disagree with next-token likelihood. For the Qwen draft, fitting split to teacher KL changes held-out label loss from 1.822223 to 1.823099 nats. On books the teacher KL of the 135M split is 1.036562 against 1.036358 unmodified. The diagonal fit reaches 1.044733 on books despite its large in-domain reduction. The saved file-level records permit such comparisons.

#pagebreak()
= How much room was there?

Fix a prefix and the two vectors of vocabulary scores $z,m$. Optimize the single prediction $"softmax"(a z + b m)$ over $0<=a<=2$, $-1<=b<=1$. If $g$ is the gradient of its forward KL at the candidate, convexity bounds the remaining optimization error by
$ Delta = g_1 (a-1) + abs(g_1) + g_2 b + abs(g_2). $
Whiten the two coordinates at that candidate. Choose the direction of largest teacher second moment in those coordinates. Search eight amplitudes from 0.001 through 0.64 and zero, shrinking each so both branches stay in the box. If $G-Delta>0$, this pair outperforms every single prediction in the box in exact arithmetic. This is a feasible pair against a convex lower bound. It gives no lower bound against arbitrary queries in the entire embedding space.

We use every twelfth scored index within each held-out file, starting at zero, for 600 positions in the main test and 270 on books. The deterministic subsample has different loss levels from the full test. The optimizer uses double precision, with a single precision intermediate in the whitened direction search. Recomputing 36 margins by explicitly normalizing each branch in double precision gives maximum absolute discrepancy below $1.1 times 10^(-9)$ nats. The table reports estimated margins above $10^(-7)$ nats. They are numerical witnesses without interval certification.

#align(center)[#table(columns:(43mm,29mm,29mm,29mm),align:(left,right,right,right),
th[Main test],th[135M],th[360M],th[0.5B],
[Single candidate KL],[0.472678],[0.258498],[0.297203],
[Positive eigenvalue],[80.2%],[82.3%],[81.2%],
[Positive margin],[439 / 600],[463 / 600],[460 / 600],
[Mean positive part],[0.007184],[0.005468],[0.005038],
[On books, count],[181 / 270],[181 / 270],[209 / 270])]
The oracle inspects the target separately at every prefix. Its average advantage is much larger than the fitted corrections in Section 6, although these are different estimands on different samples.

#hd[One transferable direction.] At the learned history midpoint, use the training eigenvector in Section 3. On the full main test, the average directional energy differences are 0.105, 0.340 and 0.084. But a shared step chosen by training quadrature gives negligible improvements or losses. We also tried capping the absolute logit displacement at half of $1-ln P_i$ for every token, using the minimum allowed step over tokens. Selecting a common step before capping on 600 training prefixes increased mean test KL by 0.001305, 0.000383 and 0.000035 on the oracle subsample. The worst main-test increase on the 135M draft was 0.0863 nats on a prefix from #raw("http.client.py"). The cap changes the normalization. Theorem 2 gives no such guarantee for the capped rule.

#pagebreak()
= Large models without teachers
Fit the corrections directly from the observed next words with the 1.7B and 1.5B checkpoints as predictors. Evaluation needs no teacher, target distribution or supplied group. Mean negative log likelihood (NLL) is in nats. Accuracy is the fraction of exact next-token top-one hits and calibration error is the absolute confidence–accuracy gap summed over ten equal-width bins with frequency weights.

#align(center)[#table(columns:(52mm,26mm,26mm,19mm,20mm),align:(left,right,right,right,right),
th[Model and correction],th[Test NLL],th[Books NLL],th[Hits],th[Cal. error],
[1.7B original],[1.545598],[2.161410],[65.47%],[0.00849],
[1.7B adaptive],[1.545404],[2.161060],[65.47%],[0.00803],
[1.7B split],[1.545192],[2.161114],[65.58%],[0.00729],
[1.5B original],[1.502852],[2.902579],[65.47%],[0.01027],
[1.5B adaptive],[1.502566],[2.903760],[65.47%],[0.01114],
[1.5B split],[1.503019],[2.902710],[65.58%],[0.01078])]
The paired bootstrap interval for the change in NLL with split versus original runs from $-0.001295$ to $0.000456$ on SmolLM2 and from $-0.000051$ to $0.000394$ on Qwen. The diagonal correction reached 1.545125 on the former. A split conditioned on hidden states reached 1.547072 and 1.503117 respectively. These experiments do not establish a general improvement in likelihood, accuracy or calibration. We did not measure reasoning quality or downstream task completion.

#hd[Actual costs.] The extra running float32 vector alone uses $4 V$ bytes per stream. The tested implementation maintains counts too. Both add elementwise work and reductions. The five-run median wall time for a 64-token prefill and 24 full-distribution sampled tokens was 755 ms versus 789 ms for original and split on SmolLM2-1.7B and 1,002 ms versus 1,033 ms on Qwen2.5-1.5B. Corresponding peaks in allocated GPU memory were 3,292 versus 3,306 MiB and 2,966 versus 3,017 MiB. Isolated vocabulary projection through sampling took 0.83 versus 1.19 ms and 1.89 versus 2.43 ms. The extra reductions are visible. The two large models therefore delivered about 31.8 versus 30.4 and 24.0 versus 23.2 generated tokens per second including prefill. These are eager PyTorch timings on one RTX 4060 Laptop GPU, with warm-up and rotating order. Clock variation was severe in some draft runs. Neither timing precision nor a production speedup is claimed.

#pagebreak()
= A different objective for speculative sampling
For a target $p$ and draft $q$, the acceptance probability in the original exact sampler is $sum_i min(p_i,q_i)=1-"TV"(p,q)$, where TV denotes total variation. See #link("https://proceedings.mlr.press/v202/leviathan23a.html")[Leviathan et al.] for the sampler. #link("https://arxiv.org/abs/2611.33111")[Liu et al.] already study draft temperature, Dirichlet and adaptive calibration. See also #link("https://arxiv.org/abs/2409.19817")[Xie et al.] on adaptive temperature scaling. We test the incremental value of splitting under a matched prefix protocol. Our features and training schedules differ from those papers.

#hd[Fit directly to TV.] Mean one-step acceptance in percent on the 40 test files.
#align(center)[#table(columns:(55mm,24mm,24mm,24mm),align:(left,right,right,right),
th[Correction],th[135M],th[360M],th[0.5B],
[Original],[68.561],[77.315],[77.505],
[Temperature],[69.806],[77.741],[78.062],
[Adaptive temperature],[69.865],[77.757],[78.074],
[Split],[69.858],[77.757],[78.067],
[Hidden network, temperature],[69.956],[77.839],[78.097],
[Hidden network, split],[69.975],[77.796],[78.095])]
*Generated prefixes.* We sampled 32 untruncated tokens with the large model from one 64-token prompt per test and transfer file. For a four-proposal round starting at a sampled prefix, the expected number of emitted tokens includes a guaranteed one plus the sum of probabilities of accepting each successive prefix of proposals. A paired estimator on a target trajectory $Y$ is
$ 1+sum_(j=1)^4 alpha_j product_(i<j) min(1,frac(q_i (Y_i),p_i (Y_i))), $
where $alpha_j$ is the full one-step overlap at step $j$. Indeed an accepted path has probability mass equal to the product of the pointwise minima. Divide by the target path mass and sum out the final accepted token. Average over eight disjoint blocks per prompt. These estimates concern rounds starting at given target prefixes. A live verifier may visit different round boundaries.

Original, temperature, adaptive and split yielded respectively 2.587, 2.605, 2.604 and 2.604 tokens for 135M, 2.978, 2.992, 2.992 and 2.990 for 360M, and 3.029, 3.047, 3.053 and 3.051 for 0.5B. There is no consistent advantage over the strongest simple controls. This motivated stopping before serving integration. We timed teacher-free generation and did not claim multi-token verifier throughput.



#pagebreak()
= The Gaussian question and the old reduction
This part studies an oracle that sees all rows and the target. Let $W$ have $V$ independent standard Gaussian rows in $RR^d$. A uniformly weighted target $U$ is supported on an independent set $S$ of $k$ rows. Both $k$ and $V/k$ diverge. Write $L=ln(V/k)$ and $c_k=d/(k L)$. Minimize $D(U parallel sum_j pi_j P(h_j))$ over gates and queries, where $P(h)$ is the softmax of $W h$. Denote the infimum by $D_r$. Use either separate caps $norm(h_j)<= A sqrt(L)$ or the common budget $sum_j norm(h_j)^2<=r A^2 L$. The branch count $r$ and $A>0$ are fixed. In this part $T$ denotes a scalar.

Put $u=sqrt(2)$, $T=min(A,u)$, $F(t)=1+t^2/2$, $x_0=F(T)/T$ and
$ lambda_k=sqrt(L)(x_0-sqrt(r c_k)). $
Assume $lambda_k$ is bounded. Theorem 10 of #old gives a second-order shift $theta_r$ when $k/sqrt(L) arrow.r infinity$, also for two branches and even $k$ without this restriction. At $lambda_k arrow.r theta_r$ the old conclusion $D_r=o_P (sqrt(L))$ leaves open both the scale and the raw loss. We retain its probability model and cite its Proposition 9 explicitly.

#hd[Reduction from v1.1.] Write $Q=W_S W_S^top$, $H=(Q-d I)/sqrt(d k)$. For a partition let $p_j$ be its fractions, $e_j$ its unit group indicators and $g_j=e_j^top H e_j$. For radii $t_j=norm(h_j)/sqrt(L)$ put $y_j=t_j sqrt(p_j)$ and $C_j^2=c_k+sqrt(c_k/L) g_j$ with $C_j>=0$. Set $g_j=0$ on empty groups. Then
$ D_r = L min sum_j [p_j+y_j^2/2-C_j y_j]_+ + O_P (ln L), $
with the same radius budgets and $t_j<=u$. The remainder is $O_P (1)$ under separate caps $A<u$. The minimization includes partitions chosen after seeing the target rows. The result follows by assigning the winning branch at each word, controlling all outside denominators and interpolating constant scores on each group. The old interpolation bound also implies raw loss tending to zero if all fractions are bounded below and every signed cost times $L$ tends to minus infinity.

The next three sections give a different reduction at additive error $o_P (1)$ and an overlap estimate. Later sections compute the residual law when $r=2$. The old result already exhibits a parity effect for $k/sqrt(L) arrow.r 0$ under separate caps. We study the intermediate ratio as well.

#pagebreak()
= A reduction on the original scale

#hd[Theorem 3.] Let $r$ be fixed, $d/(k L)$ tend to a positive constant, and all admissible radii be bounded by $a<u$. Allow any target $R$ supported on $S$ that can depend on $W_S$ but is independent of the outside conditional on those rows. For scores $z_j in RR^k$ set
$ m_j^2=z_j^top Q^(-1) z_j, quad
 B_(j i)=frac(exp z_(j i),sum_(l in S) exp z_(j l)+(V-k) exp(m_j^2/2)). $
Let $D^*$ be the minimum of $sum_i R_i ln(R_i/(sum_j pi_j B_(j i)))$ under the same budgets with $norm(h_j)$ replaced by $m_j$. Then $D_r (R)=D^*+o_P (1)$. This applies to the joint budget if $sqrt(r) A<u$. Moreover, for deterministic $R$ with entropy deficit $ln k-H(R)=O(L)$, including $U$, and $k/L arrow.r infinity$, $D^*$ differs from a deterministic sequence by $o_P (1)$. This sequence need not be easy to evaluate.

*Proof.* Almost surely $Q$ is invertible for large sizes. Each $m_j$ is the minimum query length realizing $z_j$. Uniformly on the radius ball the outside sum is at least $(V-k) exp(norm(h)^2/2-o_P (1))$. For completeness, truncate each mean-one variable $exp(W_i h-norm(h)^2/2)$ at $exp(rho L)$ for $a^2/2<rho<1$. The discarded expectation is exponentially small by Gaussian tilting. The multiplicative bounded-sum tail for relative error $1/L$ is at most $2 exp(-c (V-k) exp(-rho L)/L^2)$ for some $c>0$. A mesh of spacing $exp(-2L)$ costs $O(d L)$ in log cardinality. The truncated empirical mean has Lipschitz constant at most
$ exp(rho L)(norm(W_(S^c))_"op"/sqrt(V-k)+a sqrt(L)), $
by Cauchy–Schwarz. The standard Gaussian operator bound makes the first ratio bounded in probability. This proves the uniform lower bound. For a fixed finite list selected from the target rows, the discarded part is also small by conditional Markov. See v1.1, Section 7.

The lower bound and minimum norm give the converse even for an adaptive optimizer. For the upper bound take a measurable approximate minimizer of the reduced problem and use its minimum-norm queries. Conditional independence gives the matching estimate. A multiplicative normalizer error of $exp(plus.minus epsilon)$ changes each mixture log probability by at most $epsilon$. This proves the claim. The upper step cannot select scores using outside rows.

#pagebreak()
= Stability and separation of the branches

*Proof of Theorem 3, continued.* Compare target matrices $M,M'$ with smallest singular values at least $sqrt(d)/2$ and operator distance $delta$. A query $h$ can be repaired to realize the same scores on $M'$ at length at most $(1+2 delta/sqrt(d)) norm(h)$ by applying its right inverse to $(M-M')h$. Scale the new query by $rho=(1+2 delta/sqrt(d))^(-1)$. Its length is no greater than before. At fixed outside mass $N=(V-k)exp(norm(h)^2/2)$, log-sum-exp convexity bounds each new log probability below by
$ rho ln B_i - (1-rho) ln(k+N). $
For mixtures one must account for the gates. For each word use its old posterior branch law $a$ in the log-sum variational formula. The new log probability is at least the same interpolation of the old log probability and $-max_j ln(k+N_j)-D(a parallel pi)$. Averaging, the posterior penalty is at most $ln r$ at optimal gates. Indeed, maximizing over gates with posteriors fixed makes $pi=sum_i R_i a_i$, so the average penalty is mutual information. The old average log probability is at most $-H(R)$, where $H$ denotes entropy. Thus the change is bounded by
$ (1-rho)(ln k + L F(a) - H(R) + ln r). $
Here $ln(k+N)<=ln k+L F(a)$. Interchanging the two matrices gives a Lipschitz constant $O(L/sqrt(d))$ for Frobenius distance on the good set. Extend by the infimum of cones with that slope. Gaussian concentration around a median and the high probability of the good set finish the proof. $square$

#hd[Proposition 4 (hard assignment).] Return to uniform $U$, bounded $lambda_k$ and either budget. At additive error $o_P (1)$ the optimal loss equals the minimum of
$ sum_j p_j D(U_(G_j) parallel P(h_j)) $
over partitions and feasible queries. Omit empty groups. Use full denominators, including other target rows. Under Theorem 3's cap the outside may also be replaced as there.

*Proof.* Gates $p_j$ prove the easy inequality. A balanced trial gives $D_r=o_P (L)$ even if $k$ grows slowly. Assign each word to its largest gated probability at an optimizer. The converse used in Proposition 9 gives vanishing normalized positive parts for this partition. With $s=x_0/sqrt(r)$, $b=T/sqrt(r)$ and clipped radii, the sum of the positive parts is at least
$ sum_j (y_j-b)^2/2 + sum_j (s-C_j)y_j $
because $sum y_j<=r b$, $s>=b$ and $r(s b-b^2/2)=1$. Thus $y_j arrow.r^P b$ and each $p_j<=1/r+o_P (1)$, forcing balance.

#pagebreak()
= The geometry of nearly optimal partitions

*Proof of Proposition 4, continued.* In the same converse retain the cosine between $h_j$ and $W_S^top e_j$ in the group score bound. Its coefficient before clipping is $C_j t_j sqrt(p_j)$, bounded away from zero. The signed lower cost before clipping uses $F(t)$ up to $u$ and $u t$ thereafter. With the cosine set to one this cost is at least $-o_P (1)$ on every group, by the balance just proved. For $t>u$ the clipped limit must be $T=u$ and $s=u/sqrt(r)$. Thus each cosine tends to one. Since $Q/d=I+o_P (1)$ in operator norm, each score vector on the target rows is a multiple of its group indicator up to Euclidean error $o_P (L sqrt(k))$. In particular, off-group scores are $o_P (L)$ on all but a vanishing fraction of indices, in the sense of empirical convergence in probability.

The sum of the positive terms of the average log loss is bounded by $D_r+1$. On a uniformly sampled target word the mixture probability is at least $k^(-1) exp(-o_P (L))$ in the same sense. Each losing branch there contributes at most $k^(-1) exp(-L+o_P (L))$ by the uniform denominator bound. The negative log of the maximum posterior share is bounded by $ln r$ and tends to zero on average. Replacing each mixture by its winning term therefore costs $o_P (1)$. Reoptimizing just the gates gives the stated hard objective. The outside substitution follows as in Theorem 3 by choosing the reduced hard optimizer first. $square$

#hd[Why the unscaled error matters.] Under separate caps $A<u$, writing $J_j=p_j+y_j^2/2-C_j y_j$, Jensen on each hard group gives
$ D_r >= min ln(1+exp(L sum_j J_j)) - o_P (1). $
Indeed the group loss is at least $ln(1+exp(L J_j/p_j)/p_j)-o_P (1)$ by geometric versus arithmetic means and the outside estimate. Drop $1/p_j$ and use convexity. For use with sharper bounds below one may keep the actual winning partition and radii throughout the proof. Dropping the positive parts in a minimum over arbitrary partitions can be wasteful.

#note[The two original-scale reductions do not compute a closed limiting constant. They remove all outside rows, or all soft assignments, without introducing an order-one entropy error. The first still requires a nonconvex search. Conditional on a hard partition the individual log-normalizer objectives are convex in the queries, including with the joint ball constraint.]


#pagebreak()
= Two branches and a common random term

Set $r=2$. Write $w=bold(1)/sqrt(k)$, $v=sigma/sqrt(k)$ for signs $sigma$, and
$ W_0=w^top H w, quad E=v^top H v, quad Z=w^top H v, quad p=abs(G_+)/k. $
Here $G_+$ is the positive group. Thus $4p g_+=W_0+E+2Z$ and $4(1-p)g_-=W_0+E-2Z$. Define
$ H_k (sigma)=k^(-1/2) sum_(i<j) J_(i j) sigma_i sigma_j, quad
 e_(star) = lim_k bb(E) max_sigma H_k (sigma)/k $
for independent standard Gaussians $J_(i j)$. The old shift $theta_2=e_(star)/sqrt(2)$ follows from the sign expansion, since the mean direction has vanishing energy and imposing balance costs $o_P (1)$ in energy per site. For this last fact a maximizing sign, randomized by its global sign, is uniform by sign conjugation. Flip $O_P (sqrt(k))$ excess signs and use the operator norm bound. The finer scale requires better control. Here SK abbreviates the Sherrington–Kirkpatrick spin glass.

#hd[Quantitative input (Q).] Write $G_k=max_sigma H_k (sigma)$. We use
$ e_(star) - bb(E)G_k/k=o(k^(-1/2)), quad "Var"(G_k)=o(sqrt(k)). $
These follow from the upper bounds $O(k^(-2/3))$ and $O(k^(7/15))$ in #link("https://arxiv.org/pdf/2609.09103#page=5")[Aronow and Lopatto, Theorem 1.3], using their off-diagonal normalization (1.1). That preprint invokes the interval-support result of #link("https://arxiv.org/abs/2607.11756")[Lopatto]. We state this dependency explicitly. We have not independently verified those long spin-glass proofs.

#hd[Theorem 5 (fine window, using Q).] Suppose $k$ is even, $k=o(L)$ and $sqrt(k)(lambda_k-theta_2) arrow.r b_0 in RR$. Under separate caps $A<u$,
$ frac(D_2,T sqrt(L/k)) arrow.r^("law") [b_0-N/2]_+, quad N tilde.op cal(N)(0,1). $
For all other budgets the same assertion holds if $ln L=o(sqrt(L/k))$. For a joint budget with $A<u$ it also holds for odd $k$ if $k/L^(1/3) arrow.r infinity$ and the log condition holds. At exact tuning the limit has an atom of one half at zero and positive probability above every positive threshold. A weak limit at zero by itself does not imply vanishing unscaled loss on those samples.

#pagebreak()
= How to impose two constraints for little cost

#hd[Lemma 6 (using Q).] Let $H^0$ be a Gaussian orthogonal ensemble (GOE) matrix divided by $sqrt(k)$, with unscaled diagonal variance two and off-diagonal variance one. There exist signs with prescribed nearest balance such that
$ v^top H^0 v = 2 e_(star) + o_P (k^(-1/2)), quad
  w^top H^0 v = o_P (k^(-1/2)). $
Nearest balance means a fixed choice of sign sum zero, or one for odd $k$.

*Proof.* We first need many nearly optimal signs, before imposing balance. Use a common array of couplings and independently perturb each copy by the Ornstein–Uhlenbeck operation with correlation $exp(-t_k)$ to the original. Choose $t_k$ so that
$ "Var"(G_k)/k << t_k << 1/sqrt(k), $
where both comparisons mean little-oh. The expected loss evaluated on the original array is $(1-exp(-t_k))bb(E)G_k=o(sqrt(k))$ by Gaussian regression. For each fixed number of copies all their original energy deficits are therefore $o_P (sqrt(k))$, using (Q).

The normalized overlaps of distinct maximizers converge to zero. In detail, for two arrays of correlation $exp(-s)$ write $R_s$ for their maximizers' sign overlap divided by $k$. The correlation of gradients of the two maxima is
$ C(s) = (k bb(E) R_s^2 - 1)/2. $
The subtraction is for omitted diagonal terms. Except on a null set the maximizing pair of signs is unique up to a global flip. The Hermite expansion gives $C(s)>=0$ decreasing and
$ "Var"(G_k)=integral_0^infinity exp(-s) C(s) dif s. $
Indeed the degree-$n$ variance contributes $n exp(-(n-1)s)$ times itself to $C(s)$ for $n>=1$. Lipschitz continuity gives finite Gaussian gradient energy. This is the standard Gaussian covariance identity used in #link("https://arxiv.org/abs/0907.3381")[Chatterjee's disorder-chaos method]. Thus $C(2t_k)<= "Var"(G_k)/(1-exp(-2t_k))=o(k)$. This proves the overlap assertion for the copies.

Independently conjugate every array by the same uniform diagonal sign matrix and carry the maximizers along. Conditional on the original signs their rescaled imbalances form a sum of independent bounded vectors divided by $sqrt(k)$ with covariance their overlap matrix. For any fixed number of copies, that covariance tends to the identity in probability. The multivariate central limit theorem gives independent standard normals in the limit. Global sign choices before the conjugation do not matter.

#pagebreak()
= Removing the cross term

*Proof of Lemma 6, continued.* For every fixed tolerance one can first take a sufficiently large fixed number of copies to make at least one imbalance smaller than that tolerance times $sqrt(k)$ with arbitrarily high probability. Equivalently one may use a slow diagonal sequence. We also need small cross terms. To obtain these independently, first perform the preceding construction for an auxiliary GOE matrix $B$ at scale $1/sqrt(k)$ and use only the block $P B P$ in the final matrix, where $P=I-w w^top$.

For each of the finitely many candidates, repair the imbalance by flipping the necessary majority signs of smallest absolute local field $abs((B sigma)_i)$. Since $norm(B sigma)^2=O_P (k)$, a positive fraction of the majority has bounded field, uniformly in the signs. For $m$ flips the resulting change of $v^top B v$ is $O_P (m/k)$ by expansion and the operator bound on the quadratic remainder. All repairs take $O_P (sqrt(k))$ flips, preserve vanishing overlap, and cost an arbitrarily small multiple of $1/sqrt(k)$ for candidates with sufficiently small imbalance. After repair the projection to $P B P$ changes energies by $O_P (1/k)$ or less.

Complete $P B P$ with independent GOE blocks along $w$ to obtain $H^0$. Conditional on the repaired candidates, the cross terms multiplied by $sqrt(k)$ are Gaussian with covariance given by their projected overlaps, up to a vanishing contribution of the new scalar block. Thus these variables are asymptotically independent standard normals, jointly independent in the limit of the original rescaled imbalances. A fixed large number of copies makes simultaneous smallness of both coordinates likely, since a two-dimensional normal gives positive mass to every square around zero. More precisely, first bound $norm(B)$ by a fixed constant with arbitrarily high probability. The field cutoff can then be fixed uniformly. Next choose the tolerance and number of copies, and finally let $k$ grow. The diagonal of $B$ contributes $O_P (1/k)$ to every sign energy. The unrestricted maximum in the completed matrix is also $2e_(star)+o_P (k^(-1/2))$ by (Q). This proves the lemma. $square$

#note[*Why a single optimizer is insufficient.* A generic repaired maximum can have a cross term of order $1/sqrt(k)$, exactly the size of the common fluctuation. The argument uses many candidates to suppress this term. It requires no independence between a final selected optimizer and the scalar block. All candidate statements can be expressed as existence events on the final matrix.]

#pagebreak()
= Transferring the fine law to the random table

*Coupling.* For group fractions bounded away from zero one can couple the forms $g_j$ to GOE forms, uniformly, with error
$ O_P (1/sqrt(L))+o_P (1/sqrt(k)). $
The same holds for sign and mean forms and their cross terms. In the Bartlett decomposition write $Q=(sqrt(d)I+B)(sqrt(d)I+B)^top$. The strict lower triangle of $B$ consists of independent standard Gaussians. The independent diagonal entries are $chi_(d-i+1)-sqrt(d)$. Couple twice the centered chi fluctuations $2(chi_n-sqrt(n))$ to independent variance-two normals by quantiles. The mean absolute errors tend to zero uniformly for $d-k+1<=n<=d$, by the chi central limit theorem and uniform integrability. The deterministic shifts are $O(k/sqrt(d))$. For our vectors every coordinate product is $O(1/k)$, so averaging absolute diagonal errors and dividing by $sqrt(k)$ suffices. The old Gaussian matrix bound $norm(B)_"op"=O_P (sqrt(k))$ gives $O_P (1/sqrt(L))$ for the quadratic remainder. In particular the coupled mean form is $sqrt(2/k) N_k$ for a standard normal $N_k$.

*Lower bound in Theorem 5.* Denote $epsilon=1/sqrt(L)$ and $r_y=norm(y-b bold(1))$. The program value is $O_P (epsilon)$ using balance for even $k$. For the odd joint case use the adjustment on the next page, whose deterministic cost is $O(1/k^2)=o(epsilon)$. We have
$ C_j=s+epsilon (g_j/2-lambda_k/sqrt(2))+O_P (epsilon^2). $
By coercivity $r_y=o_P (1)$ and the individual upper bounds on signed costs give $abs(p-1/2)=O_P (epsilon+r_y)$. Substituting the expansion into the signed sum and keeping the square penalty yields
$ sum_j J_j >= T epsilon (lambda_k-(W_0+E)/(2 sqrt(2))) - O_P (epsilon^2). $
Indeed $g_++g_-= W_0+E - 2(p-1/2)(g_+-g_-)$, and every $O_P (epsilon r_y)$ loss is absorbed by $r_y^2/2$ with an $O_P (epsilon^2)$ remainder. This estimate holds for every partition whose positive costs sum to $O_P (epsilon)$. Use the unrestricted sign maximum and clip the aggregate at zero. After multiplication by $L$, the errors from coupling and the old reduction are negligible on the asserted scale.

#pagebreak()
= Attainment and the regime of bounded loss

*Upper bound in Theorem 5.* Apply Lemma 6 and transfer its signs to the original table. For even $k$ take both radii equal to $T$. Both signed costs equal
$ (T epsilon/2)(lambda_k-(W_0+2 e_(star))/(2 sqrt(2))) + o_P (epsilon/sqrt(k)). $
For odd $k$ under a joint budget below turnover, let $delta=p-1/2$ be $1/(2k)$. Start with $t_+ = T + h delta$ and $t_-= T-h delta$ where $h=F(T)/(x_0-T)$. Rescale both by $T/sqrt(T^2+h^2 delta^2)$ to meet the budget. At $p=1/2,t=T$ the derivatives of $p F(t)-s t sqrt(p)$ in $p,t$ are $F(T)/2$ and $(T-x_0)/2$. Thus the first-order terms cancel. The new errors $O_P (delta^2+epsilon abs(delta))$ are negligible if $k/L^(1/3) arrow.r infinity$. This establishes the stated expansion for each group. Clipping and summing give the same random positive part as the lower bound, since $sqrt(k) W_0/(2 sqrt(2))=N_k/2+o_P (1)$. $square$

#hd[Corollary 7.] Under Theorem 5, $"Pr"(D_2 <= d_0) arrow.r "Pr"(N/2>b_0)$ for every fixed $d_0>0$. Indeed, outside a strip of arbitrarily small fixed width around $N_k/2=b_0$ one side has diverging loss by the converse. On the other side both signed exponents diverge negatively and the old interpolation bound makes the raw loss vanish. The Gaussian strip probability can be sent to zero. Integer dimensions allow the tuning by rounding $k L(x_0-lambda_k/sqrt(L))^2/2$, with negligible error.

#hd[Corollary 8 (using Q).] Under separate caps $A<u$, $k>=c L$ for some $c>0$ and $lambda_k=theta_2+O(1/sqrt(L))$, one has $D_2=O_P (1)$ and $1/D_2=O_P (1)$. For the upper bound take nearest balance, costing $O(1/k)$ in fractions. The previous estimates give $O_P (1)$ after multiplication by $L$. For the lower bound use Proposition 4 on the actual winning partition, whose positive costs sum to $O_P (epsilon)$ by the old converse. The signed lower bound is $-O_P (1)$ after multiplication by $L$. The softplus bound of Section 13 then proves the claim. When $k/L$ diverges, Theorem 3 additionally gives concentration around a deterministic sequence. Its limit is open.


#pagebreak()
= Intermediate rounding under separate caps
This result needs no quantitative input (Q). Let $0<A<=u$, $k/sqrt(L) arrow.r ell in (0,infinity)$, $lambda_k arrow.r lambda$ and keep $r=2$. Define $m=sqrt(2/pi)$. With $B$ an independent scaled GOE as above and $xi$ a vector of independent standard normals, define the constrained energy profile
$ h(z)=lim_(eta arrow.b 0) limsup_(k arrow.r infinity)
 bb(E) max_(abs(q-z)<eta) v^top B v, quad q=xi^top sigma/k, quad |z|<=m. $
Here and below the signs in the definition have nearest balance. Set an empty maximum equal to zero in this definition. For fixed positive tolerance emptiness has vanishing probability.

#hd[Theorem 9.] The function $h$ is continuous, even and concave, with $h(0)=2e_(star)$ and $h(z)<h(0)$ for $z!=0$. Put $a(z)=lambda-h(z)/(2 sqrt(2))$. For a subsequence of fixed parity define $d_0=0$ for even sizes and $d_0=1/2$ for odd sizes. Then
$ frac(D_2,T sqrt(L)) arrow.r^P min_(0<=z<=m)
 max(0,a(z), frac(a(z)+abs(x_0 d_0/ell-z/sqrt(2)),2)). $
In particular at $lambda=theta_2$ the right side is strictly positive for odd sizes and zero for even sizes. A limit of zero on this scale leaves the original scale unresolved unless an additional result applies.

*Proof of the profile assertion.* Sort the marks $xi_i$ and replace them by the deterministic conditional means of the standard normal in successive probability bins of mass $1/k$. The mean absolute discrepancy tends to zero in probability by empirical quantile convergence in $L^1$ (truncate the tails and use the empirical distribution theorem). Permuting the independent GOE does not change its law. The discrepancy bounds the mark error simultaneously for every sign. Thus it suffices to work with the deterministic marks, allowing arbitrary small enlargements of tolerances. Their largest attainable $q$ tends to $m$ by assigning plus to the upper half. Intermediate values can be reached within $o(1)$ by exchanges of pairs, because the maximum absolute mark is $o(k)$. Replacing an odd size by a neighboring even size changes the mark by $o(1)$ uniformly under a single deletion and a bounded number of repairs. This follows by comparing the same quantile step functions in $L^1$. It changes normalized GOE energies by $o(1)$ in mean using the principal minor coupling and the operator bound.

#pagebreak()
= Why the profile exists

For clarity, on the deterministic marks define $h$ by the same decreasing-tolerance limsup. Fix $z$, tolerance $eta>0$ and an energy slack. Choose a sufficiently large even block of size $n$ whose expected maximum at tolerance $eta/4$ is at least $h(z)$ minus the slack. A long vector can use independent copies of this constraint on blocks of size $n$, plus a balanced remainder of size less than $n$. The sorted concatenation of their marks differs from the desired marks by mean absolute error less than $eta/2$ for large enough $n$ and total size. Indeed each block empirical law is close to the normal in one-dimensional transportation distance, convex under mixing. Use the permutation matching sorted marks. Every concatenated candidate meets the larger tolerance.

The full scaled Hamiltonian $k v^top B v$ has covariance $2 k R^2$ for sign overlap $R$. The sum of independent block Hamiltonians has the same variance and at least this covariance, by convexity of the square. Sudakov–Fernique therefore bounds the expected full maximum below by the sum of the separate expected maxima. This proves that the liminf at every larger tolerance is at least $h(z)$. The same construction with two block sizes and their proportions gives concavity. Shrinking the tolerances gives upper semicontinuity by set inclusion. Sign reversal gives symmetry. A finite concave upper semicontinuous function here is continuous up to both endpoints, by the chord lower bound at each endpoint.

Gaussian concentration for deterministic constraints follows from the $sqrt(2/k)$ Lipschitz constant in independent Gaussian coordinates. Consequently every point on the graph is approximable in probability, with an arbitrarily slowly shrinking tolerance. A finite interval cover gives the simultaneous upper envelope $v^top B v <= h(q)+o_P (1)$, clipping $q$ to the domain. To see this, at each center use a small fixed interval whose limiting upper expectation is within the desired error of its height. Shrink it to control variation of $h$ and use a finite subcover. This also transfers the definition and conclusions to the random marks.

#hd[Strict maximum.] The unconstrained sign maximum tends to $2 e_(star)$. An independently chosen balanced optimizer ignoring the marks has $q=o_P (1)$, proving $h(0)=2e_(star)$. To exclude a second maximum, consider the set of balanced signs within $delta$ of the balanced maximum in energy per site. We show that the largest absolute independent mark on this set goes to zero as $delta$ goes to zero after the size limit.

#pagebreak()
= Excluding a flat top and completing the limit

Pack the near-maximizers modulo sign at fixed distance $rho>0$ in the metric $min(norm(v-v'),norm(v+v'))$. Choose a maximal packing measurably. If it has at least $exp(c k)$ elements for $c>0$, the conditional expected maximum of their energies in an independent scaled GOE $B'$ is at least a positive constant depending only on $rho,c$. Indeed squared Gaussian distances are $4(1-R^2)/k$, so Sudakov–Fernique compares to independent normals with variance a fixed positive multiple of $rho^2/k$. Outside this event the conditional expected maximum is nonnegative. Evaluating $B+t B'$ on this packing and using its law shows that the packing-event probability times this constant is at most
$ (delta + C t^2)/t $
for any $t>0$, since the expected maximum is bounded. Take $t=sqrt(delta)$. On the complementary event the independent marks at the centers have variance $1/k$, hence their maximum absolute value is at most $2sqrt(c)$ with probability tending to one. The remaining signs cost at most $rho norm(xi)/sqrt(k)$. Let $c,rho$ be arbitrarily small. Thus no fixed nonzero mark can have maximal limiting energy.

*Proof of the loss formula.* For separate caps the optimal radius minimizing signed cost at a fixed fraction is $min(T,C_j/sqrt(p_j))$. At $C_j=s$ the minimized positive cost is bounded below by $F(T)[p_j-1/2]_+/2$ as in v1.1, Proposition 11. The perturbation of $C_j$ is $O_P (1/sqrt(L))$ uniformly, so only $p=1/2+O_P (1/sqrt(L))$ matters. The radius can be set to $T$ at cost $O_P (1/L)$ there, including at $T=u$ by completing the square.

For fixed bounded $d'=abs(G_+)-k/2$, the signed costs multiplied by $sqrt(L)/T$ become $(a plus.minus b)/2+o_P (1)$, with $a=lambda-E/(2sqrt(2))$, $b=x_0 d'/ell-Z/sqrt(2)$. Use the GOE coupling. Repairing boundedly many labels costs $o_P (1)$ in both forms. On balanced vectors the compressed GOE block has the law of the independent $B$ for the energy, and its cross term has the independent mark law by orthogonal invariance. At nearest balance the projection error vanishes. The sum of positive parts is $max(0,a,(a+abs(b))/2)$. Apply the profile, since this expression is nondecreasing in $a$. One may take $d',z>=0$ by symmetry. Decreasing $d'$ to its smallest allowed nonnegative value and decreasing $z$ proportionally can only improve the objective by concavity and symmetry. This proves the formula. $square$

#pagebreak()
= Odd supports with a common budget

A joint constraint changes the rounding scale. The next result resolves the boundary left by the sufficient condition in Theorem 5. Use $A=T<u$, odd $k=o(L)$, $ln L=o(sqrt(L/k))$, and $sqrt(k)(lambda_k-theta_2) arrow.r b_0$. Put
$ h=F(T)/(x_0-T), quad
 K=2 T h + frac(x_0 (h-T)^2,2 T), quad
 R=1/sqrt(k L)+1/k^2. $

#hd[Theorem 10 (using Q).] In the coupling of Theorem 5,
$ D_2 = [T sqrt(L/k) (b_0-N_k/2)+ frac(K L,4 k^2)]_+ + o_P (L R). $
Thus for $k/L^(1/3) arrow.r c in (0,infinity)$ the normal positive part acquires the extra shift $K/(4T c^(3/2))$ inside the brackets after division by $T sqrt(L/k)$. If the ratio tends to zero, $k^2 D_2/L arrow.r^P K/4$. For $T=1$ the constants are $h=3$ and $K=9$. Under separate caps, the old small-size odd penalty is of order $L/k$ instead.

*Proof.* Let $delta=p-1/2$, $t_+=m+q$, $t_-=m-q$ and $r_0=T^2-m^2-q^2>=0$. Write $J_+^0,J_-^0$ for signed costs with both $C_j=s$. Then
$ J_+^0 + J_-^0 = 1+(m^2+q^2)/2 + 2m delta q
  -x_0/2 sum_(i in {1,-1}) (m+i q) sqrt(1+2i delta). $
If $delta,q=O_P (sqrt(R))$ and $T-m=O_P (R)$, expansion gives
$ J_+^0 + J_-^0 =
  2T delta q + frac(x_0 (q-T delta)^2,2T)
  + (x_0/T-1) r_0/2 + o_P (R). $
Indeed expand the roots to $1 plus.minus delta-delta^2/2+O(abs(delta)^3)$ and use $2T(T-m)=q^2+r_0+(T-m)^2$. In the construction of Section 18 choose the nearest imbalance and radii. Then $q=h delta+O(delta^3)$ and $r_0=0$. The two deterministic costs are equal through second order by their sign symmetry and cancellation of the linear terms. The optimal signs of Lemma 6 make the two random corrections equal up to $o_P (R)$, since $epsilon abs(delta)=o(R)$. This gives the desired upper bound and an $O_P (R)$ trial for the program.

#hd[Finite check.] The script #raw("rounding.py") varies the imbalance and optimizes the radius difference locally in decimal arithmetic. With $T=1.38$ and $k=1,000,001$ the searched deterministic positive cost divided by $K/(4 k^2)$ was 0.999147. At $k=100,000,001$ the ratio reached 0.999991. The coefficient diverges as $T$ approaches turnover, so this calculation gives no uniform estimate in the cap.

#pagebreak()
= Why more imbalance cannot improve the correction

*Proof of Theorem 10, continued.* For a minimizer the individual costs are at most $O_P (R)$. The coercive bound first gives $r_y=O_P (sqrt(R+epsilon))$ and $abs(delta)=O_P (R+epsilon+r_y)$. Retain half the square penalty in Section 17, absorbing $O_P (epsilon r_y)$ into the rest. This bounds the signed sum below by
$ r_y^2/4 + T epsilon (lambda_k-(W_0+E)/(2 sqrt(2))) -
  O_P (epsilon^2+epsilon R). $
The unrestricted maximum under (Q) and the coupling show that the middle term is bounded below by $-O_P (R)$. Thus $r_y=O_P (sqrt(R))$ and $delta=O_P (sqrt(R))$. In particular $m-T,q=O_P (sqrt(R))$. The stochastic correction to the signed sum is bounded below by $-O_P (R)$ by the same Gram estimate. The deterministic sum is $(T-x_0)(m-T)+O_P (R)$ by its first-order expansion, forcing $0<=T-m=O_P (R)$. Each individual stochastic correction is $O_P (epsilon)=o_P (sqrt(R))$. The two deterministic linear costs
$ plus.minus (F(T) delta + (T-x_0)q)/2 $
must consequently be $o_P (sqrt(R))$ by the individual upper bounds. Hence $q=h delta+o_P (sqrt(R))$. The deterministic signed sum is at least $K delta^2+o_P (R)$. Since odd size requires $abs(delta)>=1/(2k)$, adding back the common random lower bound and clipping proves the claim. $square$

#hd[An estimate without (Q).] For even $k=o(L)$ in the log-error regime of Theorem 5, set $e_k=bb(E) G_k/k$. For bounded $lambda_k$,
$ frac(D_2,T sqrt(L/k)) =
 [sqrt(k)(lambda_k-e_k/sqrt(2))]_+ + O_P (1). $
Gaussian concentration gives $G_k/k=e_k+O_P (1/sqrt(k))$. A single uniform maximizing sign has $O_P (sqrt(k))$ imbalance, repairable at $O_P (1/sqrt(k))$ energy cost by Section 16. Compress and independently complete as there. The one cross term is $O_P (1/sqrt(k))$. Apply Sections 17–18 with these bounds. This locates a tight window around a finite-size center. It does not identify its distribution. The conclusions in Sections 19–21 also avoid (Q).



#pagebreak()
= Scope and verification

#hd[What the two analyses share.] Splitting can relieve a geometric obstruction. The Gaussian oracle exploits freedom to group the target tokens after seeing them. The learned predictor only has access to a few features of the prefix. A positive eigenvalue at a prefix assumes that its direction is known. None of the Gaussian results implies that a transformer can predict such a direction. Conversely the finite-table test makes no assumption of independence, Gaussianity or a sparse target.

#hd[Attribution and limits.] The novelty claims are limited to the stated combinations and refinements. The quadratic logistic bound, mixture score criterion, adaptive temperature scaling, SK estimates and Gaussian interpolation tools are prior work. The two-sided single and normalized pooled tests, the additive reductions, suppression of the cross term by simultaneous balance under (Q), the marked parity formula and the joint-budget lattice correction are the mathematical claims of this companion. The small empirical study is a comparison of mechanisms. No claim of first use of history scores, calibration for speculative decoding or mixtures of output probabilities is intended.

The even fine law assumes the quantitative input. The marked formula uses only the existence of the SK limit and elementary Gaussian comparisons. We have no universal constant for the original loss at $k$ comparable to or greater than $L$, no complete odd-size fine law under separate caps between the intermediate and dense regimes, and no analogous fine normal law for general $r$. The joint correction assumes a fixed cap strictly below turnover. The arguments do not transfer to a support selected for extreme table scores.

#hd[Verification.] The accompanying #raw("Fork.lean") proves the moment equivalences directly for finite forward KL, including the necessary comparison at every amplitude. It also proves branch identities and finite inequalities used in the critical analysis. The probabilistic and asymptotic arguments, including the external SK estimates, rely on the mathematical proofs and sources cited in the text. Numerical experiments do not substitute for these proofs. The code provides pinned input digests, split definitions, file-level results, failure cases, a check against a reference decoder and finite tests of the random energy formulas. See #raw("REPRODUCE.md") and #raw("FORMAL.md").

#note[*Research disclosure.* OpenAI Codex assisted with formulating the arguments, finding sources, implementing the experiments, formalizing proofs and drafting the text. The checks were conducted within this research process. They do not constitute external peer review. No model weights or source corpora are included.]
