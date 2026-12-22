#set document(title: "Sharing or widening a softmax? Forward KL under Gaussian output budgets")
#set page(paper: "a4", margin: (x: 24mm,y: 24mm),
 header: context if counter(page).get().first()>1 {set text(8.8pt,fill:rgb("375571")); [SHARING OR WIDENING A SOFTMAX? #h(1fr) GAUSSIAN OUTPUT BUDGETS #line(length:100%,stroke:0.45pt+rgb("9ab4c3"))]},
 footer: context {set text(9pt,fill:rgb("375571"));[Research manuscript  /  1.1 #h(1fr) #counter(page).display("1 / 1", both:true)]})
#set text(font:"Libertinus Serif",size:11pt,lang:"en")
#set par(justify:true,leading:0.64em)
#set heading(numbering:"1.")
#show heading.where(level:1): set text(17pt,fill:rgb("133f60"))
#show heading.where(level:2): set text(12pt,fill:rgb("14615c"))
#show link: set text(fill:rgb("125886"))
#let boxnote(body)=block(fill:rgb("edf5f5"),stroke:(left:2pt+rgb("216865")),width:100%,inset:10pt,body)
#let hd(t)=text(weight:"bold",fill:rgb("184b65"),t)
#let cell(..args)=table.cell(fill:rgb("e8f1f5"),..args)
#set table(stroke:none,inset:(x:6pt,y:4pt))
#align(center)[#text(23pt,weight:"bold",fill:rgb("123e5e"))[Sharing or widening a softmax?] \
#v(3pt)
#text(16pt)[Forward KL under Gaussian output budgets]]
#v(8pt)
#hd[Abstract.] A student language model may know several plausible continuations, yet have trouble expressing their probabilities through a short output vector. Should it use a wider vocabulary table or apply the same table several times and mix probabilities? We solve an idealized version in which the encoder can inspect the entire Gaussian table. For a sparse uniform target we obtain the optimal leading forward KL loss, including its dependence on the radius. Under a shared squared-norm budget either design can win. For arbitrary weights on a fixed independent support, a deterministic allocation problem gives the optimal loss to first order, simultaneously for every choice of weights. The construction repairs exceptional outside scores in the null space of the target rows. We derive an unscaled one-branch critical law. For multiple branches we identify a second-order transition governed by the balanced Potts ground-state energy. Adaptive grouping can drive the loss to zero while a wide branch incurs diverging loss. Integer certificates on a small pretrained table demonstrate a finite separation. A short distillation study finds substantially less benefit once the student has to produce the vectors itself.

= A choice at the last layer
Consider three vocabulary rows $-1,0,1$ and a target putting half its mass at either end. With one scalar query the product of the two endpoint probabilities is at most $1/9$. The best forward KL is $ln(3/2)$. Mixing the two queries $h$ and $-h$ equally drives the loss to zero as $h$ increases. Averaging the queries first gives the uniform prediction for every $h$.

The shared-table mixture is the Mixture of Softmaxes of Yang et al. (2018). Two passes over a width-$d$ table store half the vocabulary coefficients of a width-$2d$ table, at the same leading dense projection arithmetic for a full distribution. Each pass also needs normalization. Amplitude matters because many slightly less likely tokens together can overwhelm the desired ones.

#boxnote[*An example with a fixed total budget.* Write $L=ln(V/k)$ for the log vocabulary-to-support ratio. Give either design squared query budget $L$ and set $d/(k L) arrow.r 0.1$. For equal weights both optimal losses are $0.9 L+o_P (L)$. Give one eighth of the target words one quarter of the mass, evenly within each tier. The two-pass advantage is now at least $L/35+o_P (L)$. Increasing the width ratio to $0.55$ with uniform weights reverses the preference towards the wide head.]

These conclusions concern separately optimized queries for each target. A trained model must infer a query from context, its rows are structured, and a decoding rule may have side information. Sections 10–13 test finite fits and learning. Sections 17–22 resolve a closer comparison near the transition.

#pagebreak()
= Model and primary results

Let $W$ have $V$ rows $W_i$ in $RR^d$ with independent standard Gaussian entries. Fix a set $S$ of $k$ rows independently of $W$. We send $k$ and $V/k$ to infinity, with
$ L=ln(V/k), quad c_k=d/(k L) arrow.r c in (0,infinity). $
For a probability law $pi$ supported on $S$, a positive integer $r$ and simplex weights $alpha$, define
$ P_i=sum_(j=1)^r alpha_j exp(W_i h_j)/Z_j, quad
 Z_j=sum_(i=1)^V exp(W_i h_j), quad D_r (pi)=inf sum_(i in S) pi_i ln(pi_i/P_i). $
Use zero contributions at zero target mass. Both weights and vectors can see $W$ and $pi$. There is no token mask or free bias. Write $t_j=norm(h_j)/sqrt(L)$. The allowed set $cal(B)$ is either $0<=t_j<=a$ for every branch or $sum_j t_j^2 <= R^2$ with $t_j>=0$. The constants $a,R>0$ and $r$ are fixed. A wide comparator uses one standard Gaussian table with $r d$ columns. The results allow any coupling between the two Gaussian tables if the support is independent of both jointly. All logarithms are natural unless indicated.

#hd[Theorem 1 (uniform target).] Let $U$ be uniform on $S$, $x=sqrt(r c)$, and set $A=a$ in the separate case or $A=R/sqrt(r)$ in the total case. With $b=min(x,A)$,
$ frac(D_r (U), L) arrow.r^(P) [1-x b+b^2/2]_+, quad [z]_+=max(0,z). $
If the expression inside the brackets is positive the unscaled loss grows linearly in $L$. If negative, even $sup_pi D_r (pi) arrow.r^(P) 0$ on the same support. At equality the first conclusion only gives $o_P (L)$. See Section 7. Separate caps give the same leading uniform loss as one wide branch with cap $a$. Under a total budget the wide branch instead uses $A=R$.

#hd[Theorem 2 (all probability spectra).] Put $u=sqrt(2)$ and $F(t)=1+t^2/2$ for $0<=t<=u$. Compute $Phi_r (pi;c)$ by minimizing
$ sum_j sum_(i in G_j) pi_i (F(t_j)-z_i) $
over every partition of $S$ into $r$ possibly empty sets, $t in cal(B)$ with $t_j<=u$, and scores satisfying
$ 0<=z_i<=F(t_j) quad (i in G_j), quad
 1/k sum_(i in G_j) z_i^2 <= c t_j^2. $
Then $sup_pi |frac(D_r (pi), L)-Phi_r (pi;c)| arrow.r^(P) 0$. The supremum includes choices made after seeing all rows. Fixed equal mixture weights attain the same first order. Both statements hold simultaneously over any predetermined family of $exp(o(d))$ supports of size $k$. The distribution need not have a limiting histogram. For a fixed partition the problem is convex in the squared radii and scores. Attainment follows by compactness.

#pagebreak()
= A denominator valid after the table is seen

We give the details because the search over directions affects both the threshold and the admissible target laws. All statements in Sections 3–5 are for one support unless specified. For any fixed positive accuracy the exceptional probabilities can be taken exponentially small in $d$, with the exponent depending on that accuracy. Write $N=V-k$ and $B=W_(S^c)$. Use the Gaussian singular value estimate of Vershynin (2012, Corollary 5.35). An $m$ by $n$ standard matrix has operator norm at most $sqrt(m)+sqrt(n)+s$ and least of its $min(m,n)$ singular values at least $|sqrt(m)-sqrt(n)|-s$, except with probability at most $2 exp(-s^2/2)$. In particular all $k$ singular values of $W_S$ are $(1+o_P (1))sqrt(d)$.

#hd[Lemma 3 (lower envelope).] For each fixed $M$ and all $norm(h)=t sqrt(L)$, $0<=t<=M$, simultaneously,
$ (ln(sum_(i in S^c) exp(W_i h))-ln k)/L >= G(t)-o_P (1), quad
 G(t)=max_(0<=v<=u) (1-v^2/2+v t). $
Thus $G=F$ up to $u$ and $G(t)=u t$ thereafter. Errors in uniform bounds refer to a single nonnegative random error tending to zero in probability.

*Proof.* Take a fixed $0<v<u$ and split the outside rows into complete blocks of $n=ceil(d exp(v^2 L/2))$. Baldi and Vershynin (2021, Theorem 3.6) give in every block a centered ball of radius at least $(1-epsilon)v sqrt(L)$ inside the convex hull with failure probability at most $exp(-d)$ per block for large enough $n/d$. Here $ln V=o(d)$ and
$ ln(floor(N/n)/k)=(1-v^2/2)L+o(L). $
Each block supplies at least one projection in any chosen direction. Summing those exponentials gives the bound at this $v$ with error $epsilon v M+o(1)$. Use a fixed finite mesh inside $(0,u)$ and then take its spacing and $epsilon$ arbitrarily small. Compactness in $t$ controls the endpoints. No independence between selected queries is required. $square$

== A computable substitute for the ball theorem

Let $Psi$ be the standard normal CDF. For $n>d$ independent rows the chance a block fails to contain the centered ball of radius $s>=0$ is at most
$ 2 binom(n,d) Psi(s)^(n-d). $
Indeed, almost surely the hull is full dimensional and simplicial. Failure yields a facet whose outward signed offset is below $s$, even if the origin lies outside. Condition on its $d$ proposed vertices. For each of two normals all other rows must lie below that offset. A union bound suffices. Thus for any finite list of block sizes $n$ and thresholds $s$, take the maximum of $ln(floor(N/n)/k)/L+t s/sqrt(L)$, charging the displayed failure bound times the block count for each pair. With the sizes in the proof and $s=(1-epsilon)v sqrt(L)$, the Gaussian tail dominates the binomial logarithm. This also proves Lemma 3 directly.

#pagebreak()
= Repairing exceptional outside scores

The elementary construction for a predetermined query needs only a first moment. A teacher who chooses the weights after seeing the outside rows can align the corresponding interpolant with an outlier. We prove a simultaneous extension result for this case.

#hd[Lemma 4 (uniform extension).] Let $E$ be the span of the target rows. With probability tending to one, every unit $x in E$ admits $v in E^perp$ with $norm(v)=o(1)$ uniformly, such that for every $0<=t<=u$,
$ ln(1/k sum_(i=1)^N exp(t sqrt(L) B_i (x+v))) <= L (F(t)+o(1)). $

*Proof.* Conditional on the target rows, write $B=(A,C)$ in orthonormal coordinates of $E$ and its orthogonal complement. Fix $eta>0$ and $z=(u+eta)sqrt(L)$. For any size $m$, simultaneously over $m$-row subsets $T$, the norm of a Gaussian block $H_T$ of width $p$ is bounded by
$ H^* (m,p)=sqrt(p)+sqrt(m)+sqrt(2m ln(e N/m)+2 lambda d), $
except with probability $2 exp(-lambda d)$, by the singular value estimate and a union bound. The corresponding lower estimate for $p>=m$ subtracts the last two terms from $sqrt(p)$.

Choose $beta>0$ sufficiently small depending on $c$ and set $m=floor(beta k)$. For sufficiently small fixed $lambda>0$, the estimates imply
$ min_(|T|=m) s_"min" (C_T)>=sqrt(d)/2, quad max_(|T|=m) norm(C_T)_"op"<=2sqrt(d). $
Indeed $m ln(e N/m)/d arrow.r beta/c$. The same bounds hold for fewer rows by zero extension in the transpose. For every sufficiently small fixed $rho>0$, making $lambda$ smaller if needed,
$ H^* (m,k)+2 rho sqrt(d)< z sqrt(m). $
This follows by dividing by $sqrt(m L)$ and using $sqrt(2)<u+eta$. Hence for any $norm(v)<=rho$ at most $m-1$ entries of $A x+C v$ exceed $z$.

Moreover $norm([A x-z]_+) < rho sqrt(d)/2$ uniformly. To see this, let $m'=floor(gamma k)$ for a much smaller fixed $gamma>0$. Shrink $lambda$ again to get $H^* (m',k)<z sqrt(m')$ and $H^* (m',k)< rho sqrt(d)/2$. Thus fewer than $m'$ entries exceed $z$, and their positive excess has norm at most $H^* (m',k)$.

Minimize $norm([A x+C v-z]_+)^2/2$ on that ball. A nonzero residual $b$ would give gradient $C^top b$ of norm at least $sqrt(d) norm(b)/2$. Optimality forces $v$ to minimize the gradient's linear form, so
$ b^top (A x-z)=norm(b)^2+rho norm(C^top b)> rho sqrt(d) norm(b)/2. $
The excess bound contradicts Cauchy–Schwarz. The repaired maximum is therefore at most $z$.

#pagebreak()
= From the repaired maximum to optimal loss

*Completion of Lemma 4.* For fixed mesh $0,1/J,...,(J-1)/J$ and $s>0$ on this mesh take $m_s=ceil(k exp(s L))$. Apply the same subset estimate to $B$ with width $d$. The $m_s$-th largest projection on $x+v$ is at most
$ sqrt(1+rho^2) frac(H^* (m_s,d),sqrt(m_s))
  <= sqrt(L) (sqrt(1+rho^2) sqrt(2(1-s))+o(1)). $
For $s=0$ use the repaired maximum. Count ranks below $m_(1/J)$ by that maximum, then use intervals from $m_s$ to $m_(s+1/J)-1$, defining $m_1=N+1$. Their sizes divided by $k$ are at most $2 exp((s+1/J)L)$. Now $s+t sqrt(2(1-s))<=F(t)$ by completing the square. Summing a fixed number of terms costs $o(L)$ in the log. Let $J$ grow and $eta,rho$ decrease after the large-system limit, always choosing the constants in the order above. This proves the uniform assertion at each accuracy with exponentially small failure. $square$

== Proof of Theorem 2

*Lower bound.* For each target index choose a branch $j$ maximizing its individual probability there. Its probability dominates $P_i$, regardless of the gate. Put $q_i=[W_i h_j]_+/(t_j L)$, interpreted as zero at zero radius, and $s_j=min(t_j,u)$. On the singular value event, for each assigned set
$ sum_(i in G_j) q_i^2 <= norm(W_S)_"op"^2/L=k(c+o_P (1)). $
Writing $ell_i=-ln(k P_i)/L$, Lemma 3 gives
$ [ell_i]_+ >= [G(t_j)-t_j q_i]_+ -o_P (1)
 >= [F(s_j)-s_j q_i]_+ -o_P (1). $
For $t_j>u$ the last comparison follows by separating $q_i>=u$ and $q_i<u$. All errors are simultaneous. Replacing $ell_i$ by its positive part in a weighted sum alone could be expensive. Instead use the true loss $l_i=ln(pi_i/P_i)/L$. The positive part is 1-Lipschitz, so
$ sum_i pi_i l_i >= sum_i pi_i [ell_i]_+ -2/L. $
Indeed the two discarded terms are bounded using $pi_i [ln(P_i/pi_i)]_+ <= P_i$ and $pi_i [-ln(k pi_i)]_+ <= 1/k$, ignoring zero weights. Take $z_i=min(F(s_j),s_j q_i)$ and rescale all scores down by a common factor $1-o_P (1)$ to meet the budget with $c$. Bounded scores make this adjustment uniformly cheap. This proves the lower bound even for adaptive weights.

#pagebreak()
= Attainment and the uniform curve

*Upper bound in Theorem 2.* Choose any minimizing allocation. Replace each radius by $t'_j=(1-delta)t_j+delta t_0$ where $t_0$ is a positive constant with the equal vector feasible and $t_0<u$. Use the same $0<delta<1$ in all branches. On assigned rows prescribe scores
$ L (1-delta) z_i + [ln(k pi_i)]_+ , $
taking the lift as zero at zero mass. Set all other target rows to zero for that branch. The lift has norm at most $2 sqrt(k)$ by $[ln y]_+^2<=4y$. The minimum-norm interpolant belongs to $E$. Its norm divided by $sqrt(L)$ is at most
$ ((1-delta) sqrt(c) t_j + 2/L)/(sqrt(c)-o_P (1)) . $
Apply Lemma 4 to its direction and scale the corrected direction by the same length. The correction preserves every target score. For fixed $delta$ the slack $delta t_0$ absorbs the vanishing relative cost, including branches with small radii. Use zero for a zero interpolant. Outside mass in the partition sum is at most $k exp(L(F(t'_j)+o_P (1)))$. The target contribution is at most $2k exp(L F(t_j))$ since $sum_i max(1,k pi_i)<=2k$. Thus equal gating and the assigned branch alone give
$ ln(pi_i/P_i)/L <= F(t_j)-z_i+O(delta)+o_P (1)+ln(3r)/L $
on positive weights. Let $delta$ decrease to zero. The same events work for every choice of weights, with exponential failure bounds at fixed precision, proving also the family assertion by a union bound. $square$

== Proof of Theorem 1

Put $p_j=abs(G_j)/k$ and $y_j=t_j sqrt(p_j)$. Cauchy–Schwarz bounds the uniform mean score from branch $j$ by $sqrt(c)y_j$. If $Y=sum_j y_j$, then $Y<=sqrt(r) A$ under either budget, and $sum_j y_j^2>=Y^2/r$. The objective is therefore at least
$ 1-sqrt(c)Y+Y^2/(2r) >= 1-x b+b^2/2. $
Also it is nonnegative. Take nearly equal group sizes, all radii $t=min(b,u)$, and constant group scores $min(F(t), t sqrt(c/p_j))$. This attains the positive part up to $o(1)$, including $b>u$ where $x>=u$.

If $1-x b+b^2/2<0$, choose $0<t<min(A,u)$ and $F(t)<z<x t$. In groups of equal size up to rounding prescribe $L z+ln(epsilon+k pi_i)$ on assigned rows and zero elsewhere, for fixed $epsilon in (0,1)$. The lift has norm $O_epsilon (sqrt(k))$ by the same positive-part estimate and the constant lower cutoff. Interpolation and repair fit strictly within radius $t$ with outside sum exponentially smaller than $k exp(L z)$. Mix in proportion to the lifted group masses $sum_(i in G_j)(epsilon+k pi_i)$. Every positive target receives at least $pi_i/(1+epsilon+o_P (1))$ because each group has size of order $k$. Let $epsilon$ vanish. $square$

#pagebreak()
= At equality the scale matters

#hd[Theorem 5 (one-branch window).] Take $r=1$, $0<a<u$, $sqrt(c)=1/a+a/2$. Write $A=W_S$, $Q=A A^top$, $D=D_1 (U)$ and
$ M=(bold(1)^top Q^(-1) bold(1))^(-1/2), quad
 C_L=L(1+a^2/2)-a sqrt(L) M. $
If $C_L=O_P (1)$ then $D=ln(1+exp C_L)+o_P (1)$. In particular, for $d=c k L+beta k+o(k)$ and $L/k arrow.r tau in [0,infinity)$,
$ C_L arrow.r^("law") a(1-beta)/(2 sqrt(c)) + a sqrt(tau/2) Z, quad Z tilde.op cal(N)(0,1). $
For example, $k$ of order $L^2$ and $beta=1$ give unscaled loss tending to $ln 2$. At the same limiting ratio, shifts $plus.minus k sqrt(L)$ around $c k L$ instead give vanishing and diverging loss respectively for this choice of $k$.

*Sharp outside estimate.* Uniformly over the radius-$a sqrt(L)$ ball,
$ ln sum_(i in S^c) exp(W_i h) >= ln k + L+norm(h)^2/2-o_P (1). $
Take $a^2/2<rho<1$ and average $min(exp(W_i h-norm(h)^2/2), exp(rho L))$ over outside rows. Its expectation is between $1-exp(-Omega(L))$ and one by Gaussian tilting, since the log under the tilt has mean $norm(h)^2/2$ and variance $norm(h)^2$. For a fixed query the bounded multiplicative Chernoff bound at relative error $1/L$ has failure at most $2 exp(-"const" N exp(-rho L)/L^2)$. A net of spacing $exp(-2L)$ has log size $O(d L)$. The average is Lipschitz with constant at most $exp(rho L)(norm(B)_"op"/sqrt(N)+a sqrt(L))$ by Cauchy–Schwarz, with $B$ the outside matrix and $norm(B)_"op"/sqrt(N)=O_P (1)$. Thus the net suffices for any growth of $k$. For a query depending only on $A$, Markov’s inequality on the discarded mass gives the matching upper estimate. Here $N/V arrow.r 1$.

*Geometry.* Rotate the rows of $A$ so the first coordinate represents $bold(1)/sqrt(k)$. The Schur complement of the other rows in the rotated Gram matrix is the squared length of the first Gaussian row projected off their span. Thus $k M^2$ has chi-square law with $d-k+1$ degrees of freedom. Expansion of the square root and the ordinary chi-square central limit theorem give the displayed limit (the normal sign is immaterial). Scaling the minimum-norm constant-score interpolant to length $a sqrt(L)$ attains common score $a sqrt(L) M$. The outside estimate proves $D<=ln(1+exp C_L)+o_P (1)$.

#pagebreak()
= A dual check and budget comparisons

*Lower bound for Theorem 5.* Put $q=Q^(-1) bold(1)/(bold(1)^top Q^(-1) bold(1))$. It has sum one and $norm(A^top q)=M$. Since $norm(Q/d-I)_"op"=O_P (1/sqrt(L))$, inversion and normalization give $norm(q-U)=O_P (1/sqrt(k L))$. By invariance under rotations fixing $bold(1)$ the difference has uniform direction in the sum-zero hyperplane conditional on its nonzero length. Hence
$ 1/k sum_i |k q_i-1|^6 = O_P (L^(-3)). $
Indeed represent the direction by centered iid standard normals divided by their Euclidean length. Their empirical sixth moment is tight and their empirical variance tends to one.

For $0<lambda<1$ bounded away from one, let $v_0=(U-lambda q)/(1-lambda)$. Replace negative coordinates by zero and normalize to get $v$. The discarded part has squared norm $O_P (1/(k L^3))$ by the sixth moment, since on a negative entry $|k v_(0,i)|^2 <= |k v_(0,i)-1|^6$. Its mass is $O_P (L^(-3/2))$ and $norm(v_0)=O_P (1/sqrt(k))$. Thus $norm(v-v_0)=O_P (1/sqrt(k L^3))$, and $D_"KL" (v parallel U)<= k norm(v-U)^2=o_P (1)$. Split the log sum with outside mass $lambda$ and apply the target entropy bound with $v$. Its linear term can use $v_0$ with uniform error at most $norm(v-v_0) norm(A)_"op" a sqrt(L)=o_P (1)$. Subtract $ln k+U^top A h$. With $H_2$ binary entropy this yields
$ D >= H_2 (lambda)+lambda min_(0<=s<=a sqrt(L)) (L+s^2/2-M s)-o_P (1). $
Up to that error the linear term is $-lambda q^top A h$ and the entropy penalty is $(1-lambda)D_"KL" (v parallel U)$. Since $M/sqrt(L) arrow.r^P sqrt(c)>a$, the minimum is $C_L$ with high probability. On any event $|C_L|<=K$ take $lambda=exp(C_L)/(1+exp(C_L))$ and then let $K$ increase. Tightness suffices. For the stated shifts $C_L$ tends to negative or positive infinity by the same chi-square estimate. Use the upper bound or $lambda=1/2$ respectively. $square$

For any fixed $r$ and either budget convention, the limiting equality alone also allows both behaviors. Choose fixed ratios approaching the critical one from below and above. At step $n$, Theorem 1 lets us take $k$ and $L$ large enough that on the lower side $D_r (U)>n$, and on the upper side $D_r (U)<1/n$, each with probability above $1-1/n$. Choosing increasing sizes gives two sequences with the same limiting parameters. Sections 17–22 go beyond this diagonal argument.

== Separate caps and a common cost

For any spectrum and separate caps, sharing is at least as good to first order as widening. Take the wide optimum with radius $t$ and partition its squared scores among $r$ bins, assigning the next score to a least-loaded bin. Each load is at most the mean plus $F(t)^2$. Thus the per-bin cost after division by $k$ exceeds $c t^2$ by at most $4/k$. Rescale scores if needed. Uniformly even for $t$ near zero, one can instead add $O(k^(-1/2))$ to $t$ up to the cap and rescale by $1-O(k^(-1/2))$ when near the fixed positive cap. Increasing the radius only increases $F$. This proves the comparison. A total budget disallows this argument because duplicating $t$ costs $r t^2$.

== Where independence enters

There is no claim for arbitrary supports chosen from the table. Take the $k$ largest first coordinates and use $h=u sqrt(L) e_1$. For each fixed $epsilon>0$ the number above $(u-epsilon)sqrt(L)$ is binomial with mean much larger than $k$, so the average target score exceeds $(2-u epsilon)L$ with high probability. By Markov's inequality $ln(Z/k)<=2L+o_P (L)$ as an upper bound. Thus $D/L$ tends to zero even for $c<2$ at that cap. A target-specific mask would solve the uniform problem at zero scores. A free bias vector could implement any desired positive law via logarithms. A shared bias learned once for many contexts has different constraints.

#pagebreak()
= When specialization pays

For fixed groups and radii, the solution in Theorem 2 clips a multiple of each weight at the common group ceiling. Indeed take $z_i=min(F(t_j),pi_i/lambda)$ with $lambda>0$ chosen to fill the squared budget, or saturate all positive weights if possible. At zero budget use zero. For a competing score $y_i$, the inequality $(pi_i-lambda z_i)(y_i-z_i)<=0$ and $2 z_i (y_i-z_i)<=y_i^2-z_i^2$ prove optimality by summation. Sorting only the score magnitudes without their branch costs could change the answer.

#hd[Corollary 6 (two tiers).] Compare a wide $2d$ branch with two shared $d$ branches, total squared budget $L$. Let $f k$ words have mass $H/k$, the rest $B/k$, with $H>B>0$, $m=f H$, $f H+(1-f)B=1$. If $c<=f(1-f)$, then
$ (D_"wide"-D_2)/L >= c(H-B)(1/2-m) -o_P (1). $
To prove this write $M=k sum_i pi_i^2=m H+(1-m)B$. The wide weighted score is at most $sqrt(2c M)t$ by Cauchy–Schwarz. Completing the square gives loss at least $1-c M$ in the allocation problem. Separate the tiers and use squared radii $c/f,c/(1-f)$ with constant scores equal to their squared radii. These obey the total budget and ceiling, yielding loss $1-c(H+B)/2$. Subtract. Rounding group sizes and renormalizing gives the same limit by rescaling and continuity. If $m>=1/2$ this particular comparison gives no strict advantage.

#hd[Corollary 7 (general spectra at small width).] Partition into two groups of positive masses $m_j$ and define $w_i=k pi_i$, $Q_j=sum_(i in G_j) pi_i w_i$, $H_j=Q_j/m_j$. Use
$ t_j^2=c Q_j/m_j^2, quad z_i=c w_i/m_j. $
This fits whenever $sum_j t_j^2<=1$ and $c max_(i in G_j) w_i <=m_j$ for both groups. Its gain over the wide lower bound is $c (H_1-H_2)(1/2-m_1)$. In particular every fixed nonconstant finite histogram with positive frequencies and weights admits strict improvement for all sufficiently small positive $c$. Isolate a positive fraction of the highest tier of mass below half, retaining some lower weights outside. Even a heavy top tier can be split. The result extends to changing histograms with the same inequalities and a positive limiting margin. It is sufficient, with Theorem 2 supplying the full optimization criterion. Equal weights and $R=1,c=0.55$ instead give losses $1-sqrt(0.55)+1/4$ versus $1-sqrt(1.1)+1/2$ for sharing and widening, respectively.

== A finite grid with a discretization bound

Round each radius down by less than $Delta$ and scale assigned scores by the new-to-old radius ratio (keep zeros at radius zero). This preserves the ceiling since $F(t)/t$ decreases up to $u$. The weighted loss increase is at most $Delta sqrt(r c M)$ by Cauchy–Schwarz within and then across groups, with $M=k sum_i pi_i^2$. Enumerating integer splits of equal-weight levels gives a finite algorithm. The supplied two-branch implementation uses prefix minima for the second radius. This bound concerns discretization in exact arithmetic. Runtime still grows with the product of the level counts plus one per level.

For example, eight weights of $3/40$ and 32 of $0.5/40$ give $m=0.6$. At $c=0.05$ the total-budget grid with spacing $1/512$ assigns just two heavy words to one branch. The estimated costs are 0.87964 shared and 0.90000 wide, with discretization allowance below 0.00088 for each. These values evaluate the deterministic program at $k=40$. Corollary 7 also proves strict asymptotic improvement by taking a group of mass $0.3$ within that tier across repeated copies.

#pagebreak()
= Finite tests and strict certificates

For a bounded single branch with logits $A h+b$ and radius $R$, convexity at a feasible $h$ brackets the optimum between $f(h)-g^top h-R norm(g)$ and $f(h)$, where $f$ is KL and $g$ its gradient. Multi-branch fits give only upper bounds. We use both signs of this asymmetry throughout.

== Gaussian checks

We draw a $V$ by $2d$ standard normal table, fix the first $k$ rows, and fit the wide head on the full table. We reuse the left or right half, or a fresh independent width-$d$ table twice. Both designs have squared budget $L$. We also relax the mixture to $L$ per branch. A slack coordinate parametrizes each ball. We use L-BFGS from random directions, fixed equal gates, and retain the joint fit as an incumbent for the relaxation. The wide convex bracket width is below $10^(-4)$ nats. These are floating-point comparisons. Each entry counts mixture candidates below the wide tangent estimate. Tiers are as on page 1.

#align(center)[#table(columns:6,align:(left,right,right,right,right,right),
cell[$V$],cell[$k$],cell[$d$],cell[Targets],cell[Total],cell[Separate],
[2,048–65,536],[128],[35, 62, 79],[both],[24/24],[24/24],
[2,048 and 8,192],[64],[22 and 31],[uniform],[30/36],[31/36],
[2,048 and 8,192],[64],[22 and 31],[tiers],[26/36],[26/36],
[4,096],[32],[85],[both],[1/36],[28/36],
[8,192],[32],[248],[both],[0/36],[7/36],
)]
The first row uses only the left half, four seeds per size. An earlier fixed construction along group means lost all twelve tier cases there. The remaining rows use six new seeds per size and three column choices per seed. Comparisons share tables and are dependent. For $k=128,V=65536$ the mean normalized uniform losses are 0.9011 wide and 0.8759 jointly fitted. The limit at $c=0.1$ is 0.9 for both. With $k=32,V=8192$ the corresponding means are 0.0669 and 0.2179, compared with limits of 0 and about 0.0668 at $c=1.4$. These regimes provide no uniform finite approximation rate.

#align(center,image("uniform.svg",width:94%))

== A test on a fixed learned table

Take the stored half-precision output matrix $A$ of Pythia-14m as exact (50,304 rows, including padding). Sample four sets each at $k=16,32$ without replacement within a set from 18,350 lowercase English-form tokens. For all eight sets the target and outside convex hulls intersect. A strict top-$k$ separation is impossible for any query. This ranking test alone says little about KL. We therefore certify the stronger comparison on the next page.

#pagebreak()
= Certifying a loss gap in exact arithmetic

#hd[Proposition 8 (eight specified supports).] For each sampled set, every single $A h$, even with unrestricted $h$, has uniform forward KL more than 0.88 bits above a feasible equal mixture of two LayerNorm outputs at temperature one. This is a computer-assisted statement about the pinned checkpoint and sets in #raw("certify.py").

*Single branch.* Construct a distribution $q$ on all rows with $A^top q=A^top U$. Nonnegativity of $D_"KL" (q parallel P)$ implies $D_"KL" (U parallel P)>=H(q)-ln k$ for every such softmax. Append a constant coordinate to every row and multiply by $2^24$ to obtain integers $X$. Round a proposed matching law to nonnegative integer weights $n$ at scale $T=2^57$. Take a square matrix $B$ of 129 selected columns of $X^top$ and residual $e=X^top (T U-n)$. Check an integer approximate inverse $Y$ with $D=2^64$ and
$ E=norm(D I-B Y)_infinity<D, quad
 r=ceil(norm(Y)_infinity norm(e)_infinity /(D-E)) < min_(j in J) n_j . $
Here matrix norms are maximum absolute row sums. The geometric series gives $norm(B^(-1)e)_infinity<=r$, so adding the exact correction on $J$ preserves positivity there and enforces mass and moments. If $l_i,h_i$ bound each corrected weight, a lower bound on entropy in bits is
$ sum_i l_i (57 dot 32-"bitlength"(h_i^32))/(32T). $
Use $n_i plus.minus r$ on $J$, $n_i$ elsewhere. Zero terms contribute zero. For ranking, use a second pair of nonnegative laws on disjoint sides with positive target weights, allowing unequal target weights. The constant coordinate ensures equal total mass after outside correction.

*Mixture.* Use logits $A (gamma ⊙ x+b)$ with elementwise gain, stored LayerNorm shift and centered rational $x$ of squared norm strictly below 128. Every such $x$ is realized by normalization with positive epsilon via scaling the centered input. Round coordinates on a dyadic grid and subtract the exact mean. For a logit $-t$ relative to its maximum, bracket the exponential by
$ [1-t/N]_+^N <= exp(-t) <= (1+t/N)^(-N), quad N=2^18. $
Round outward with 90 fractional bits at each squaring. Divide by the upper sum and average the resulting lower probabilities $P'_i$. For $product_(i in S) k P'_i=a/b$ the loss in bits is at most $(1+"bitlength"(b)-"bitlength"(a))/k$. All inequalities deciding the comparison are checked with integers. Candidate discovery uses floating point. Each certified difference exceeds 0.8854 bits by an exact rational comparison. Nothing here establishes that a context encoder can find these queries.

#pagebreak()
= Giving the optimizer the teacher distribution

We use Pythia-70m as teacher and Pythia-14m as student with matching vocabulary maps and identical tokenizations on all inputs. We use Python 3.11.9 documentation and source, treating them as held out from our adaptation experiments only. Pretraining overlap is unknown. We keep all 50,304 logits. From each of four files (documentation and code for #raw("statistics") and #raw("csv")) take 16 disjoint 65-token blocks and predict after positions 16, 32, 48 and 64 within each. The 256 contexts overlap within blocks.

Freeze the student's final gain, shift and table. Optimize one or two normalized inputs separately per context in the closed ball of radius $sqrt(128)$, centering before the gain. The two-way probability mixture uses equal weights. The original teacher averages 0.7880 mass on its 32 largest entries. We also permute its probabilities across all rows with one common shuffle, condition on the top 32, or make those 32 equiprobable. The statistic below is mean forward KL in nats. Each pair of single columns gives a tangent lower estimate and an attained value. The mixture uses the best per-context candidate from random initialization, a perturbation of the single solution, and the duplicated single solution. For natural targets at temperature one we include a fit sharing squared budget 128. Fits use 300 limited-memory steps and binary64 reevaluation of final directions.

#align(center)[#table(columns:7,align:(left,right,right,right,right,right,right),
cell[Target],cell[Low],cell[One],cell[Two],cell[Cold low],cell[Cold one],cell[Cold two],
[Natural],[.1319],[.1348],[.0880],[.1316],[.1385],[.0873],
[Permuted],[2.3585],[2.3594],[1.5682],[2.3648],[2.3671],[1.4937],
[Top 32],[.0772],[.0774],[.0237],[.0144],[.0162],[.0012],
[Flat 32],[.2962],[.2963],[.0585],[.0617],[.0622],[.0018],
)]
Cold means temperature 0.5 with a new fit. The natural two-way candidate beats the single tangent estimate in 222 of 256 contexts at temperature one. Mean advantage against this estimate is positive on each file. The joint-budget candidate alone averages 0.0997, with 206 wins. These budgets concern inputs before the learned affine map, so they do not equal the Gaussian score budgets. The original student's loss here is 0.8312. Most of the distance to the teacher persists for reasons a better output representation alone may never address.

The permuted and natural targets have identical spectra yet very different losses. Both have full nominal support, outside the sparse regime of Theorem 2. A spectrum alone cannot predict a learned table's behavior. Cold fits reveal optimization sensitivity. On top-32 targets a random two-way start averaged 0.0246, losing to the cold single solution. Perturbing that solution gave 0.0012. In a separate 15-pair check on hand-grouped words, the cold single fit beat every fixed temperature-one group construction. Winning against a specific initialization or grouping does not establish a family lower bound.

#pagebreak()
= Learning to predict without the teacher

A frozen 14m body supplies student states. We train output heads on full soft targets from the 70m teacher using AdamW without decay. Each trial sees the same 128-position minibatches as its same-seed competitors. No target, group, or teacher is input to the test-time predictor. We use 24,576 training positions from source and documentation for #raw("argparse, pathlib, subprocess, random") and 2,048 validation positions from #raw("heapq"). Validation KL selects one learning rate per seed. A pilot used 192 updates, two rates and three seeds, testing on #raw("gzip, textwrap, tarfile"). An extended comparison used 384 updates, three rates and three new seeds, testing on #raw("string, fractions, shutil"). The two test sets each contain 6,144 positions. The change between rounds combines several factors.

#align(center)[#set text(size:9.7pt)
#table(columns:8,align:(left,right,right,right,right,right,right,right),
cell[Head],cell[Trained],cell[Stored M],cell[KL],cell[NLL],cell[ECE],cell[Top 1],cell[Four],
[Original],[0],[6.44],[.9043],[4.3358],[.0178],[.3078],[.0286],
[Temperature],[1],[6.44],[.9029],[4.3384],[.0162],[.3078],[.0286],
[Word bias],[50,305],[6.49],[.8506],[4.2718],[.0137],[.3089],[.0282],
[Linear],[16,385],[6.46],[.8635],[4.2724],[.0149],[.3129],[.0278],
[MLP],[32,769],[6.47],[.8601],[4.2657],[.0160],[.3148],[.0273],
[Equal mix],[32,769],[6.47],[.8598],[4.2644],[.0166],[.3147],[.0271],
[Max logits],[32,769],[6.47],[.8558],[4.2593],[.0147],[.3145],[.0280],
[Gated mix],[32,897],[6.47],[.8588],[4.2615],[.0177],[.3162],[.0276],
[Train table],[6,438,913],[6.44],[.8129],[4.2261],[.0146],[.3162],[.0302],
[Wide],[12,894,209],[12.89],[.8185],[4.2353],[.0143],[.3154],[.0295],
)]
Extended seed means. Counts cover head coefficients only. KL and next-token NLL are in nats. ECE uses ten equal confidence bins. Four is exact greedy agreement on nonoverlapping four-token continuations under their original prefixes. It is equivalent to all four teacher-forced top predictions being correct. No code execution or long-form task is evaluated.

All adapters learn a common scalar temperature. Linear and MLP use residual maps of normalized states. Equal mix adds two linear residuals and averages probabilities. Max takes the tokenwise maximum before a single softmax with matched parameter count and dense matrix arithmetic. Gating adds a learned scalar logit per state. The trainable table starts at the student table. Wide adds 128 nonlinear features and a second trainable table initially zero. This comparison tests training recipes without the theorem's norm constraints.

In the pilot, equal mix lost to the same-size MLP in all three seeds (mean NLL 4.2273 versus 4.2227). The extended ordering against the MLP depends on the file. The trainable table beat equal mix on 11 of 12 files by seed-average NLL. The exception was the pilot source file for #raw("tarfile"). The two-pass maximum also beat equal mix in all three extended seeds. These small dependent samples support no broad training recommendation.

#pagebreak()
= Costs, interpretation and limits

On a single RTX 4060 Laptop GPU, the extended sweep took about 197 seconds of summed training-loop time after body features were cached. We used full target softmaxes from cached teacher states. The table reports selected-run averages over seeds. MiB is peak allocated training memory above the pre-loop allocation including the loaded head and cached states. It omits those resident tensors. Times exclude downloads, compilation, feature preparation and validation. Training times include teacher logits and AdamW updates.

#align(center)[#set text(size:10pt)
#table(columns:6,align:(left,right,right,right,right,right),
cell[Head],cell[Train s],cell[Extra MiB],cell[Full ms],cell[Contexts/s],cell[Draw ms],
[MLP],[1.42],[123],[6.82],[1173],[7.16],
[Equal mix],[4.24],[275],[6.99],[1146],[7.27],
[Max logits],[2.59],[285],[6.76],[1184],[7.41],
[Gated mix],[4.42],[322],[7.22],[1108],[7.82],
[Train table],[1.94],[173],[7.61],[1052],[8.35],
[Wide],[3.29],[248],[7.07],[1136],[7.63])]
Full is a synchronized batch of eight 64-token contexts, from device input IDs through the complete student body and last-position log probabilities. Draw also starts at the IDs and ends at an untruncated sampled token per context. For mixtures we form both short vectors but select a branch before vocabulary projection. We report means of per-run medians over 20 repeats after six warmups and average the corresponding per-run rates. The reference body uses binary32 for timing. This is a prefill workload without tokenization, caching across calls or optimized kernels. Short-run noise and execution order preclude speed claims. A clean rerun of the extended sweep gave a 29.04 ms median for the wide head in seed 60, compared with 6.68 ms in the displayed sweep for that seed. All validation and test quality entries were unchanged. Training and inference use different precision for body evaluation as detailed in the replication files.

Two full projections require about $2 V d$ multiply-accumulates at the vocabulary layer versus $V d$ for a single narrow head. A single draw from a mixture has the correct law by conditioning on the branch. Mixture-level nucleus selection, beam scores and full-distribution distillation generally need more information. An external candidate mask, a learned retrieval stage or adaptive per-word offsets would change the question.

#boxnote[*Practical implication.* For frozen heads, test the single-branch tangent bound and attainable mixtures on the same teacher words before training. Reallocating mass to random tokens can exaggerate the gap. If retraining the existing table is affordable, include it as a baseline. In these trials the gain from doing so exceeded the gain from adding a second frozen-table pass.]

The finer scale at the shifted mixture threshold, growing branch counts and predictive guarantees for learned tables remain open. No estimate here implies a benefit for production decoding, reasoning or downstream accuracy.

#pagebreak()
= Relation to earlier results

#hd[Architecture and probability control.] #link("https://arxiv.org/pdf/1711.03953#page=4")[Yang et al., ICLR 2018, §2.4] already give the shared output rows and mixture over probabilities. #link("https://proceedings.iclr.cc/paper_files/paper/2026/file/d9b42c5f263a3f7486e50b84d6bbc0d3-Paper-Conference.pdf")[Basri and Jacobs, ICLR 2026] study the probabilities of the leading tokens. Proposition 1 and Corollary 1 analyze a row-space construction. Their distributional calculation invokes an independence approximation after (7). For a fixed desired logit vector $y$, the exact conditional outside scores of the minimum-norm solution are independent centered normals of common variance $y^top Q^(-1)y$. Unconditionally the scores share this random scale. The Schur complement argument in Section 7 gives its law $norm(y)^2/chi^2_(d-k+1)$.

Proposition 2 and Corollary 2 address probability ratios and a small outside mass by scaling and shifting the target logits. An exact conditional target with outside mass $delta$ immediately has KL $-ln(1-delta)$. Hence part of the sufficient direction is already present. Section 5, including Corollary 3, allows table design for ranking. Section 6 explicitly optimizes the orthogonal component by linear programming. Appendix D assigns real probability values to random tokens. These analyses leave open the minimum loss under finite radii allowing arbitrary adaptive probability mixtures. The ranking condition need not follow from small mean KL. #link("https://aclanthology.org/2022.acl-long.554/")[Chang and McCallum, ACL 2022, Theorems 1–2] already relate exact and approximate dependencies among output embeddings to restrictions on word probabilities.

#hd[Random faces.] The weak simplex threshold in #link("https://arxiv.org/pdf/math/0607364")[Donoho and Tanner, Theorems 1.2 and 1.6] gives a shorter unbounded sufficiency argument. Here $ln(V/d) tilde.op L$ and $ln(V)/d arrow.r 0$. When $r c>2$, each predetermined balanced block of about $k/r$ vertices spans a surviving simplex face with high probability by exchangeability of the vertices and the expected fraction of faces. Union over fixed $r$. By #link("https://arxiv.org/pdf/1008.0204#page=7")[Montúfar, Lemma 7 and Remark 8], the exponential-family closure then contains each block law. Mixing recovers the whole target in the closure. #link("https://arxiv.org/pdf/1704.04968#page=9")[Kabluchko and Zaporozhets, (1.23) and Theorem 1.4] give face expectations through absorption probabilities. Failure of one partition does not exclude approximation by another.

#hd[Uniformity.] #link("https://arxiv.org/pdf/2102.10148#page=7")[Baldi and Vershynin, Theorems 3.5–3.6] supply face thresholds and the round core. Lemma 3 is a blocking consequence. #link("https://arxiv.org/pdf/1011.3027#page=21")[Vershynin, Corollary 5.35] supplies the singular value estimates throughout. #link("https://arxiv.org/pdf/0909.0717#page=8")[Har-Peled and Sharir, Theorem 2.11] discuss relative approximation for range spaces, an alternative route to counts with appropriate sampling hypotheses. #link("https://arxiv.org/pdf/2304.14964#page=2")[Lucibello and Mézard, PRL 2024, (5)] already show the quadratic and extreme-value regimes for a Gaussian noise partition with an independent probe.

#pagebreak()
= Scope of the contribution and reproducibility

#hd[Related objectives.] #link("https://arxiv.org/abs/1207.3399")[Montúfar and Rauh] study approximation errors averaged over priors on the simplex. In rate-distortion terms our source alphabet of contexts has no coding-rate constraint. The codewords are distributions from a fixed continuous family, and the encoder can optimize separately for each target. Our loss takes an infimum for a given matrix before considering randomness. A rate-distortion bound for a finite codebook would need an extra discretization and a matching construction.

#link("https://arxiv.org/pdf/2106.03764")[Likhosherstov, Choromanski and Weller, Theorem 1] address sparse attention constructions with probability ratios. #link("https://proceedings.mlr.press/v306/wang26jx.html")[Wang et al., ICML 2026] study designed top-list embeddings and #link("https://arxiv.org/pdf/2605.23556")[Bangachev et al.] study maximal margins. #link("https://arxiv.org/abs/2605.08505")[Bruno et al.] fix a query with random spherical keys. #link("https://arxiv.org/abs/2611.40895")[N. Yang] studies noise averaging in fixed dimension, and #link("https://arxiv.org/abs/2608.26052")[Conangla Planes] constrains the rank of an attention update. Closely related language-model questions concern #link("https://arxiv.org/abs/2404.07647")[saturation] and #link("https://arxiv.org/abs/2603.10145")[backpropagation]. #link("https://arxiv.org/abs/2610.02749")[Wikum et al.] separate query learning from retrieval geometry.

#hd[What we claim.] The uniform-target curve combines established geometric and analytic ingredients with an adaptive loss converse. Our main contributions are the simultaneous allocation formula, including its small orthogonal repair, the budget-sensitive comparisons for general weights and the critical laws. Sections 17–22 connect the optimized loss to a known spin glass constant via a target-only approximation, stability and rebalancing. We claim neither the architecture nor the constant two as new. The eight certificate instances give a separate finite result. Literature comparisons are based on accessible public versions. We could not check the complete OpenReview discussion.

#hd[Verification.] The companion code includes the exact integer checks, group optimizer, raw diagnostic rows and training recipes. Model inputs are #link("https://huggingface.co/EleutherAI/pythia-14m/tree/cf967c0a9a04383db6f7b1108d86b2962634b4ac")[Pythia-14m] and #link("https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42")[Pythia-70m] from EleutherAI (see #link("https://arxiv.org/abs/2304.01373")[Biderman et al.]) and #link("https://github.com/python/cpython/tree/v3.11.9")[CPython v3.11.9]. Lean checks finite deterministic arguments, including the mixture lower bound given score and partition-function estimates, the correction contradiction conditional on stationarity and norm bounds, and finite allocation, entropy and critical stability inequalities. The Gaussian events, limits, link to the checkpoint and integer execution remain outside Lean.

#hd[Disclosure.] OpenAI Codex was used throughout the research, including problem development, derivations, programming, formal verification and writing. This manuscript has not undergone external peer review. The training results are exploratory and limited to the configurations described.

#pagebreak()
= A sharper formula for uniform targets

First-order equality can conceal a substantial difference. Write $A$ for the effective cap of Theorem 1 and $T=min(A,sqrt(2))$. At $A=1$ and $r=2$, suppose
$ sqrt(2 d/(k L))=3/2 - 1/(3 sqrt(L))+o(1/sqrt(L)), quad k/sqrt(L) arrow.r infinity. $
Both losses divided by $L$ tend to zero. Yet under separate caps the wide loss grows like $sqrt(L)/3$, while the shared loss tends to zero. This example uses groups chosen after seeing the target rows. The relevant fluctuation comes from the Gram matrix of the target rows.

#hd[Proposition 9 (additive approximation).] Put $Q=W_S W_S^top$. For a partition into $r$ groups write $p_j=abs(G_j)/k$ and let $e_j$ be its group indicator divided by $sqrt(|G_j|)$. For an empty group set $e_j=0$. Define
$ C_j=sqrt(e_j^top Q e_j/(k L)), quad y_j=t_j sqrt(p_j), quad
 B_k=min sum_j [p_j + y_j^2/2-C_j y_j]_+. $
Minimize over all partitions and radii in $cal(B)$ with $t_j<=u=sqrt(2)$. Under the basic assumptions of Section 2,
$ D_r (U)=L B_k + O_P (ln L). $
For separate caps $a<u$ the remainder is $O_P (1)$. This finite random program uses only the $k$ target rows. It may require exponential search.

*Quantitative denominator.* In Lemma 3 take a regular mesh of $O(L)$ points with spacing at most $1/L$ from zero through $u-6 ln(L)/L$. Use blocks of $n=ceil(d L^3 exp(v^2 L/2))$ and the facet bound at $s=v sqrt(L)$. Uniformly, $n/d>=L^3$, $ln binom(n,d)=O(d L)$ and
$ (n-d)(1-Psi(s)) >= "const" dot d L^(5/2) $
by the Gaussian tail bound $1-Psi(s) >= "const" dot exp(-s^2/2)/(1+s)$. There are at most $O(L V)$ blocks in total. Even at the last point $N/(n k)$ tends to infinity since $6u>4$. Counting complete blocks and moving to the nearest available mesh point gives the lower log normalizer $ln k+L G(t)-O(ln L)$ uniformly for bounded radii. At separate caps below $u$, Section 7 gives an $o_P (1)$ lower error instead.

*Converse.* Assign each word to its best branch as before. The sum of $-ln(k P_i)$ over a group, divided by $k$, is bounded below by
$ L (p_j G(t_j) - C_j t_j sqrt(p_j)) - p_j O(ln L), $
since the sum of group logits is at most $sqrt(k p_j) norm(W_S^top e_j) t_j sqrt(L)$. Clipping these group bounds at zero costs at most one additional nat overall, by $[ln(k P_i)]_+/k <= P_i$. For $t_j>u$ clipping the radius to $u$ can only decrease the positive part because $G(t)=u t$ there. This proves the lower bound.

#pagebreak()
= Attainment and the balanced Potts energy

*Proof of Proposition 9, continued.* Select a minimizing partition and radii using only $Q$ (a measurable approximate minimizer with error $L^(-2)$ also suffices). For a nonempty group, interpolate the constant $s_j$ on it and zero on every other target, using the minimum-norm solution of length $t_j sqrt(L)$. Then
$ s_j=t_j sqrt(L)/sqrt(k p_j e_j^top Q^(-1) e_j), quad
 p_j s_j=L y_j C_j+O_P (1). $
Indeed $Q/d=I+E$ with $norm(E)_"op"=O_P (1/sqrt(L))$. For every unit $e$, expansion of the inverse gives
$ (e^top (I+E)^(-1)e)^(-1/2) = 1+e^top E e/2+O_P (1/L)
  =sqrt(e^top (I+E)e)+O_P (1/L). $
This holds uniformly, including for groups chosen from $Q$. The outside sum is at most $K k exp(L F(t_j))$ for all used branches with $K=O_P (1)$, $K>=1$, by conditional expectation and Markov. Use gate $p_j$. The assigned component alone bounds group loss above by
$ p_j ln(1+ ((1+K)/p_j) exp(L F(t_j)-s_j)). $
This upper expression differs from $p_j [L F(t_j)-s_j]_+$ by at most $p_j ln((2+K)/p_j)$. Sum and use entropy at most $ln r$. Moreover if $p_j$ stay bounded below and every exponent tends to minus infinity in probability, the raw loss vanishes. $square$

== The energy and its normalization

Let $Z$ be real symmetric with independent standard Gaussian entries above the diagonal and independent $N(0,2)$ diagonal. Let $v_j$ be the unnormalized indicator of group $j$. Define
$ Gamma_r=lim_(k arrow.r infinity) k^(-3/2) bb(E) max_"balanced" sum_j v_j^top Z v_j, $
where sizes differ by at most one. This is $sqrt(2)$ times the balanced Potts ground-state constant in the ordered-pair normalization of #link("https://arxiv.org/pdf/1512.00370#page=2")[Panchenko, (4)]. Indeed $Z$ has the law of $(X+X^top)/sqrt(2)$ for iid standard Gaussian $X$. See #link("https://arxiv.org/pdf/1703.03455#page=6")[Jagannath, Ko and Sen, (1.7) and Corollary 3] for constrained limits with shrinking tolerances. We give a short justification for exact balance and our normalization.

For multiples of $r$ the expected maximum with factor $k^(-1/2)$ is superadditive. Restrict to assignments balanced separately on two blocks. The full Gaussian process has covariance $2 k sum_(a,b) R_(a b)^2$ where $R$ is the table of joint label proportions for two assignments. The sum of independent block processes has at least this covariance by convexity and the same variances by balance. The Sudakov–Fernique inequality gives the assertion. Variance $2 k/r$ and at most $r^k$ assignments bound the expectation by $O(k)$, so the normalized limit exists.

#pagebreak()
= The cost of adaptive grouping

Changing $m$ labels changes the normalized energy by $O(sqrt(m/k)) norm(Z/sqrt(k))_"op"$ by Cauchy–Schwarz on the indicators. The norm has bounded second moment by Gaussian matrix bounds. Deleting fewer than $r$ rows to reach a multiple of $r$, and rebalancing at most $O(r)$ labels, thus changes the optimum by $o(1)$ in mean, using the same coupling to extend an assignment back. The normalized maximum is $sqrt(2/k)$-Lipschitz or better in the iid entries of $X$ by the Frobenius norm. Gaussian concentration yields convergence in probability too.

For $r=1$, $Gamma_1=0$. For two groups use signs $sigma_i$. The energy before normalization is
$ tr(Z)+sum_(i<j) Z_(i j)+sum_(i<j) Z_(i j) sigma_i sigma_j. $
The first two terms vanish after normalization. This identifies $Gamma_2$ with the usual Sherrington–Kirkpatrick maximum in the unordered-pair convention. The unrestricted maximizer is almost surely unique up to sign by continuity and a finite union bound. Fix its first sign. Invariance under sign conjugation makes the remaining signs uniform, hence $O_P (sqrt(k))$ flips suffice for balance. See also #link("https://arxiv.org/pdf/1503.03923")[Dembo, Montanari and Sen] on the balanced model. An elementary lower bound suffices for our example. Sequentially choose each sign to agree with its field from earlier signs. The expected increment is $sqrt(2(i-1)/pi)$ and sign symmetry again permits rebalancing, as detailed in Section 22. Thus $Gamma_2 >= (2/3)sqrt(2/pi)$. For $r>2$ optimize the first two labels within a predetermined fraction $2/r$ and fix the others, giving $Gamma_r >= (2/r)^(3/2) Gamma_2>0$.

== Coupling to the target Gram matrix

Set $H=(Q-d I)/sqrt(d k)$. One can couple $H$ and $Z/sqrt(k)$ with operator difference $o_P (1)$ whenever $k/d arrow.r 0$. In the Bartlett decomposition write $Q=(sqrt(d) I+B)(sqrt(d) I+B)^top$. By successive orthogonalization, $B$ is lower triangular with independent standard normals below the diagonal and independent diagonal entries $chi_(d-i+1)-sqrt(d)$. The diagonal maximum in absolute value is $O_P (sqrt(ln k)+k/sqrt(d))=o_P (sqrt(k))$ by Gaussian norm tails. The strict triangle has norm $O_P (sqrt(k))$ by a fixed quarter-net on each unit sphere and Gaussian tails for each bilinear form of variance at most one. Use its lower entries for $Z$. The diagonal discrepancy vanishes after division by $sqrt(k)$, and $norm(B B^top)_("op")/sqrt(d k)=o_P (1)$.

Consequently with $g_j=e_j^top H e_j$, the balanced maximum of $r^(-1) sum_j g_j$ converges in probability to $Gamma_r$. Indeed $p_j=1/r+O(1/k)$ and $sum_j p_j g_j$ is the coupled normalized energy. Any partition with $p_j=1/r+o_P (1)$ has average at most $Gamma_r+o_P (1)$ by moving $o_P (k)$ labels. We use only this operator coupling, with no total variation approximation. A related large-load Hopfield to SK free energy comparison is due to #link("https://arxiv.org/pdf/1108.4771")[Zhao].

#pagebreak()
= A second-order transition

#hd[Theorem 10.] For either budget convention let $T=min(A,u)$, $F_0=F(T)$, $x_0=F_0/T$ and $theta_r=sqrt(r) Gamma_r/2$. Suppose
$ sqrt(L)(x_0-sqrt(r c_k)) arrow.r lambda in RR, quad k/sqrt(L) arrow.r infinity. $
Then
$ frac(D_r (U), sqrt(L)) arrow.r^P T [lambda-theta_r]_+. $
If $lambda<theta_r$, the unscaled loss tends to zero. At $lambda=theta_r$ the formula alone gives only $o_P (sqrt(L))$. In particular $theta_2>=2/(3 sqrt(pi))>1/3$, proving the example in Section 17 by applying the theorem again to one wide branch under separate caps. For a common budget use the appropriate $A$ for each design.

*Proof.* Put $s=x_0/sqrt(r)$, $b=T/sqrt(r)$. For each nonempty group in Proposition 9,
$ C_j = s + (g_j/2-lambda/sqrt(r))/sqrt(L)+o_P (1/sqrt(L)). $
This is uniform since $norm(H)_"op"=O_P (1)$ and $C_j^2=c_k+sqrt(c_k/L) g_j$. Use $C_j=s$ on empty groups in the cost. A balanced split with $t_j=T$ gives $B_k=O_P (1/sqrt(L))$. All feasible points satisfy $sum y_j<=r b$ by the budget and Cauchy–Schwarz. Since $s>=b$ and $r(s b-b^2/2)=1$,
$ sum_j [p_j+y_j^2/2-C_j y_j]_+
 >= 1/2 sum_j (y_j-b)^2 + sum_j (s-C_j)y_j. $
Hence every minimizer has $y_j=b+o_P (1)$. Its individual positive parts vanish, forcing $p_j<=1/r+o_P (1)$ for all $j$ and thus convergence to balance. Dropping the squares now gives
$ sqrt(L) B_k >= T lambda - T/(2 sqrt(r)) sum_j g_j + o_P (1). $
Section 19 and nonnegativity give the lower bound.

For attainment start with a balanced partition maximizing the mean $overline(g)$ of the $g_j$ using $Q$ alone. Shift the fractions to
$ p_j=1/r+delta_j/sqrt(L)+O(1/k), quad delta_j=T/(F_0 sqrt(r)) (g_j-overline(g)). $
The shifts sum to zero. Round to counts with total $k$ and move $o_P (k)$ labels. Each $g_j$ changes by $o_P (1)$ by the indicator bound. At $t_j=T$ the signed costs, multiplied by $sqrt(L)$, become
$ F_0 delta_j/2+T lambda/r-T g_j/(2 sqrt(r))+o_P (1)
  = T/r (lambda-theta_r)+o_P (1). $
Indeed $F_0 p-T s sqrt(p)=F_0 (p-1/r)/2+F_0 (sqrt(p)-1/sqrt(r))^2/2$. Proposition 9 now proves the limit. In the strict case its interpolants have $L F_0-s_j$ negative of order $sqrt(L)$ on every group. The raw bound there gives convergence to zero. $square$

#pagebreak()
= Why rounding can change the answer

#hd[Proposition 11.] Under separate caps $0<a<=u$, keep the finite $lambda$ assumption of Theorem 10 but let $k/sqrt(L) arrow.r 0$. Along any subsequence with $k$ congruent to $m$ modulo $r$,
$ k frac(D_r (U), L) arrow.r^P F(a)/2 dot m (1-m/r). $
For example with two branches and odd $k$, the loss is asymptotic to $F(a)L/(4 k)$, even at $lambda=0$. With $k/sqrt(L)$ tending to infinity at the same critical tuning the raw loss instead vanishes. When $m=0$ the new scaling need not resolve the loss.

*Proof.* Replace each nonempty $C_j$ in Proposition 9 by $s$ at a uniform cost $O_P (1/sqrt(L))=o_P (1/k)$ by the Gram norm bound. The separate caps allow each group to minimize its cost over $t$ independently. For $p>0$ the minimizing $t$ before clipping the cost is $min(a,s/sqrt(p))$. Denote the minimized positive part of $p F(t)-s t sqrt(p)$ by $f(p)$ and put $f(0)=0$.

For $p<=1/r$ one has $f(p)=0$ by taking $t=a$. For $p>1/r$, the solution at the cap has signed cost
$ F(a)/2 (p-1/r)+ F(a)/2 (sqrt(p)-1/sqrt(r))^2. $
The interior solution, available for $p>=(s/a)^2$, has cost $p-s^2/2$ and slope one. At the switch the values coincide and $1>=F(a)/2$. Thus $f(p)>=F(a)[p-1/r]_+/2$ everywhere. Near $1/r$ the excess is $O((p-1/r)^2)$, also when $a=u$ and the switch occurs at $1/r$.

Write $k=r q+m$ and $n_j=|G_j|$. For each integer $z=n_j-q$, $[z-m/r]_+ >= z(1-m/r)$ by considering $z<=0$ and $z>=1$. Summing gives
$ sum_j [p_j-1/r]_+ >= m(1-m/r)/k. $
A balanced partition attains equality and the total quadratic remainder is $O(1/k^2)$. The error from Proposition 9 is negligible because $k ln(L)/L arrow.r 0$. $square$

#boxnote[*What is adaptive here?* A predetermined balanced assignment has $g_j=o_P (1)$, since its direct quadratic form is a scaled chi-square variable. The maximum over assignments has a positive mean shift for $r>=2$. A second adjustment of the counts spreads that shift across all groups. Prescribing scores on a fixed partition alone would miss this mechanism.]

These results do not resolve the finer law exactly at $lambda=theta_r$ for $r>=2$, or every intermediate lattice regime. The critical construction optimizes on the target rows. It does not give the student those rows at prediction time. The script #raw("window.py") checks the quadratic forms, normalizations and rounding on small instances. Section 22 handles even sizes for two branches.

#pagebreak()
= Two branches with an even target size

#hd[Corollary 12.] If $r=2$ and $k$ is even, Theorem 10 holds without the growth condition on $k/sqrt(L)$. Moreover, for $lambda < 2/(3 sqrt(pi))$, a sequential sign rule with polynomial arithmetic cost gives vanishing raw loss, including for the example in Section 17.

*Why the two groups match.* The lower proof of Theorem 10 needs only an exactly balanced trial with bounded $g_j$ and thus works for even $k$. Put $w=bold(1)/sqrt(k)$, $v=sigma/sqrt(k)$ for balanced signs. The unit group indicators are $(w plus.minus v)/sqrt(2)$, so
$ (g_1+g_2)/2 = (w^top H w+v^top H v)/2, quad g_1-g_2=2 w^top H v. $
Maximize $v^top H v$ using only the centered target rows $(I-w w^top)W_S$. Conditional on these rows, $W_S^top v$ is fixed and $W_S^top w$ remains standard Gaussian. The cross term $w^top H v$ therefore has conditional variance $norm(W_S^top v)^2/(d k)=O_P (1/k)$ and mean zero. Both $g_j$ converge to $Gamma_2$. The attainment proof of Theorem 10 now applies with no count adjustments. Together with Proposition 11 this gives opposite outcomes for even and odd $k$ at $lambda=0$ under separate caps when $k/sqrt(L) arrow.r 0$.

*An efficient sufficient construction.* Compute the positive-diagonal Cholesky factor of $Q$ and use its strict lower entries $B_(i j)$ from Section 19. Start with $sigma_1=1$ and set
$ sigma_i="sign" (sum_(j<i) B_(i j) sigma_j), quad i=2,...,k. $
Ties have probability zero. The gains are independent absolute normals of scales $sqrt(i-1)$ by conditioning on previous rows. Their sum divided by $k^(3/2)$ tends to $(2/3)sqrt(2/pi)$ in probability by the mean and variance. Flipping the first available excess signs to obtain balance costs $o_P (1)$ in normalized energy.

To check both groups for this rule, first use the signs before balancing. For any diagonal sign matrix $D$ with first sign one, $Q$ and $D Q D$ have the same law. Cholesky factors transform by the same conjugation, so the sign output transforms to $D sigma$. Thus $sigma$ is uniform with first sign fixed, independent of $H'=D_sigma H D_sigma$, where $D_sigma$ denotes its diagonal matrix. This also justifies the $O_P (sqrt(k))$ flip count. Before balancing, $w^top H v=v^top H' w$ has conditional second moment $norm(H' w)^2/k=O_P (1/k)$ given $H'$. Rebalancing changes $v$ by $o_P (1)$ in norm. By the coupling in Section 19 and the sign expansion there, both balanced $g_j$ converge to $(2/3)sqrt(2/pi)$. Proposition 9 with $t_j=T$ gives the stated range. The computation uses the target rows and linear solves, without searching over partitions. The sign heuristic itself is elementary. The point is that it controls both query costs after imposing balance. $square$

#boxnote[*Finite diagnostic.* For the example in Section 17, #raw("window.py") samples only the target Gram matrix, using $L$ as a continuous model parameter. The largest assigned exponent $max_j (L F_0-s_j)$ was positive in all nine initial probes at $L=16,64,256$. In six follow-up probes at $L=4096$ it was negative only twice. These are checks of the construction. The asymptotic sign need not be visible at small sizes and no full vocabulary is simulated here.]
