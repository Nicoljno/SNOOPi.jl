# Membership certification

[`set_certification`](@ref) attempts to establish that a behavior belongs to
the selected convex set. It combines a feasible decomposition with a proven
interior ball. An unsuccessful attempt is inconclusive; it does not establish
entanglement, steering, nonlocality, or GME.

## Why the interior-ball method works

Let a ball of radius `r_th` around `p₀` lie in the feasible set, relative to an
affine space containing the target and all oracle atoms. For a positive `ϵ`,
the algorithm projects the extrapolated target

```math
t = p + \epsilon(p-p_0).
```

If the feasible approximation `x` satisfies `norm(t-x)/ϵ ≤ r_th`, the point
`b = p₀ + (t-x)/ϵ` lies in the ball, and

```math
p = \frac{x + \epsilon b}{1+\epsilon}
```

is a convex combination of two feasible points. This reasoning uses feasibility
of the returned mixture; it does not require a globally optimal projection.

## Bell scenarios

For [`SNOOPJ.BellLMO`](@ref), the default ball is local and centered at uniform
noise `1/(oa*ob)`. The function checks the center, normalization, and both
no-signaling conditions before solving.

```@example certification
using SNOOPJ, LinearAlgebra, Random

lmo = SNOOPJ.BellLMO{Float64}(2, 2, 2, 2, 1)
p0 = fill(0.25, 2, 2, 2, 2)
vertex = zeros(2, 2, 2, 2)
vertex[1,1,:,:] .= 1
p = 0.8p0 + 0.2vertex

certificate = set_certification(lmo, p, p0;
    ϵ_0=1.0, certify_test=5,
    lmo_options=(rng=MersenneTwister(71), restarts=1, maxiter=3))
@assert certificate.sep
(certified=certificate.sep, attempts=length(certificate.r))
```

The result contains `sep`, the last projection `res`, and histories `r` and
`ϵ`. You can reconstruct the last certificate directly:

```@example certification
epsilon = last(certificate.ϵ)
target = p + epsilon*(p-p0)
x = certificate.res.x
b = p0 + (target-x)/epsilon
radius = SNOOPJ.separable_ball_radius(lmo)
@assert norm(b-p0) <= radius + 1e-12
@assert isapprox((x + epsilon*b)/(1+epsilon), p; atol=1e-12)
(required_radius=last(certificate.r), available_radius=radius)
```

The Bell radius is computed without enumerating deterministic strategies. Set
`dA = mx*(oa-1)` and `dB = my*(ob-1)`; in full probability coordinates it is

```math
r_{\mathrm{Bell}} =
\frac{1}{\sqrt{o_a o_b\left(d_A/m_y + d_B/m_x + d_A d_B\right)}}.
```

This is a conservative local ball, valid for every rank `k ≥ 1`, since every
rank-constrained Bell set contains the local polytope. It is relative to the
normalized no-signaling affine space, not an ambient-space ball. The norm
counts every entry of the full `(oa,ob,mx,my)` probability tensor; it is not
the norm of a reduced probability or correlation representation.

With one setting per party, the expression reduces to the probability-simplex
inradius. This deterministic example is also checked as a doctest:

```jldoctest
julia> using SNOOPJ

julia> lmo = SNOOPJ.BellLMO{Float64}(1, 1, 2, 2, 1);

julia> isapprox(SNOOPJ.separable_ball_radius(lmo), 1/sqrt(12))
true
```

See [`SNOOPJ.separable_ball_radius`](@ref) for the constructive proof based on
nonnegative weights on local deterministic vertices. A model with one outcome
on both sides has no nontrivial affine ball and is rejected.

## Trusted measurements

For [`SNOOPJ.SchmidtNumberLMO`](@ref), the default center is the behavior of the
maximally mixed state:

```math
p_0(a,b\mid x,y) =
\frac{\operatorname{tr}(A_{a|x})\operatorname{tr}(B_{b|y})}{d_a d_b}.
```

This need not be uniform when POVM effects have unequal traces. The default
radius maps the bipartite separable-state ball through the measurement map
restricted to traceless Hermitian inputs. The center and membership in the
map's affine image are checked numerically. See the
[Gurvits–Barnum state-ball result](https://arxiv.org/abs/quant-ph/0204159).
The Gram matrix is quadratic in the number of behavior entries, so automatic
construction is intended for modest measurement sets. A measurement map with
no nontrivial affine image is rejected.

## Steering scenarios

For [`SNOOPJ.SteeringLMO`](@ref), the default ball is unsteerable and centered at
uniform Alice responses and Bob's maximally mixed state:

```math
p_0(a,b\mid x,y)=\frac{\operatorname{tr}(B_{b|y})}{o_a d_b},\qquad
r_{\mathrm{steering}}=
\frac{\sqrt{\beta}}{d_b\sqrt{o_a/m_x + m_x o_a(o_a-1)}}.
```

Here `β` is the smallest positive eigenvalue of the Gram matrix
`G[(b,y),(c,z)] = tr(B[:,:,b,y]*B[:,:,c,z])`. The matrix has size
`ob*my` by `ob*my`; no SDP or deterministic-strategy enumeration is needed to
compute the radius. It is conservative and valid for every rank `k ≥ 1`.

The norm counts all entries of the `(oa,ob,mx,my)` probability tensor. The ball
is relative to the image of normalized no-signaling Hermitian assemblages under
Bob's fixed measurement map. Certification checks the center, normalization,
no-signaling, and that each `(a,x)` block lies in Bob's measurement image.
The last condition matters for incomplete or repeated POVMs: no-signaling alone
does not ensure compatibility with the trusted measurements. A zero-dimensional
affine image is rejected. See [`SNOOPJ.separable_ball_radius`](@ref) for the
constructive proof using positive hidden operators.

```@example certification
# Bob measures the computational basis; Alice has two binary settings.
B = zeros(ComplexF64, 2, 2, 2, 1)
B[1,1,1,1] = B[2,2,2,1] = 1
steering = SNOOPJ.SteeringLMO(B, 2, 2, 1)
steering_center = [real(tr(B[:,:,b,y]))/4
    for a in 1:2, b in 1:2, x in 1:2, y in 1:1]
steering_vertex = zeros(2, 2, 2, 1)
steering_vertex[1,1,:,:] .= 1
steering_target = 0.9steering_center + 0.1steering_vertex

steering_certificate = set_certification(steering, steering_target, steering_center;
    ϵ_0=1.0, certify_test=5,
    lmo_options=(rng=MersenneTwister(74), restarts=1, maxiter=3))
@assert steering_certificate.sep
@assert last(steering_certificate.r) <= SNOOPJ.separable_ball_radius(steering)
(certified=steering_certificate.sep, radius=SNOOPJ.separable_ball_radius(steering))
```

## Other balls and stopping controls

Multipartite models require a caller-supplied `radius`.
For every explicit radius, the caller must establish that:

- The ball is centered at the supplied `p₀` and lies in the oracle's set.
- Its affine space contains `p` and all active-set atoms.
- The Euclidean norm uses the same tensor coordinates as `p`.
- Any supplied active set is feasible for this same oracle.

Passing `radius` replaces the automatic center and affine-space checks. It
does not prove these conditions for you.

`ϵ_0` is the initial extrapolation, `ϵ_1` its lower bound, and `certify_test`
the maximum number of attempts. After failure, the next value is
`(ϵ + ϵ_1)/2`; the solver reuses the active set. A projection timeout ends the
search. All other keywords, including `lmo_options`, are passed to
[`project_behavior`](@ref).

`sep=true` refers to the chosen oracle set. At ranks above one, it does not
mean separability. All feasibility checks and radius comparisons use
floating-point arithmetic; this is numerical certification, not interval
certification.
