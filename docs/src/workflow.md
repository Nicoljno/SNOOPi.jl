# Fitting behaviors

The same workflow applies to each scenario: construct an oracle describing the
allowed atoms, fit a behavior by a convex mixture, and interpret the result.
See [Scenarios and trust](@ref) for the choice of oracle.

## Tensor conventions

For two parties, `p[a,b,x,y]` is the conditional probability of outcomes `a,b`
given settings `x,y`. Its shape is `(oa, ob, mx, my)` and each setting pair sums
to one. A trusted measurement tensor has shape `(d,d,outcomes,settings)`:
`A[:,:,a,x]` is a Hermitian positive semidefinite effect, and the effects for
each setting sum to the identity.

Use real floating-point behaviors and complex measurement tensors of matching
precision. `Float64` and `ComplexF64` are the recommended choices for the
default SDP solver.

## A complete projection

Here both parties measure two-dimensional systems in the computational basis.
At rank one, the oracle describes separable behaviors for these measurements.

```@example workflow
using SNOOPJ, LinearAlgebra, Random

A = zeros(ComplexF64, 2, 2, 2, 1)
A[1,1,1,1] = 1
A[2,2,2,1] = 1
lmo = SNOOPJ.SchmidtNumberLMO(A, A, 1)
p = reshape([0.4, 0.1, 0.1, 0.4], 2, 2, 1, 1)

result = project_behavior(lmo, p;
    lmo_options=(rng=MersenneTwister(10), restarts=1, maxiter=5),
    target_primal=1e-12, max_iteration=1000)
@assert result.primal < 1e-10
(distance=norm(result.x-p), atoms=length(result.active_set.weights))
```

[`project_behavior`](@ref) minimizes `norm(x-p)^2/2`. The returned fields include:

| Field | Meaning |
| --- | --- |
| `x` | The fitted behavior, a convex mixture of active atoms |
| `primal` | Half the squared Euclidean distance to the target |
| `active_set` | The mixture's weights, atoms, and cached products |
| `v` | An oracle atom from the solver |
| `dual_gap` | The gap computed with the chosen oracle |
| `status` | Why the solver stopped |

The stored decomposition can be copied and reconstructed independently:

```@example workflow
decomposition = [(w, copy(atom)) for (w, atom) in
                 zip(result.active_set.weights, result.active_set.atoms)]
reconstructed = sum(w * atom for (w, atom) in decomposition)
@assert isapprox(reconstructed, result.x; atol=1e-10)
@assert isapprox(sum(first, decomposition), 1; atol=1e-10)
norm(reconstructed-p)
```

With default initialization, the solver asks the oracle for a feasible atom.
You can instead pass `initial=known_feasible_behavior`. Feasibility of this
initial point is your responsibility.

## Reusing a decomposition

When fitting another target in the same scenario, pass the previous active set:

```@example workflow
p_noise = fill(0.25, size(p))
next_result = project_behavior(lmo, 0.9p + 0.1p_noise;
    active_set=result.active_set,
    lmo_options=(rng=MersenneTwister(11), restarts=1, maxiter=5))
@assert next_result.active_set === result.active_set
@assert next_result.primal < 1e-8
nothing # hide
```

Reusing an active set **mutates it**, including references held by the previous
result. Copy the weights and atoms first if you need a persistent decomposition.
Do not reuse atoms after changing measurements, trust assumptions, or rank
unless you know they remain feasible for the new set. Pass either `initial`
or `active_set`, not both.

## Choosing solver controls

Outer options go directly to `project_behavior`. Inner options are collected
in the `lmo_options` named tuple.

| Option | Scope | Purpose |
| --- | --- | --- |
| `max_iteration` | Outer | Maximum Frank–Wolfe iterations |
| `timeout` | Outer | Time limit in seconds per projection |
| `target_primal` | Outer | Stopping threshold on half squared distance |
| `gap_tol` | Outer | Stopping threshold on the reported gap |
| `lazy` | Outer | Reuse cached atoms before calling the oracle |
| `verbose` | Either | Print progress for the selected solver |
| `maxiter` | Inner | Maximum alternating iterations per pass |
| `restarts` | Inner | Random passes in addition to one warm-start pass |
| `rng` | Inner | Random generator for reproducible initialization |
| `tol` | Inner | Inner convergence tolerance |
| `exact_threshold` | Inner | Dense versus Krylov eigenproblem threshold |

The dense eigenproblem threshold applies to Schmidt-number and steering
oracles; Bell accepts it for shared option bundles but does not use it.
It controls each eigenproblem, not global optimality of alternating optimization.
Use a fresh oracle and a freshly seeded RNG to reproduce a solve. An oracle
contains mutable workspaces and must not be shared by concurrent solves.

A `callback(state, active_set, args...)` may return `false` to stop early.
It is combined with the built-in stopping checks.

## Visibility estimates and membership

[`visibility_threshold`](@ref) searches the line
`v*p + (1-v)*p_noise`. The noise behavior must belong to the selected set.

```@example workflow
visibility, witness, last_result = visibility_threshold(lmo, p, p_noise;
    max_steps=5,
    lmo_options=(rng=MersenneTwister(12), restarts=1, maxiter=5))
@assert 0 <= visibility <= 1
nothing # hide
```

Use `visibility_threshold(k -> make_lmo(k), [1,2], p, p_noise)` to repeat the
search over several ranks, with a separate active set for each rank.
If `p` is already a noisy behavior at visibility `v0`, pass `v0` as the fourth
argument; the routine reconstructs the clean endpoint before searching.

Alternating oracles supply feasible atoms but generally do not supply globally
optimal support values. A positive residual or a witness crossing therefore
does not certify exclusion from the full set. A zero witness means no separating
direction was found. To attempt a positive membership certificate, use the
interior-ball method in [Membership certification](@ref).
