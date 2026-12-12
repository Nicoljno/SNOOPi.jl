<a href="https://Nicoljno.github.io/Snoopi.jl/dev/">
  <img src="https://Nicoljno.github.io/Snoopi.jl/dev/assets/snoopi-logo.jpeg"
       alt="Snoopi" width="400">
</a>

# Snoopi.jl

[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://nicoljno.github.io/Snoopi.jl/dev/)
[![CI](https://github.com/Nicoljno/Snoopi.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/Nicoljno/Snoopi.jl/actions/workflows/CI.yml?query=branch%3Amain)

Fit quantum behaviors by convex combinations of bounded-Schmidt-rank atoms,
using Frank–Wolfe and alternating linear minimization oracles. The four scenarios
share `project_behavior`, `visibility_threshold`, and `set_certification`.

## Installation

Install the development version from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/Nicoljno/Snoopi.jl", rev="main")
```

To work on a local checkout instead, run `julia --project` in the repository
and then `using Pkg; Pkg.instantiate()`. CI tests the latest stable Julia 1.x
on Linux and Windows.

## Scenarios

| Scenario | Oracle (qualified, not exported) | Trusted measurements |
| --- | --- | --- |
| Entanglement / Schmidt number | `Snoopi.SchmidtNumberLMO(A, B, k)` | Both parties |
| Steering | `Snoopi.SteeringLMO(B, oa, mx, k)` | Bob |
| Bell nonlocality | `Snoopi.BellLMO{Float64}(mx, my, oa, ob, k)` | Neither party |
| Multipartite entanglement / GME | `Snoopi.MultipartiteLMO(dims, Ms, k)` | Every party |
| Multipartite steering | `Snoopi.MultipartiteLMO(dims, Ms, k; scenario=:steering)` | Second group of each oriented cut |
| Multipartite Bell | `Snoopi.MultipartiteLMO(outcomes, settings, k)` | Neither group |

A measurement tensor has shape `(d, d, outcomes, settings)`, with complex
floating-point entries. Each setting must be a POVM: Hermitian positive
semidefinite effects summing to the identity. Bipartite behaviors have shape
`(oa, ob, mx, my)`; multipartite behaviors use `(outcomes..., settings...)`.
Use the same floating-point precision for measurements and behaviors; `Float64`
is recommended for the default SDP solver. All dimensions, outcomes, and
settings are positive. Schmidt-number and steering constructors infer dimensions.

At `k=1` the bipartite sets are separable, unsteerable, and local behaviors;
the trusted multipartite set is biseparable. Larger `k` bounds the Schmidt rank
of individual atoms; convex mixtures have bounded Schmidt number. The
multipartite oracle takes the union across **all bipartitions**. Trusted cuts cap `k` by both group dimensions;
steering cuts cap it by the trusted group's dimension. Only `groups=2` is
supported. For `k>1` this union is a different set from the biseparable set.

Multipartite steering includes both orientations of every cut. It uses product
POVMs on the trusted group; supplied measurements on the untrusted side specify
only outcomes and settings. Multipartite Bell takes tuples such as
`outcomes=(2,3,2)` and `settings=(2,1,3)`, with optional `T=Float64` and
`optimizer` keywords. Both constructors treat an untrusted group as a joint
party, allowing signaling within it. At rank one the Bell version is the
Svetlichny-local model; the distinction from models that enforce no-signaling
within groups is discussed in [Bancal et al.](https://arxiv.org/abs/1112.2626).
For selected trust orientations or mixed oracle types, use
`MultipartiteLMO(outcomes, settings, lmos, partitions; T=Float64)`: each
`partitions[i]` is `[alice_group, bob_group]` and `lmos[i]` is the corresponding
bipartite oracle. All variants use the same projection and post-processing APIs.

## Example

After installing the package:

<!-- example: readme -->
```julia
using Snoopi, LinearAlgebra, Random

# Computational-basis measurements for two qubits, one setting each.
A = zeros(ComplexF64, 2, 2, 2, 1)
A[1, 1, 1, 1] = 1
A[2, 2, 2, 1] = 1
p = reshape([0.4, 0.1, 0.1, 0.4], 2, 2, 1, 1)
lmo = Snoopi.SchmidtNumberLMO(A, A, 1)

result = project_behavior(lmo, p;
    lmo_options=(rng=MersenneTwister(1), restarts=2, maxiter=10),
    max_iteration=1000, timeout=60.0)
distance = sqrt(2 * result.primal)
weights = result.active_set.weights

# Reuse the same feasible decomposition for another target in this scenario.
p_noise = fill(0.25, size(p))
next_result = project_behavior(lmo, 0.9p + 0.1p_noise;
    active_set=result.active_set)

visibility, witness, last_result = visibility_threshold(lmo, p, p_noise)
certificate = set_certification(lmo, p_noise, p_noise; certify_test=1)
@assert certificate.sep
```

## Solver controls and interpretation

`project_behavior` minimizes `norm(x-p)^2/2`. Its result is the FrankWolfe named
tuple, including `x`, `primal`, `dual_gap`, `status`, and `active_set`. The shared
driver caches quadratic products and supports lazy steps. Initializing from an
oracle atom requires no user-supplied feasible behavior. An explicit `initial`
behavior, noise center, or reused active set must belong to the same feasible set;
reusing an active set mutates it and any previous result referring to it.

Pass oracle options in `lmo_options`: `maxiter`, `restarts`, `tol`, `rng`,
`exact_threshold`, and `verbose`. There is one warm-start pass plus `restarts`
random passes. A fresh oracle and freshly seeded RNG reproduce the initialization.
Oracles are mutable workspaces and should not be shared between concurrent solves.
The Schmidt-number and steering eigenproblems use dense diagonalization up to
`exact_threshold`, then a matrix-free Krylov solve. This threshold does **not**
make the alternating optimization globally exact. Bell uses two SDP steps;
`exact_threshold` is accepted there for common option bundles but is unused.
Steering and Bell accept an `optimizer` constructor keyword (default: Hypatia).

Outer options include `max_iteration`, `timeout` (seconds per projection),
`lazy`, `verbose`, `gap_tol`, and `target_primal` (half squared distance).
A `callback(state, active_set, args...)` can inspect progress and return `false`
to stop. It composes with the built-in residual/gap stopping checks. Solver
status indicates termination; it does not establish global optimality for an
alternating oracle. Set `verbose=true` for FrankWolfe's progress table.

**The oracles are generally heuristic.** A feasible atom provides a support
estimate, not the upper support bound needed for a separating witness. Thus a
positive residual, reported gap, or `visibility_threshold` result does not
certify entanglement, steering, nonlocality, or GME. Visibility returns a witness
crossing estimate; a zero witness means no separating direction was found.
`max_steps` bounds the outer search; `digits` controls crossing convergence and
`ϵ` the probe above the last crossing. The rank-sweep overload
`visibility_threshold(k -> make_lmo(k), [1,2], p, p_noise)` uses the same algorithm.

`set_certification` instead attempts **membership** via a known interior ball
and a feasible decomposition. For trusted bipartite measurements it checks the
maximally mixed center and the measurement map's affine image. The conservative
radius comes from the traceless measurement map and the
[Gurvits–Barnum bipartite separable ball](https://arxiv.org/abs/quant-ph/0204159).
Its Gram matrix scales quadratically in the number of behavior entries.
For `SteeringLMO`, the default center is `tr(B[:,:,b,y])/(oa*db)`: uniform Alice
responses and Bob's maximally mixed state. The unsteerable radius is
`sqrt(β)/(db*sqrt(oa/mx + mx*oa*(oa-1)))`, where `β` is the smallest positive
eigenvalue of Bob's effect Gram matrix. Certification checks the center,
normalization, no-signaling, and each assemblage block's measurement image.
The radius is valid for every rank and uses a Gram matrix of size `ob*my`.
For `BellLMO`, the default center is uniform noise `1/(oa*ob)` and certification
checks normalization and no-signaling. `Snoopi.separable_ball_radius(lmo)` gives
a conservative local radius in the Euclidean norm of the full probability
tensor, valid for every rank. Writing `dA=mx*(oa-1)` and `dB=my*(ob-1)`, it is
`1/sqrt(oa*ob*(dA/my + dB/mx + dA*dB))`. Its docstring derives the bound through
explicit nonnegative weights on deterministic local vertices; evaluation does
not enumerate vertices. In the binary two-setting scenario it is `1/sqrt(24)`.
The all-single-outcome case has no nontrivial affine ball and is rejected.
Multipartite scenarios require a caller-supplied, proven `radius`
about `p_0` in the relevant affine space.
`sep=false` means inconclusive; `sep=true` refers to membership in
the selected set (which need not be separable at `k>1`). Numerical feasibility
and affine checks use floating-point tolerances, not interval arithmetic.

## Tests

```sh
julia --startup-file=no --project -e 'using Pkg; Pkg.test()'
```

Tests are separated into shared workflow, entanglement, steering, nonlocality,
multipartite, and certification files. They compare with explicit complex Born
rules, dense spectral minima, local/quantum CHSH bounds, tensor-ordering
references, and enumerated local decompositions at the Bell ball's boundary.
The legacy `SteeringDetection.jl/` tree is contextual material, not loaded by
this package.

## Documentation

The [documentation website](https://nicoljno.github.io/Snoopi.jl/dev/) contains
workflow, scenario, and certification guides, along with the API reference.
Its home page is generated from this README. To build it locally from the
repository root, use Julia 1.11 or newer:

```sh
julia --startup-file=no --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=docs docs/make.jl
```

Open `docs/build/index.html` in a browser. The build runs the marked README
example, the manual's examples, and doctests. Maintainer instructions for CI
and GitHub Pages are in [docs/README.md](https://github.com/Nicoljno/Snoopi.jl/blob/main/docs/README.md).
