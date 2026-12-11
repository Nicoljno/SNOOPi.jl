# Scenarios and trust

The oracle determines which atoms may appear in a convex decomposition.
The workflow functions accept all the oracles below; the types themselves are
qualified with `Snoopi.` rather than exported.

## Trusted bipartite measurements

With two trusted POVM tensors, use [`Snoopi.SchmidtNumberLMO`](@ref).
The measurements remain fixed while the oracle optimizes a pure state of
Schmidt rank at most `k`. Mixtures therefore have Schmidt number at most `k`.

```@example scenarios
using Snoopi, LinearAlgebra

X = ComplexF64[0 1; 1 0]
Z = ComplexF64[1 0; 0 -1]
A = zeros(ComplexF64, 2, 2, 2, 2)
for (x, observable) in enumerate((X, Z)), a in 1:2
    A[:,:,a,x] = (I + (-1)^(a-1)*observable)/2
end
B = copy(A)
separable = Snoopi.SchmidtNumberLMO(A, B, 1)
rank_two = Snoopi.SchmidtNumberLMO(A, B, 2)
nothing # hide
```

The constructor infers local dimensions and tensor sizes. It requires
`1 ≤ k ≤ min(da,db)` and validates each POVM. At `k=1`, it describes separable
behaviors in the affine image of these measurements.

## Steering

[`Snoopi.SteeringLMO`](@ref) trusts Bob's POVMs while optimizing Alice's
measurements. Supply Alice's outcome and setting counts separately:

```@example scenarios
oa, mx = 2, 2
unsteerable = Snoopi.SteeringLMO(B, oa, mx, 1)
steering_rank_two = Snoopi.SteeringLMO(B, oa, mx, 2)
nothing # hide
```

Here `k ≤ db`. At rank one the convex hull is the unsteerable behavior set.
Larger ranks allow bounded-Schmidt-rank atoms. The constructor accepts an
`optimizer` keyword for a JuMP-compatible solver supporting complex Hermitian
semidefinite constraints; the default is Hypatia through Ket.

## Bell nonlocality

[`Snoopi.BellLMO`](@ref) trusts neither party's measurements. Its arguments are
Alice's and Bob's setting counts, then outcome counts, then the rank:

```@example scenarios
mx, my, oa, ob = 2, 2, 2, 2
local_model = Snoopi.BellLMO{Float64}(mx, my, oa, ob, 1)
quantum_rank_two = Snoopi.BellLMO{Float64}(mx, my, oa, ob, 2)
nothing # hide
```

Any positive rank is accepted. The oracle alternates between two SDP steps.
At rank one its convex hull is the local polytope. Higher ranks describe
convex mixtures of quantum behaviors with the selected Schmidt-rank bound.
The `optimizer` keyword has the same role as in steering.

## Multipartite models

Multipartite tensors use axes `(outcomes..., settings...)` in party order.
[`Snoopi.MultipartiteLMO`](@ref) groups an objective across each cut, minimizes
with that cut's bipartite oracle, and returns the best atom in the original
axis order. Its convex hull is a mixture over cuts.

```@example scenarios
dims = (2, 2, 2)
measurements = [A, B, copy(A)]
outcomes = (2, 2, 2)
settings = (2, 2, 2)

biseparable = Snoopi.MultipartiteLMO(dims, measurements, 1)
group_steering = Snoopi.MultipartiteLMO(dims, measurements, 1;
    scenario=:steering)
group_bell = Snoopi.MultipartiteLMO(outcomes, settings, 1)
nothing # hide
```

| Constructor | Cuts and trust | Rank cap |
| --- | --- | --- |
| Trusted | All unordered bipartitions; both groups use product POVMs | Both group dimensions |
| Steering | Both orientations of every cut; second group uses trusted product POVMs | Trusted group dimension |
| Bell | All unordered bipartitions; both groups are untrusted | Requested rank |

Only `groups=2` is supported. At rank one, the trusted model is biseparable.
Higher ranks describe a union of bounded-rank models across cuts.

**An untrusted group acts as a joint party.** Its responses may depend on all
settings within that group. Separate-party no-signaling is not enforced inside
untrusted groups. The rank-one grouped Bell constructor consequently implements
the Svetlichny-local model. See [Bancal et al.](https://arxiv.org/abs/1112.2626)
for the distinction between multipartite nonlocality definitions.

The steering convenience constructor includes every trust orientation. For a
fixed experimental trust assignment, select the relevant cuts explicitly.
For example, if only party 3 is trusted and parties 1 and 2 act jointly:

```@example scenarios
cut_oracle = Snoopi.SteeringLMO(A, 2*2, 2*2, 1)
partitions = [[[1,2], [3]]]
fixed_trust = Snoopi.MultipartiteLMO(outcomes, settings,
    [cut_oracle], partitions)
nothing # hide
```

Each explicit partition is `[alice_group, bob_group]` and must cover every
party exactly once. The associated oracle's outcomes and settings are the
products within each group. Multiple cut oracles may have different types.
Use `T=...` to select the common behavior precision; `dims=...` is optional
metadata for the explicit-cut constructor. Within a group, tuple indices are
flattened with the **last party varying fastest**, matching Kronecker-product
measurement order. The returned behavior always restores the original party
axes.
