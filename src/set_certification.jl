"""
    set_certification(lmo, p, p_0; radius=nothing, certify_test=100, ϵ_0=1000, ϵ_1=0, kwargs...)

Try to establish membership by extrapolating beyond `p` from a known ball
center `p_0`. If a feasible approximation `x` to `(1+ϵ)p - ϵ*p_0` satisfies
`norm((1+ϵ)p - ϵ*p_0 - x)/ϵ <= radius`, convexity gives membership.
Return `(sep, res, r, ϵ)`; `sep=false` means inconclusive, not nonmembership.
For rank > 1, `sep=true` refers to the oracle's set, not separability.

For `SchmidtNumberLMO`, the default is a conservative ball around the behavior
of the maximally mixed state, relative to the measurement map's affine image.
For `SteeringLMO`, the default is an unsteerable ball around uniform Alice
responses and Bob's maximally mixed state, relative to the image of normalized
no-signaling Hermitian assemblages under Bob's measurement map.
For `BellLMO`, the default is a local ball about uniform noise in the normalized
no-signaling affine space. The center and affine-space conditions are checked
numerically. For other oracles supply a proven `radius` about `p_0` in an affine
space containing `p` and all active-set atoms. Feasibility of supplied atoms is
the caller's responsibility.
All results use floating-point tolerances, not interval-certified arithmetic.
Remaining keywords are passed to `project_behavior`.
"""
function set_certification(
    lmo::FrankWolfe.LinearMinimizationOracle,
    p::AbstractArray{T},
    p_0::AbstractArray{T};
    active_set=nothing,
    radius=nothing,
    certify_test::Int=100,
    ϵ_0::Real=T(1000),
    ϵ_1::Real=zero(T),
    tol_floor::Real=1e-14,
    kwargs...,
) where {T<:AbstractFloat}
    size(p) == size(p_0) || throw(DimensionMismatch("p and p_0 must have the same size"))
    all(isfinite, p) && all(isfinite, p_0) || throw(ArgumentError("behaviors must be finite"))
    certify_test > 0 || throw(ArgumentError("certify_test must be positive"))
    isfinite(T(ϵ_0)) && isfinite(T(ϵ_1)) && 0 <= T(ϵ_1) < T(ϵ_0) ||
        throw(ArgumentError("require finite 0 ≤ ϵ_1 < ϵ_0"))
    r_th = radius === nothing ? _certification_radius(lmo, p, p_0) : T(radius)
    isfinite(r_th) && r_th > 0 || throw(ArgumentError("radius must be finite and positive"))
    ϵ = T(ϵ_0)
    r_list, ϵ_list = T[], T[]
    res = nothing
    for _ in 1:certify_test
        target = p + ϵ * (p - p_0)
        tol = clamp((ϵ * r_th)^2 / 20, tol_floor, 1e-10)
        options = (;
            kwargs...,
            target_primal=min(get(kwargs, :target_primal, 1e-10), tol),
            gap_tol=min(get(kwargs, :gap_tol, 1e-7), tol),
        )

        res = project_behavior(lmo, target;
            initial=active_set === nothing ? p_0 : nothing,
            active_set,
            options...)
        active_set = res.active_set
        r = norm(target - res.x) / ϵ
        push!(r_list, r)
        push!(ϵ_list, ϵ)
        if r <= r_th
            return (sep=true, res=res, r=r_list, ϵ=ϵ_list)
        end
        res.status == FrankWolfe.STATUS_TIMEOUT && break
        next_ϵ = (ϵ + T(ϵ_1)) / 2
        0 < next_ϵ < ϵ || break
        ϵ = next_ϵ
    end
    return (sep=false, res=res, r=r_list, ϵ=ϵ_list)
end
export set_certification

# Gram matrix of the measurement map restricted to traceless Hermitian inputs.
# Subtracting the identity component is essential for a ball of normalized states.
function _separable_ball(lmo::SchmidtNumberLMO{T}) where {T}
    D = lmo.da * lmo.db
    D > 1 || throw(ArgumentError("the one-dimensional model has no nontrivial ball"))
    VA = reshape(lmo.A, lmo.da^2, :)
    VB = reshape(lmo.B, lmo.db^2, :)
    KA, KB = real.(VA' * VA), real.(VB' * VB)
    sizes = _behavior_size(lmo)
    indices = collect(CartesianIndices(sizes))[:]
    center = zeros(T, sizes)
    for (a, b, x, y) in Tuple.(indices)
        center[a,b,x,y] = real(tr(lmo.A[:,:,a,x]) * tr(lmo.B[:,:,b,y])) / D
    end
    G = Matrix{T}(undef, length(indices), length(indices))
    for (i, I) in enumerate(indices), (j, J) in enumerate(indices)
        a,b,x,y = Tuple(I)
        c,d,z,w = Tuple(J)
        G[i,j] = KA[a+(x-1)*lmo.oa,c+(z-1)*lmo.oa] *
                 KB[b+(y-1)*lmo.ob,d+(w-1)*lmo.ob] - D * center[i] * center[j]
    end
    E = eigen(Symmetric(G))
    tol = 100 * eps(T) * length(indices) * maximum(abs, E.values)
    keep = findall(>(tol), E.values)
    isempty(keep) && throw(ArgumentError("measurement map has no nontrivial affine ball"))
    radius = sqrt(minimum(E.values[keep]) / (D * (D - 1)))
    return (; radius, center, basis=E.vectors[:,keep])
end

"""
    separable_ball_radius(lmo::SchmidtNumberLMO)

Conservative Euclidean radius within the affine image of the trusted
measurement map, centered at its maximally mixed behavior. Uses the smallest
nonzero singular value on traceless inputs and the bipartite state radius
`1/sqrt(D*(D-1))` (Gurvits–Barnum, https://arxiv.org/abs/quant-ph/0204159).
This need not be the largest behavior-space ball. The Gram matrix has size
`length(behavior)^2`, so this helper is intended for modest measurement sets.
"""
separable_ball_radius(lmo::SchmidtNumberLMO) = _separable_ball(lmo).radius

# Bob's measurement image is shared by every (a,x) assemblage block.
function _separable_ball(lmo::SteeringLMO{T}) where {T}
    V = reshape(lmo.B, lmo.db^2, :)
    G = real.(V' * V)
    E = eigen(Symmetric(G))
    tol = 100 * eps(T) * size(G, 1) * maximum(abs, E.values)
    keep = findall(>(tol), E.values)
    isempty(keep) && throw(ArgumentError("Bob's measurement map has no nonzero image"))
    lmo.oa > 1 || length(keep) > 1 ||
        throw(ArgumentError("steering model has no nontrivial affine ball"))
    oa, mx, db = T(lmo.oa), T(lmo.mx), T(lmo.db)
    radius = sqrt(minimum(E.values[keep])) / (db * sqrt(oa / mx + mx * oa * (oa - 1)))
    center = zeros(T, _behavior_size(lmo))
    for a in 1:lmo.oa, b in 1:lmo.ob, x in 1:lmo.mx, y in 1:lmo.my
        center[a,b,x,y] = real(tr(lmo.B[:,:,b,y])) / (oa * db)
    end
    return (; radius, center, basis=E.vectors[:,keep])
end

"""
    separable_ball_radius(lmo::SteeringLMO)

Conservative Euclidean radius of an unsteerable ball centered at
`p₀[a,b,x,y] = tr(B[:,:,b,y])/(oa*db)`, relative to the image of normalized
no-signaling Hermitian assemblages under Bob's measurement map. The norm uses
every entry of the full probability tensor. Valid for every rank `k ≥ 1`.
If `β` is the smallest positive eigenvalue of Bob's effect Gram matrix, the
radius is `sqrt(β)/(db*sqrt(oa/mx + mx*oa*(oa-1)))`. The Gram matrix has size
`(ob*my) × (ob*my)`. A zero-dimensional affine image is rejected.

For a shift `h` in this image, minimum-norm Hermitian lifts `Z[a,x]` obey
`sum(norm(Z[a,x])^2) ≤ norm(h)^2/β`, with `sum_a Z[a,x] = H` independent of
`x` and `tr(H)=0`. Set `C[a,x]=Z[a,x]-H/oa`. For each deterministic assignment
`a_x`, the hidden operator `(I/db + H + oa*sum_x C[a_x,x])/oa^mx` reconstructs
the shifted assemblage when summed over assignments with a fixed output.
Centering the coefficients as `oa*δ(a,a_x)-1` and applying Cauchy–Schwarz bounds
the perturbation norm by `sqrt(oa/mx + mx*oa*(oa-1))*sqrt(sum(norm(Z[a,x])^2))`.
The stated radius makes this at most `1/db`, so all hidden operators are PSD
and their traces sum to one. The construction does not require an SDP.
"""
separable_ball_radius(lmo::SteeringLMO) = _separable_ball(lmo).radius

"""
    separable_ball_radius(lmo::BellLMO)

Conservative Euclidean radius of a local ball around uniform noise
`p₀[a,b,x,y] = 1/(oa*ob)`, relative to the normalized no-signaling affine
space in full probability coordinates. Valid for every rank `k ≥ 1`.
With `dA = mx*(oa-1)` and `dB = my*(ob-1)`, the radius is
`1/sqrt(oa*ob*(dA/my + dB/mx + dA*dB))`.
The all-single-outcome scenario has no nontrivial affine ball and is rejected.

To see the bound, average uniformly over local deterministic vertices `v`.
Their center is `p₀` and centered covariance is `G`. For a no-signaling tangent
`δ`, the weights `(1 + dot(G⁺*(v-p₀), δ))/n` reconstruct `p₀+δ` and sum to one.
Symmetry makes `norm(G⁺*(v-p₀))² = tr(G⁺)` independent of `v`; thus all weights
are nonnegative when `norm(δ) ≤ 1/sqrt(tr(G⁺))`. The nonzero covariance
eigenvalues are `my/(oa*ob)`, `mx/(oa*ob)`, and `1/(oa*ob)`, with multiplicities
`dA`, `dB`, and `dA*dB`. The formula needs no vertex enumeration or Gram matrix.
"""
function separable_ball_radius(lmo::BellLMO{T}) where {T}
    oa, ob, mx, my = T(lmo.oa), T(lmo.ob), T(lmo.mx), T(lmo.my)
    dA, dB = mx * (oa - 1), my * (ob - 1)
    inverse_radius_squared = oa * ob * (dA / my + dB / mx + dA * dB)
    inverse_radius_squared > 0 || throw(ArgumentError("the single-outcome model has no nontrivial affine ball"))
    return inv(sqrt(inverse_radius_squared))
end

function _certification_radius(lmo::BellLMO{T}, p, p_0) where {T}
    size(p) == _behavior_size(lmo) || throw(DimensionMismatch("p must match the oracle"))
    tol = 100 * eps(T) * length(p) * max(one(T), norm(p))
    center = inv(T(lmo.oa) * T(lmo.ob))
    norm(p_0 .- center) <= tol || throw(ArgumentError("default Bell ball requires uniform noise as p_0"))
    normalization = sum(p; dims=(1,2))
    norm(normalization .- one(T)) <= tol || throw(ArgumentError("p must be normalized for every setting pair"))
    alice = sum(p; dims=2)
    bob = sum(p; dims=1)
    norm(alice .- alice[:,:,:,[1]]) <= tol && norm(bob .- bob[:,:,[1],:]) <= tol ||
        throw(ArgumentError("p lies outside the no-signaling affine space"))
    return separable_ball_radius(lmo)
end

function _certification_radius(lmo::SchmidtNumberLMO{T}, p, p_0) where {T}
    size(p) == _behavior_size(lmo) || throw(DimensionMismatch("p must match the oracle"))
    ball = _separable_ball(lmo)
    tol = 100 * eps(T) * length(p) * max(one(T), norm(p))
    norm(p_0 - ball.center) <= tol || throw(ArgumentError("default ball requires the maximally mixed behavior as p_0"))
    delta = vec(p - p_0)
    norm(delta - ball.basis * (ball.basis' * delta)) <= tol || throw(ArgumentError("p lies outside the measurement map's affine image"))
    return ball.radius
end

function _certification_radius(lmo::SteeringLMO{T}, p, p_0) where {T}
    size(p) == _behavior_size(lmo) || throw(DimensionMismatch("p must match the oracle"))
    ball = _separable_ball(lmo)
    tol = 100 * eps(T) * length(p) * max(one(T), norm(p))
    norm(p_0 - ball.center) <= tol ||
        throw(ArgumentError("default steering ball requires uniform Alice responses and maximally mixed Bob as p_0"))
    normalization = sum(p; dims=(1,2))
    norm(normalization .- one(T)) <= tol || throw(ArgumentError("p must be normalized for every setting pair"))
    alice = sum(p; dims=2)
    bob = sum(p; dims=1)
    norm(alice .- alice[:,:,:,[1]]) <= tol && norm(bob .- bob[:,:,[1],:]) <= tol ||
        throw(ArgumentError("p lies outside the no-signaling affine space"))
    # Stack Bob's (b,y) coordinates into columns, one for each (a,x).
    delta = reshape(permutedims(p - p_0, (2,4,1,3)), lmo.ob * lmo.my, :)
    norm(delta - ball.basis * (ball.basis' * delta)) <= tol ||
        throw(ArgumentError("p lies outside Bob's measurement map's affine image"))
    return ball.radius
end

_certification_radius(lmo, p, p_0) = throw(ArgumentError("no default ball is implemented for this oracle; supply a proven radius about p_0"))
