"""
    set_certification(lmo, p, p_0; radius=nothing, certify_test=100,
                      ϵ_0=1000, ϵ_1=0, kwargs...)

Try to establish membership by extrapolating beyond `p` from a known ball
center `p_0`. If a feasible approximation `x` to `(1+ϵ)p - ϵ*p_0` satisfies
`norm((1+ϵ)p - ϵ*p_0 - x)/ϵ <= radius`, convexity gives membership.
Return `(sep, res, r, ϵ)`; `sep=false` means inconclusive, not nonmembership.
For rank > 1, `sep=true` refers to the oracle's set, not separability.

For `SchmidtNumberLMO`, the default is a conservative ball around the behavior
of the maximally mixed state, relative to the measurement map's affine image.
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
        res = project_behavior(lmo, target;
            initial=active_set === nothing ? p_0 : nothing, active_set, kwargs...)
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
    inverse_radius_squared > 0 ||
        throw(ArgumentError("the single-outcome model has no nontrivial affine ball"))
    return inv(sqrt(inverse_radius_squared))
end

function _certification_radius(lmo::BellLMO{T}, p, p_0) where {T}
    size(p) == _behavior_size(lmo) || throw(DimensionMismatch("p must match the oracle"))
    tol = 100 * eps(T) * length(p) * max(one(T), norm(p))
    center = inv(T(lmo.oa) * T(lmo.ob))
    norm(p_0 .- center) <= tol ||
        throw(ArgumentError("default Bell ball requires uniform noise as p_0"))
    normalization = sum(p; dims=(1,2))
    norm(normalization .- one(T)) <= tol ||
        throw(ArgumentError("p must be normalized for every setting pair"))
    alice = sum(p; dims=2)
    bob = sum(p; dims=1)
    norm(alice .- alice[:,:,:,[1]]) <= tol &&
        norm(bob .- bob[:,:,[1],:]) <= tol ||
        throw(ArgumentError("p lies outside the no-signaling affine space"))
    return separable_ball_radius(lmo)
end

function _certification_radius(lmo::SchmidtNumberLMO{T}, p, p_0) where {T}
    size(p) == _behavior_size(lmo) || throw(DimensionMismatch("p must match the oracle"))
    ball = _separable_ball(lmo)
    tol = 100 * eps(T) * length(p) * max(one(T), norm(p))
    norm(p_0 - ball.center) <= tol ||
        throw(ArgumentError("default ball requires the maximally mixed behavior as p_0"))
    delta = vec(p - p_0)
    norm(delta - ball.basis * (ball.basis' * delta)) <= tol ||
        throw(ArgumentError("p lies outside the measurement map's affine image"))
    return ball.radius
end

_certification_radius(lmo, p, p_0) = throw(ArgumentError(
    "no default ball is implemented for this oracle; supply a proven radius about p_0"))
