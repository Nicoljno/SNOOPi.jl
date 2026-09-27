"""
    visibility_threshold(lmo, p, p_noise, v0=one(T); digits=5, ϵ=0.001, kwargs...)

Estimate a noise-line boundary using repeated projections and witness crossings.
Recover the clean behavior as `(p - (1-v0)*p_noise)/v0`; `p_noise` must be
feasible for `lmo`. Return `(visibility_estimate, witness, last_fw_result)`.
An all-zero witness means no separating direction was found.

Alternating oracles give support estimates, not upper bounds: neither the
witness nor the returned visibility certifies exclusion from the full set.
`max_steps` bounds the outer search; remaining keywords go to `project_behavior`.
`ϵ` probes just above the last crossing. `verbose=false` produces no progress output.
"""
function visibility_threshold(
    lmo::FrankWolfe.LinearMinimizationOracle,
    p::AbstractArray{T},
    p_noise::AbstractArray{T},
    v0::T=one(T);
    digits::Int=5,
    ϵ::T=T(0.001),
    max_steps::Int=100,
    verbose::Bool=false,
    lazy::Bool=true,
    kwargs...,
) where {T<:AbstractFloat}
    zero(T) < v0 <= one(T) || throw(ArgumentError("v0 must lie in (0,1]"))
    size(p) == size(p_noise) || throw(DimensionMismatch("p and p_noise must have the same size"))
    all(isfinite, p) && all(isfinite, p_noise) || throw(ArgumentError("behaviors must be finite"))
    digits > 0 || throw(ArgumentError("digits must be positive"))
    isfinite(ϵ) && ϵ > 0 || throw(ArgumentError("ϵ must be finite and positive"))
    max_steps > 0 || throw(ArgumentError("max_steps must be positive"))
    p_clean = (p - (one(T) - v0) * p_noise) / v0
    tol = T(10)^(-digits)
    best_v = one(T)
    best_W = zeros(T, size(p))
    active_set = nothing
    res = nothing
    # Start with the clean endpoint even if p was supplied at a lower visibility.
    v = one(T)
    for _ in 1:max_steps
        trial = min(v + ϵ, one(T))
        target = trial * p_clean + (one(T) - trial) * p_noise
        res = project_behavior(lmo, target;
            initial=active_set === nothing ? p_noise : nothing,
            active_set, verbose, lazy, kwargs...)
        active_set = res.active_set
        res.status == FrankWolfe.STATUS_TIMEOUT && break
        # With a heuristic oracle even this separation test is only an estimate.
        isfinite(res.dual_gap) && res.dual_gap < res.primal || break
        W = target - res.x
        β = max(dot(W, res.v), dot(W, res.x))
        val_noise = dot(W, p_noise)
        denominator = dot(W, p_clean) - val_noise
        denominator > eps(T) * max(one(T), norm(W) * norm(p_clean - p_noise)) || break
        crossing = clamp((β - val_noise) / denominator, zero(T), one(T))
        if crossing < best_v
            best_v = crossing
            best_W = copy(W)
        end
        abs(crossing - v) <= tol && break
        v = crossing
    end
    return best_v, best_W, res
end
export visibility_threshold

"""
    visibility_threshold(lmo_factory, k_range, p, p_noise, v0=one(T); kwargs...)

Run the same visibility estimator for each `lmo_factory(k)`. Return `(k, v)`
pairs; each rank uses its own active set.
"""
function visibility_threshold(
    lmo_factory,
    k_range::AbstractVector{Int},
    p::AbstractArray{T},
    p_noise::AbstractArray{T},
    v0::T=one(T);
    kwargs...,
) where {T<:AbstractFloat}
    return [(k, first(visibility_threshold(lmo_factory(k), p, p_noise, v0; kwargs...))) for k in k_range]
end
