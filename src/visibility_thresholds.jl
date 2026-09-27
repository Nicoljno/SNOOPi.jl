"""
    visibility_threshold(lmo, p, p_noise, v0 = one(T); digits, ϵ)

Find the critical visibility v* such that `v*·p_clean + (1-v*)·p_noise` lies on the
boundary of the feasible set encoded by `lmo`.

`p_clean` is extracted from `p` at starting visibility `v0`:
    p_clean = (p - (1 - v0)·p_noise) / v0

Returns `(v_crit, witness, last_fw_result)`.
"""
function visibility_threshold(
    lmo::FrankWolfe.LinearMinimizationOracle,
    p::AbstractArray{T},
    p_noise::AbstractArray{T},
    v0::T = one(T);
    digits::Int = 5,
    ϵ::T = T(0.001),
    verbose::Bool = true,
    lazy::Bool = true,
    ) where {T <: Real}

    @assert zero(T) < v0 <= one(T)
    X0 = copy(p_noise)
    p_clean = zeros(T, size(p))
    v_init = copy(v0)
    p_clean .= (p - (one(T) - v_init) * p_noise) / v_init
    tol = T(10.0)^(-digits)
    v_old = typemax(T)
    W = zeros(T, size(p))
    best_v0 = one(T)
    best_W = W
    active_set = nothing
    res = nothing
    while abs(v0 - v_old) > tol
        v_old = v0
        v_trial = min(v0 + ϵ, one(T))
        p_cur = p_clean * v_trial + (1 - v_trial) * p_noise
        f, grad! = fw_quadratic_f_and_grad(p_cur)

        if active_set === nothing
            active_set = FrankWolfe.ActiveSetQuadraticProductCaching(
                [(one(T), X0)], I, -p_cur
            )
        else
            FrankWolfe.update_active_set_quadratic!(active_set, -p_cur)
        end
        res = FrankWolfe.blended_pairwise_conditional_gradient(
            f,
            grad!,
            lmo,
            active_set;
            verbose=verbose,
            line_search=FrankWolfe.Shortstep(one(T)),
            lazy=lazy,
            print_iter=10^5,
            max_iteration=10^8,
            callback=SteeringDetection._early_stop(),
       )

        x, _, primal, dual_gap, status, _, _ = res
        if status == FrankWolfe.STATUS_TIMEOUT
            break
        end

        if dual_gap < primal
            W = p_cur - x
            β = dot(W, res.v)
            val_clean = sum(W .* p_clean)
            val_noise = sum(W .* p_noise)
            v0 = clamp((β - val_noise) / (val_clean - val_noise), zero(T), one(T))
            println(v0)
            if v0 < best_v0 && β < val_clean
                best_v0 = v0
                best_W = W
            end
        else
            return best_v0, best_W, res
        end
    end
    return best_v0, best_W, res
end
export visibility_threshold

"""
    visibility_threshold(lmo_factory, k_range, p, p_noise, v0 = one(T); digits, time_limit, ϵ)

Sweep `k` over `k_range`, creating `lmo_factory(k)` for each value, and find the
critical visibility for each k using a lightweight primal-gap bisection.
 
Returns `Vector{Tuple{Int,T}}` of `(k, v_crit)` pairs.
"""
function visibility_threshold(
    lmo_factory,
    k_range::AbstractVector{Int},
    p::AbstractArray{T},
    p_noise::AbstractArray{T},
    v0::T = one(T);
    digits::Int = 5,
    ϵ::T = T(0.001),
    verbose::Bool = true,
    lazy::Bool = true,
    ) where {T <: Real}

    @assert zero(T) < v0 <= one(T)
    p_clean = zeros(T, size(p))
    p_clean .= (p - (one(T) - v0) * p_noise) / v0
    tol = T(10.0)^(-digits)
    results = Vector{Tuple{Int, T}}()

    for k in k_range
        lmo = lmo_factory(k)
        X0 = copy(p_noise)
        best_v0 = one(T)
        v_trial = v0
        primal = zero(T)
        active_set = nothing

        while v_trial > tol
            p_cur = p_clean * v_trial + (1 - v_trial) * p_noise
            f, grad! = fw_quadratic_f_and_grad(p_cur)

            if active_set === nothing
                active_set = FrankWolfe.ActiveSetQuadraticProductCaching(
                    [(one(T), X0)], I, -p_cur
                )
            else
                FrankWolfe.update_active_set_quadratic!(active_set, -p_cur)
            end

            res = FrankWolfe.blended_pairwise_conditional_gradient(
                f,
                grad!,
                lmo,
                active_set;
                verbose=verbose,
                line_search=FrankWolfe.Shortstep(one(T)),
                lazy=lazy,
                print_iter=10^5,
                max_iteration=10^8,
                callback=SteeringDetection._early_stop(),
            )
            _, _, primal, dual_gap, status, _, _ = res
            if status == FrankWolfe.STATUS_TIMEOUT
                break
            end
            if dual_gap < primal
                best_v0 = v_trial
                v_trial = max(v_trial - primal - ϵ, zero(T))
            else
                break
            end
        end
        push!(results, (k, best_v0))
    end
    return results
end
