"""
    set_certification(lmo, p, p_0; active_set=nothing, certify_test = 100, ϵ_0 = T(1000), ϵ_1 = zero(T))
"""
function set_certification(
    lmo::FrankWolfe.LinearMinimizationOracle,
    p::AbstractArray{T},
    p_0::AbstractArray{T};
    active_set=nothing,
    certify_test = 100, 
    ϵ_0 = T(1000), 
    ϵ_1 = zero(T)) where {T <: Real}

    X0 = copy(p_0)
    δ = zero(T)
    # ϵ = one(T)
    ϵ = ϵ_0
    r_list = T[]
    ϵ_list = T[]
    r_th = separable_ball_radius(T, lmo)
    res = (active_set = active_set, primal = zero(T))
    for _ in 1:certify_test
        p_rec = (1+ϵ) * p - ϵ * p_0
        f, grad! = fw_quadratic_f_and_grad(p_rec)

        if active_set === nothing
            active_set = FrankWolfe.ActiveSetQuadraticProductCaching(
                [(one(T), X0)], I, -p_rec
            )
        else
            FrankWolfe.update_active_set_quadratic!(active_set, -p_rec)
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
        δ = sqrt(2 * res.primal)
        r = δ / ϵ
        if r < r_th
            return (sep = true, res = res)
        else
            ϵ = (ϵ + ϵ_1) / 2
            push!(r_list, r)
            push!(ϵ_list, ϵ)
        end
    end
    return (sep = false, res = (active_set = nothing, primal = zero(T)), r = r_list, ϵ = ϵ_list)
end
export set_certification

"""
    separable_ball_radius(lmo)

    Computes the radius of the biggest ball B in the probability space such that any distribution
    inside B can be obtained using a separable state under different measurement assumptions.
"""
function separable_ball_radius(lmo::EfficientBehaviorEntanglementLMO{T}) where {T <: Real}
    D = lmo.da*lmo.db
    
    VA = reshape(lmo.A, lmo.da^2, lmo.oa * lmo.mx)
    VB = reshape(lmo.B, lmo.db^2, lmo.ob * lmo.my)
    
    KA = Symmetric(real.(VA' * VA))
    KB = Symmetric(real.(VB' * VB))
    
    rA = min(lmo.da^2, lmo.mx*(lmo.oa-1)+1)
    rB = min(lmo.db^2, lmo.my*(lmo.ob-1)+1)

    α = smallest_nonzero_eig(KA, rA)
    β = smallest_nonzero_eig(KB, rB)

    return(sqrt((α*β)/(D*(D-1))))
end

function separable_ball_radius(lmo::EfficientBehaviorSteeringLMO{T}) where {T <: Real}
    VB = reshape(lmo.B, lmo.db^2, lmo.ob * lmo.my)

    KB = Symmetric(real.(VB' * VB))
    rB = min(lmo.db^2, lmo.my*(lmo.ob-1)+1)
    β = smallest_nonzero_eig(KB, rB)

    return(sqrt(β)/(lmo.db*sqrt(lmo.oa/lmo.mx + lmo.mx*lmo.oa*(lmo.oa-1))))
end

function separable_ball_radius(lmo::EfficientBehaviorBellLMO{T}) where {T <: Real}
    return()
end
