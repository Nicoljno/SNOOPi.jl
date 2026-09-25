"""
    _half_step(left_ops, right_ops; initial_factor, exact_threshold=128, tol,
               rng, verbose=false)

Find the minimum eigenpair of the Hermitian map

`X ↦ sum(left_ops[:,:,x,y] * X * right_ops[:,:,x,y])`.

`left_ops` has shape `(d,d,mx,my)` and `right_ops` has shape `(k,k,mx,my)`. 

When `d*k <= exact_threshold`, the map is assembled and diagonalized exactly.
Larger problems are solved matrix-free with KrylovKit.

Returns `(factor, value)`, where `factor` is the normalized `d×k` minimum
eigenvector and `value` is its eigenvalue.

For matrix-free solves, `initial_factor` is used as the Krylov starting vector.
If it is omitted or zero, a random starting vector is generated using `rng`.
"""
function _half_step(
    left_ops::AbstractArray{Complex{T},4},
    right_ops::AbstractArray{Complex{T},4};
    initial_factor::Union{Nothing,AbstractMatrix{Complex{T}}}=nothing,
    exact_threshold::Int=128,
    tol::T=sqrt(eps(T)),
    rng::AbstractRNG=Random.default_rng(),
    verbose::Bool=false,
) where {T<:Real}
    
    k = size(right_ops, 1)
    _, d, o, m = size(left_ops)
    @assert exact_threshold >= 0 "exact_threshold must be nonnegative"
    initial_factor === nothing || size(initial_factor) == (d, k) ||
        throw(DimensionMismatch("initial_factor must have size ($d, $k)"))

    dimension = d * k
    if dimension <= exact_threshold
        operator = zeros(Complex{T}, dimension, dimension)
        @inbounds for ins in 1:m, outs in 1:o
            left_op = @view left_ops[:, :, outs, ins]
            right_op = @view right_ops[:, :, outs, ins]
            operator .+= kron(transpose(right_op), left_op)
        end

        decomposition = eigen(Hermitian(operator))
        factor = reshape(decomposition.vectors[:, 1], d, k)
        return factor, real(decomposition.values[1])
    end

    # Build the slice views once rather than allocating them in every Krylov
    # application and for every term.
    left_slices = [
        view(left_ops, :, :, outs, ins) for ins in 1:m for outs in 1:o
    ]
    right_slices = [
        view(right_ops, :, :, outs, ins) for ins in 1:m for outs in 1:o
    ]

    # KrylovKit requires a fresh output for every application, but the
    # intermediate product can be shared because applications are sequential.
    tmp = zeros(Complex{T}, d, k)
    function linear_map(vectorized_X)
        X = reshape(vectorized_X, d, k)
        Y = zeros(Complex{T}, d, k)

        @inbounds for term in eachindex(left_slices, right_slices)
            mul!(tmp, left_slices[term], X)
            mul!(Y, tmp, right_slices[term], one(T), one(T))
        end

        return vec(Y)
    end

    has_initial_factor =
        initial_factor !== nothing && !all(iszero, initial_factor)
    initial_vector = has_initial_factor ?
        vec(copy(initial_factor)) : randn(rng, Complex{T}, dimension)

    values, vectors, info = KrylovKit.eigsolve(
        linear_map,
        initial_vector,
        1,
        :SR;
        ishermitian=true,
        tol=tol,
        eager=has_initial_factor,
    )
    if verbose && info.converged < 1
        @warn "Half-step eigensolver did not converge"
    end

    factor = reshape(vectors[1], d, k)
    return factor, real(values[1])
end


"""
    FrankWolfe.compute_extreme_point(lmo::EfficientBehaviorEntanglementLMO, C)

SDP-free bounded-Schmidt-rank alternating minimization for trusted measurements.
"""
function FrankWolfe.compute_extreme_point(
    lmo::EfficientBehaviorEntanglementLMO{T},
    C::Array{T,4};
    maxiter::Int=10,
    tol::T = sqrt(eps(T)),
    restarts::Int=2,
    exact_threshold::Int=128,
    rng::AbstractRNG=Random.default_rng(),
    verbose::Bool=false,
) where {T<:Real}
    @assert size(C) == (lmo.oa, lmo.ob, lmo.mx, lmo.my) "C must have size (oa,ob,mx,my)"

    best_val = T(Inf)
    best_L = similar(lmo.L)
    best_R = similar(lmo.R)

    BT = PermutedDimsArray(lmo.B, (2, 1, 3, 4))
    warmstart = all(iszero, lmo.R)

    da = lmo.da
    db = lmo.db
    k = lmo.k

    for pass in 1:restarts+1

        pass == 1 && !warmstart ? nothing : lmo.R .= random_isometry(Complex{T}, db, k)

        prev_val = T(Inf)
        cur_val = T(Inf)

        for _ in 1:maxiter
            # L-step

            fill!(lmo.SA, zero(eltype(lmo.SA)))

            #SA[:,:,a,x] = Σ_{b,y} C[a,b,x,y] * (R' * B[:,:,b,y]ᵀ * R)
            for y in 1:lmo.my, b in 1:lmo.ob
                @views RBR = lmo.R' * BT[:, :, b, y] * lmo.R
                for x in 1:lmo.mx, a in 1:lmo.oa
                    @views lmo.SA[:, :, a, x] .+=
                        C[a, b, x, y] .* RBR
                end
            end

            new_L, cur_val = _half_step(
                lmo.A, lmo.SA;
                initial_factor=lmo.L,
                exact_threshold=exact_threshold,
                tol=tol,
                rng=rng,
                verbose=verbose,
            )
            lmo.L .= new_L

            # re-gauge L to be an isometry, modify R accordingly
            factorization = qr(lmo.L)
            lmo.TL .= factorization.R
            lmo.L .= Matrix(factorization.Q)
            lmo.R .= lmo.R * lmo.TL'

            # R-step
            fill!(lmo.SB, zero(eltype(lmo.SB)))

            # SB[:,:,b,y] = Σ_{a,x} C[a,b,x,y] * (L' * A[:,:,a,x] * L)
            for x in 1:lmo.mx, a in 1:lmo.oa
                @views LAL = lmo.L' * lmo.A[:, :, a, x] * lmo.L
                for y in 1:lmo.my, b in 1:lmo.ob
                    @views lmo.SB[:, :, b, y] .+=
                        C[a, b, x, y] .* LAL
                end
            end

            new_R, cur_val = _half_step(
                BT, lmo.SB;
                initial_factor=lmo.R,
                exact_threshold=exact_threshold,
                tol=tol,
                rng=rng,
                verbose=verbose,
            )
            lmo.R .= new_R

            # re-gauge R to be an isometry, modify L accordingly
            factorization = qr(lmo.R)
            lmo.TL .= factorization.R
            lmo.R .= Matrix(factorization.Q)
            lmo.L .= lmo.L * lmo.TL'

            if isfinite(prev_val) && abs(prev_val - cur_val) ≤ tol * (1 + abs(prev_val))
                break
            end
            prev_val = cur_val
        end
        if cur_val < best_val
            best_val = cur_val
            copy!(best_L, lmo.L)
            copy!(best_R, lmo.R)
        end
    end

    lmo.L .= best_L
    lmo.R .= best_R

    # evaluate the optimal behavior and return
    M = best_L * best_R'
    M ./= norm(M)

    behavior = zeros(T, lmo.oa, lmo.ob, lmo.mx, lmo.my)
    AM = similar(M)
    AMB = similar(M)

    for x in 1:lmo.mx, a in 1:lmo.oa
        @views mul!(AM, lmo.A[:, :, a, x], M)

        for y in 1:lmo.my, b in 1:lmo.ob
            @views mul!(AMB, AM, transpose(lmo.B[:, :, b, y]))
            behavior[a, b, x, y] = real(dot(M, AMB))
        end
    end

    return behavior
end


"""
    FrankWolfe.compute_extreme_point(lmo::EfficientBehaviorSteeringLMO, C)

Bounded-Schmidt-rank alternating minimization for high-dimensional steering.

The optimization problem is solved by alternating between an SDP for Alice
and an eigenvalue problem for Bob.

In the SDP-step the optimal Alice assemblage is found by solving the SDP
    min Σ_{a,b,x,y} C[a,b,x,y] * tr[τ[:,:,a,x] * (R⁺ * B[:,:,b,y]ᵀ * R)]
    s.t. τ ⪰ 0, ∑_a τ[:,:,a,x] = I_k ∀ x

The eigenvalue problem is solved using the helper function `_half_step`.
"""
function FrankWolfe.compute_extreme_point(
    lmo::EfficientBehaviorSteeringLMO{T},
    C::Array{T,4};
    maxiter::Int=40,
    tol::T = sqrt(eps(T)),
    restarts::Int=2,
    exact_threshold::Int=128,
    rng::AbstractRNG=Random.default_rng(),
    verbose::Bool=false,
) where {T<:Real}
    @assert size(C) == (lmo.oa, lmo.ob, lmo.mx, lmo.my) "C must have size (oa,ob,mx,my)"

    best_val = T(Inf)
    best_τ = similar(lmo.τ)
    best_R = similar(lmo.R)
    warmstart = all(iszero, lmo.R)

    BT = PermutedDimsArray(lmo.B, (2, 1, 3, 4))
    model = lmo.model
    τ_variables = lmo.τ_variables
    verbose ? unset_silent(model) : set_silent(model)

    k = lmo.k

    for pass in 1:restarts+1

        pass == 1 && !warmstart ? nothing : lmo.R .= random_isometry(Complex{T}, lmo.db, k)/sqrt(k)
        prev_val = T(Inf)
        cur_val = T(Inf)

        for _ in 1:maxiter
            # τ-step

            fill!(lmo.SA, zero(eltype(lmo.SA)))

            #SA[:,:,a,x] = Σ_{b,y} C[a,b,x,y] * (R' * B[:,:,b,y]ᵀ * R)
            for y in 1:lmo.my, b in 1:lmo.ob
                @views RBR = lmo.R' * BT[:, :, b, y] * lmo.R
                for x in 1:lmo.mx, a in 1:lmo.oa
                    @views lmo.SA[:, :, a, x] .+=
                        C[a, b, x, y] .* RBR
                end
            end

            # The feasible set is fixed, so only replace the objective of the
            # model stored in the LMO.
            objective = @expression(
                model,
                sum(
                    lmo.SA[i, j, a, x] * τ_variables[a, x][j, i]
                    for i in 1:k, j in 1:k, a in 1:lmo.oa, x in 1:lmo.mx
                ),
            )
            set_objective_function(model, real(objective))
            optimize!(model)

            if !is_solved_and_feasible(model)
                error("The τ-step SDP failed with status $(termination_status(model)).")
            end

            for x in 1:lmo.mx, a in 1:lmo.oa
                lmo.τ[:, :, a, x] .= value.(τ_variables[a, x])
            end

            # R-step
            fill!(lmo.SB, zero(eltype(lmo.SB)))
            for x in 1:lmo.mx, a in 1:lmo.oa
                τax = @view lmo.τ[:, :, a, x]
                for y in 1:lmo.my, b in 1:lmo.ob
                    @views lmo.SB[:, :, b, y] .+= C[a, b, x, y] .* τax
                end
            end

            new_R, cur_val = _half_step(
                BT, lmo.SB;
                initial_factor=lmo.R,
                exact_threshold=exact_threshold,
                tol=tol,
                rng=rng,
                verbose=verbose,
            )
            lmo.R .= new_R

            # The gauge here is only renormalising R.
            lmo.R ./= norm(lmo.R)

            if isfinite(prev_val) && abs(prev_val - cur_val) ≤ tol * (1 + abs(prev_val))
                break
            end
            prev_val = cur_val
        end
        if cur_val < best_val
            best_val = cur_val
            copy!(best_τ, lmo.τ)
            copy!(best_R, lmo.R)
        end
    end

    lmo.R .= best_R

    # evaluate the optimal behavior and return
    behavior = zeros(T, lmo.oa, lmo.ob, lmo.mx, lmo.my)
    BR = similar(best_R)
    RBR = zeros(Complex{T}, k, k)

    for y in 1:lmo.my, b in 1:lmo.ob
        @views mul!(BR, transpose(lmo.B[:, :, b, y]), best_R)
        mul!(RBR, best_R', BR)
        for x in 1:lmo.mx, a in 1:lmo.oa
            @views behavior[a, b, x, y] = real(dot(best_τ[:, :, a, x], RBR))
        end
    end

    if verbose
        @info "efficient steering altmin done" best_val objective=dot(C, behavior)
    end

    return behavior
end


"""
    FrankWolfe.compute_extreme_point(lmo::EfficientBehaviorBellLMO, C)

Bounded-Schmidt-rank alternating minimization for high-dimensional Bell 
non-locality.

The optimization problem is solved by alternating between two SDP steps,
for Alice and Bob respectively.

In the first SDP-step Alice assemblage is found by solving for fixed σ:
    min Σ_{a,b,x,y} C[a,b,x,y] * tr[τ[:,:,a,x] * σ[:,:,b,y]]
    s.t. τ ⪰ 0, ∑_a τ[:,:,a,x] = I_k ∀ x

Similarly for the second optimization we solve for fixed τ:
    min Σ_{a,b,x,y} C[a,b,x,y] * tr[τ[:,:,a,x] * σ[:,:,b,y]]
    s.t. σ ⪰ 0, ∑_b σ[:,:,b,y] = I_k ∀ y

"""
function FrankWolfe.compute_extreme_point(
    lmo::EfficientBehaviorBellLMO{T},
    C::Array{T,4};
    maxiter::Int=40,
    tol::T = sqrt(eps(T)),
    restarts::Int=4,
    exact_threshold::Int=128,
    rng::AbstractRNG=Random.default_rng(),
    verbose::Bool=false,
) where {T<:Real}
    @assert size(C) == (lmo.oa, lmo.ob, lmo.mx, lmo.my) "C must have size (oa,ob,mx,my)"
    
    best_val = T(Inf)
    best_τ = copy(lmo.τ)
    best_σ = copy(lmo.σ)
    warmstart = all(iszero, lmo.σ)

    A_model = lmo.A_model
    B_model = lmo.B_model
    τ_variables = lmo.τ_variables
    σ_variables = lmo.σ_variables

    verbose ? unset_silent(A_model) : set_silent(A_model)
    verbose ? unset_silent(B_model) : set_silent(B_model)

    k = lmo.k

    for pass in 1:restarts+1
        if pass != 1 || warmstart
            for y in 1:lmo.my
                for (b, M) in enumerate(random_povm(Complex{T}, k, lmo.ob))
                    lmo.σ[:, :, b, y] .= M
                end
            end
        end
        prev_val = T(Inf)
        cur_val = T(Inf)

        for _ in 1:maxiter
            # τ-step

            fill!(lmo.SA, zero(eltype(lmo.SA)))

            #SA[:,:,a,x] = Σ_{b,y} C[a,b,x,y] * σ[:,:,b,y]
            for y in 1:lmo.my, b in 1:lmo.ob
                σby = @view lmo.σ[:, :, b, y]
                for x in 1:lmo.mx, a in 1:lmo.oa
                    @views lmo.SA[:, :, a, x] .+=
                        C[a, b, x, y] .* σby
                end
            end
            # The feasible set is fixed, so only replace the objective of the
            # model stored in the LMO.
            objective = @expression(
                A_model,
                sum(
                    lmo.SA[i, j, a, x] * τ_variables[a, x][j, i]
                    for i in 1:k, j in 1:k, a in 1:lmo.oa, x in 1:lmo.mx
                ),
            )
            set_objective_function(A_model, real(objective))
            optimize!(A_model)

            if !is_solved_and_feasible(A_model)
                error("The τ-step SDP failed with status $(termination_status(A_model)).")
            end

            for x in 1:lmo.mx, a in 1:lmo.oa
                lmo.τ[:, :, a, x] .= value.(τ_variables[a, x])
            end

            # σ-step
            fill!(lmo.SB, zero(eltype(lmo.SB)))

            #SB[:,:,b,y] = Σ_{a,x} C[a,b,x,y] * τ[:,:,a,x]
            for x in 1:lmo.mx, a in 1:lmo.oa
                τax = @view lmo.τ[:,:,a,x]
                for y in 1:lmo.my, b in 1:lmo.ob
                    @views lmo.SB[:, :, b, y] .+=
                        C[a, b, x, y] .* τax
                end
            end

            # The feasible set is fixed, so only replace the objective of the
            # B_model stored in the LMO.
            objective = @expression(
                B_model,
                sum(
                    σ_variables[b, y][i, j] * lmo.SB[j, i, b, y]
                    for i in 1:k, j in 1:k, b in 1:lmo.ob, y in 1:lmo.my
                ),
            )
            set_objective_function(B_model, real(objective))
            optimize!(B_model)

            if !is_solved_and_feasible(B_model)
                error("The σ-step SDP failed with status $(termination_status(B_model)).")
            end

            for y in 1:lmo.my, b in 1:lmo.ob
                lmo.σ[:, :, b, y] .= value.(σ_variables[b, y])
            end

            cur_val = T(objective_value(B_model))
            isfinite(cur_val) || error("The σ-step returned a non-finite objective value.")

            if isfinite(prev_val) && abs(prev_val - cur_val) ≤ tol * (1 + abs(prev_val))
                break
            end
            prev_val = cur_val
        end
        if cur_val < best_val
            best_val = cur_val
            copy!(best_τ, lmo.τ)
            copy!(best_σ, lmo.σ)
        end
    end

    isfinite(best_val) || error("The Bell LMO did not produce a finite solution.")
    copy!(lmo.τ, best_τ)
    copy!(lmo.σ, best_σ)

    # evaluate the optimal behavior and return
    behavior = zeros(T, lmo.oa, lmo.ob, lmo.mx, lmo.my)

    for y in 1:lmo.my, b in 1:lmo.ob
        best_σby = @view best_σ[:,:,b,y]
        for x in 1:lmo.mx, a in 1:lmo.oa
            @views behavior[a, b, x, y] =
                real(dot(best_τ[:, :, a, x], best_σby))
        end
    end

    if verbose
        @info "efficient Bell altmin done" best_val objective=dot(C, behavior)
    end

    return behavior
end
