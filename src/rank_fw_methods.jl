"""
    _half_step(left_ops, right_ops; initial_factor, exact_threshold=128, tol, rng, verbose=false)

Find the minimum eigenpair of the Hermitian map

`X ↦ sum(left_ops[:,:,x,y] * X * right_ops[:,:,x,y])`.

`left_ops` has shape `(d,d,mx,my)` and `right_ops` has shape `(k,k,mx,my)`. 

When `d*k <= exact_threshold`, the map is assembled and diagonalized exactly.
Larger problems are solved matrix-free with KrylovKit.

Returns `(factor, value)`, where `factor` is the normalized `d×k` minimum
eigenvector and `value` is its eigenvalue.

For matrix-free solves, a nonzero `initial_factor` is perturbed slightly using
`rng` so an invariant excited eigenspace cannot trap the Krylov iteration.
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
    exact_threshold >= 0 || throw(ArgumentError("exact_threshold must be nonnegative"))
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive"))
    size(left_ops, 1) == d && size(right_ops) == (k, k, o, m) ||
        throw(DimensionMismatch("half-step operators must be square with matching outcomes/settings"))
    d > 0 && k > 0 || throw(ArgumentError("half-step dimensions must be positive"))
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
    initial_vector = randn(rng, Complex{T}, dimension)
    if has_initial_factor
        # A residual test alone cannot distinguish a minimum eigenvector from
        # an excited eigenvector. Retain a component outside the warm-start
        # invariant subspace, well above the eigensolver tolerance.
        initial_vector .*= T(0.01) * norm(initial_factor) / norm(initial_vector)
        initial_vector .+= vec(initial_factor)
    end

    values, vectors, info = KrylovKit.eigsolve(
        linear_map,
        initial_vector,
        1,
        :SR;
        ishermitian=true,
        tol=tol,
        eager=has_initial_factor,
    )
    info.converged >= 1 || error("Half-step eigensolver did not converge; increase exact_threshold or relax tol")

    factor = reshape(vectors[1], d, k)
    return factor, real(values[1])
end


"""
    FrankWolfe.compute_extreme_point(lmo::SchmidtNumberLMO, C)

SDP-free bounded-Schmidt-rank alternating minimization for trusted measurements.
"""
function FrankWolfe.compute_extreme_point(
    lmo::SchmidtNumberLMO{T},
    C::AbstractArray{T,4};
    maxiter::Int=10,
    tol::T = sqrt(eps(T)),
    restarts::Int=2,
    exact_threshold::Int=128,
    rng::AbstractRNG=Random.default_rng(),
    verbose::Bool=false,
) where {T<:Real}
    _check_oracle_call(lmo, C, maxiter, restarts, tol, exact_threshold)

    best_val = T(Inf)
    best_L = similar(lmo.L)
    best_R = similar(lmo.R)

    BT = PermutedDimsArray(lmo.B, (2, 1, 3, 4))
    warmstart = all(iszero, lmo.R)

    da = lmo.da
    db = lmo.db
    k = lmo.k

    for pass in 1:restarts+1

        pass == 1 && !warmstart ? nothing : lmo.R .= _random_isometry(rng, T, db, k)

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


# Rank-one steering: probabilities and Alice's exact deterministic best response.
function _steering_rank_one_probabilities!(q, tmp, BT, R)
    state = vec(R)
    @inbounds for y in axes(q, 2), b in axes(q, 1)
        mul!(tmp, view(BT, :, :, b, y), state)
        q[b, y] = real(dot(state, tmp))
    end
    return q
end

function _steering_rank_one_strategy!(strategy, C, q)
    changed = false
    value = zero(eltype(C))
    @inbounds for x in axes(C, 3)
        best_a = 1
        best_score = typemax(eltype(C))
        for a in axes(C, 1)
            score = zero(eltype(C))
            for y in axes(C, 4), b in axes(C, 2)
                score += C[a, b, x, y] * q[b, y]
            end
            if score < best_score
                best_a, best_score = a, score
            end
        end
        changed |= strategy[x] != best_a
        strategy[x] = best_a
        value += best_score
    end
    return changed, value
end

function _steering_rank_one_extreme_point(
    lmo::SteeringLMO{T}, C;
    maxiter, tol, restarts, exact_threshold, rng, verbose,
) where {T<:Real}
    BT = PermutedDimsArray(lmo.B, (2, 1, 3, 4))
    q = zeros(T, lmo.ob, lmo.my)
    tmp = Vector{Complex{T}}(undef, lmo.db)
    strategy = ones(Int, lmo.mx)
    best_strategy = similar(strategy)
    best_R = similar(lmo.R)
    best_val = T(Inf)
    has_warmstart = !all(iszero, lmo.R)
    dense = lmo.db <= exact_threshold
    G = dense ? zeros(Complex{T}, lmo.db, lmo.db) : nothing

    for pass in 1:restarts+1
        if pass != 1 || !has_warmstart
            lmo.R .= _random_isometry(rng, T, lmo.db, 1)
        end
        _steering_rank_one_probabilities!(q, tmp, BT, lmo.R)
        _steering_rank_one_strategy!(strategy, C, q)
        prev_val = T(Inf)
        cur_val = T(Inf)

        for _ in 1:maxiter
            # For a fixed strategy, Bob minimizes a weighted sum of his effects.
            for y in 1:lmo.my, b in 1:lmo.ob
                coefficient = zero(T)
                for x in 1:lmo.mx
                    coefficient += C[strategy[x], b, x, y]
                end
                lmo.SB[1, 1, b, y] = coefficient
            end
            if dense
                fill!(G, zero(eltype(G)))
                for y in 1:lmo.my, b in 1:lmo.ob
                    coefficient = real(lmo.SB[1, 1, b, y])
                    @views G .+= coefficient .* BT[:, :, b, y]
                end
                decomposition = eigen!(Hermitian(G))
                lmo.R[:, 1] .= view(decomposition.vectors, :, 1)
            else
                new_R, _ = _half_step(
                    BT, lmo.SB; initial_factor=lmo.R,
                    exact_threshold, tol, rng, verbose,
                )
                lmo.R .= new_R
            end
            lmo.R ./= norm(lmo.R)

            _steering_rank_one_probabilities!(q, tmp, BT, lmo.R)
            changed, cur_val = _steering_rank_one_strategy!(strategy, C, q)
            # Score the updated strategy/state pair, including at maxiter=1.
            if !changed && isfinite(prev_val) &&
               abs(prev_val - cur_val) <= tol * (1 + abs(prev_val))
                break
            end
            prev_val = cur_val
        end
        if cur_val < best_val
            best_val = cur_val
            copy!(best_R, lmo.R)
            copy!(best_strategy, strategy)
        end
    end

    # Retain the best state and matching response for the next oracle call.
    copy!(lmo.R, best_R)
    fill!(lmo.τ, zero(eltype(lmo.τ)))
    for x in 1:lmo.mx
        lmo.τ[1, 1, best_strategy[x], x] = one(T)
    end
    _steering_rank_one_probabilities!(q, tmp, BT, lmo.R)
    behavior = zeros(T, lmo.oa, lmo.ob, lmo.mx, lmo.my)
    for x in 1:lmo.mx, y in 1:lmo.my, b in 1:lmo.ob
        behavior[best_strategy[x], b, x, y] = q[b, y]
    end
    verbose && @info "rank-one steering altmin done" objective=dot(C, behavior)
    return behavior
end

"""
    FrankWolfe.compute_extreme_point(lmo::SteeringLMO, C)

Bounded-Schmidt-rank alternating minimization for high-dimensional steering.

For `k=1`, alternate exact deterministic response selection for Alice with
an eigenvalue problem for Bob, without solving an SDP. The first pass reuses
the previous nonzero `lmo.R`; the remaining passes use random initial states.
The best state and its matching response are stored in `lmo.R` and `lmo.τ`.

For `k>1`, alternate between an SDP for Alice and an eigenvalue problem for Bob.

In the SDP-step the optimal Alice assemblage is found by solving the SDP
    min Σ_{a,b,x,y} C[a,b,x,y] * tr[τ[:,:,a,x] * (R⁺ * B[:,:,b,y]ᵀ * R)]
    s.t. τ ⪰ 0, ∑_a τ[:,:,a,x] = I_k ∀ x

The eigenvalue problem is solved using the helper function `_half_step`.
"""
function FrankWolfe.compute_extreme_point(
    lmo::SteeringLMO{T},
    C::AbstractArray{T,4};
    maxiter::Int=40,
    tol::T = sqrt(eps(T)),
    restarts::Int=2,
    exact_threshold::Int=128,
    rng::AbstractRNG=Random.default_rng(),
    verbose::Bool=false,
) where {T<:Real}
    _check_oracle_call(lmo, C, maxiter, restarts, tol, exact_threshold)

    if lmo.k == 1
        return _steering_rank_one_extreme_point(
            lmo, C; maxiter, tol, restarts, exact_threshold, rng, verbose,
        )
    end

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

        pass == 1 && !warmstart ? nothing : lmo.R .= _random_isometry(rng, T, lmo.db, k)/sqrt(k)
        prev_val = T(Inf)
        cur_val = T(Inf)

        for _ in 1:maxiter
            # τ-step

            fill!(lmo.SA, zero(eltype(lmo.SA)))

            #SA[:,:,a,x] = Σ_{b,y} C[a,b,x,y] * (R' * B[:,:,b,y]ᵀ * R)
            for y in 1:lmo.my, b in 1:lmo.ob
                @views RBR = lmo.R' * BT[:, :, b, y] * lmo.R
                for x in 1:lmo.mx, a in 1:lmo.oa
                    @views lmo.SA[:, :, a, x] .+= C[a, b, x, y] .* RBR
                end
            end

            _solve_effects!(lmo.τ, model, τ_variables, lmo.SA)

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

    lmo.τ .= best_τ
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
    FrankWolfe.compute_extreme_point(lmo::BellLMO, C)

Bounded-Schmidt-rank alternating minimization for high-dimensional Bell 
non-locality.

The optimization problem is solved by alternating between two SDP steps,
for Alice and Bob respectively.

In the first SDP-step Alice assemblage is found by solving for fixed σ:
    min Σ_{a,b,x,y} C[a,b,x,y] * tr[τ[:,:,a,x] * σ[:,:,b,y]]
    s.t. τ ⪰ 0, ∑_a τ[:,:,a,x] = I_k ∀ x

Similarly for the second optimization we solve for fixed τ:
    min Σ_{a,b,x,y} C[a,b,x,y] * tr[τ[:,:,a,x] * σ[:,:,b,y]]
    s.t. σ ⪰ 0, ∑_b σ[:,:,b,y] = ρ ∀ y, ρ ⪰ 0, tr(ρ) = 1

"""
function FrankWolfe.compute_extreme_point(
    lmo::BellLMO{T},
    C::AbstractArray{T,4};
    maxiter::Int=40,
    tol::T = sqrt(eps(T)),
    restarts::Int=4,
    exact_threshold::Int=128,
    rng::AbstractRNG=Random.default_rng(),
    verbose::Bool=false,
) where {T<:Real}
    _check_oracle_call(lmo, C, maxiter, restarts, tol, exact_threshold)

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
                for (b, M) in enumerate(_random_povm(rng, T, k, lmo.ob))
                    lmo.σ[:, :, b, y] .= M / k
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
                    @views lmo.SA[:, :, a, x] .+= C[a, b, x, y] .* σby
                end
            end
            _solve_effects!(lmo.τ, A_model, τ_variables, lmo.SA)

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

            _solve_effects!(lmo.σ, B_model, σ_variables, lmo.SB)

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
            @views behavior[a, b, x, y] = real(dot(best_τ[:, :, a, x], best_σby))
        end
    end

    if verbose
        @info "efficient Bell altmin done" best_val objective=dot(C, behavior)
    end

    return behavior
end

"""
    FrankWolfe.compute_extreme_point(lmo::MultipartiteLMO, C; kwargs...)

Minimize over the union of the supplied bipartite cut oracles. The constructor
determines the trust model and allowed orientations. With fully trusted
measurements and `k=1` the convex hull is the biseparable behavior set.
Grouped steering/Bell models allow joint responses within untrusted groups.
The tensor convention is `(outcomes..., settings...)` in party order.
"""
function FrankWolfe.compute_extreme_point(
    lmo::MultipartiteLMO{N,T}, C::AbstractArray{T}; kwargs...,
) where {N,T}
    size(C) == _behavior_size(lmo) || throw(DimensionMismatch("C must match all party outcomes and settings"))
    all(isfinite, C) || throw(ArgumentError("C must be finite"))
    best_value = T(Inf)
    best_behavior = similar(C)
    for (oracle, partition) in zip(lmo.lmos, lmo.partitions)
        grouped = group_dims(C, partition)
        atom = FrankWolfe.compute_extreme_point(oracle, grouped; kwargs...)
        value = dot(grouped, atom)
        if value < best_value
            best_value = value
            best_behavior .= ungroup_dims(atom, partition, size(C))
        end
    end
    isfinite(best_value) || error("Multipartite oracle did not produce a finite solution")
    return best_behavior
end
