"""
    fw_quadratic_f_and_grad(P)

Return the squared Euclidean distance objective `sum(abs2, X - P)/2`
and its in-place gradient, for a behavior tensor of any order.
"""
function fw_quadratic_f_and_grad(P::AbstractArray{T}) where {T<:Real}
    f = X -> begin
        size(X) == size(P) || throw(DimensionMismatch("X and P must have the same size"))
        # Evaluate residuals directly to avoid cancellation near the target.
        sum(abs2(X[i] - P[i]) for i in eachindex(X, P)) / 2
    end
    grad! = (storage, X) -> begin
        size(storage) == size(X) == size(P) ||
            throw(DimensionMismatch("gradient, X and P must have the same size"))
        @. storage = X - P
        storage
    end
    return f, grad!
end
export fw_quadratic_f_and_grad

# Keep oracle tuning separate from Frank-Wolfe options.
struct _ConfiguredLMO{L,O} <: FrankWolfe.LinearMinimizationOracle
    lmo::L
    options::O
end
FrankWolfe.compute_extreme_point(lmo::_ConfiguredLMO, C; kwargs...) =
    FrankWolfe.compute_extreme_point(lmo.lmo, C; kwargs..., lmo.options...)

"""
    project_behavior(lmo, p; initial=nothing, active_set=nothing, lmo_options=(;), kwargs...)

Fit `p` by a convex combination of behaviors using Frank-Wolfe. The objective
is half the squared Euclidean distance. Return the FrankWolfe result, including
`x`, `primal`, `dual_gap`, `status`, and `active_set`.

An optional `initial` behavior and every atom in a reused `active_set` must be
feasible for this same oracle. Otherwise an oracle atom initializes the solve.
A reused active set is mutated. `lmo_options` controls the inner optimization;
remaining keywords are passed to FrankWolfe (e.g. `timeout`, `max_iteration`).
With alternating oracles, the gap is heuristic and does not certify exclusion.
"""
function project_behavior(
    lmo::FrankWolfe.LinearMinimizationOracle,
    p::AbstractArray{T};
    initial=nothing,
    active_set=nothing,
    lmo_options::NamedTuple=(;),
    verbose::Bool=false,
    lazy::Bool=true,
    gap_tol::Real=1e-7,
    target_primal::Real=1e-10,
    callback=nothing,
    kwargs...,
) where {T<:AbstractFloat}
    all(isfinite, p) || throw(ArgumentError("p must be finite"))
    oracle = _ConfiguredLMO(lmo, lmo_options)
    f, grad! = fw_quadratic_f_and_grad(p)
    if active_set === nothing
        X0 = initial === nothing ? FrankWolfe.compute_extreme_point(oracle, -p) : copy(initial)
        size(X0) == size(p) || throw(DimensionMismatch("initial and p must have the same size"))
        all(isfinite, X0) || throw(ArgumentError("initial must be finite"))
        active_set = FrankWolfe.ActiveSetQuadraticProductCaching([(one(T), X0)], I, -p)
    else
        initial === nothing || throw(ArgumentError("pass either initial or active_set"))
        size(active_set.x) == size(p) || throw(DimensionMismatch("active set and p must have the same size"))
        FrankWolfe.update_active_set_quadratic!(active_set, -p)
    end
    stop = _early_stop(; gap_tol, target_primal, callback)
    options = (; line_search=FrankWolfe.Shortstep(one(T)), epsilon=gap_tol,
               max_iteration=10_000, print_iter=1000, kwargs...)
    return FrankWolfe.blended_pairwise_conditional_gradient(
        f, grad!, oracle, active_set; verbose, lazy, callback=stop, options...,
    )
end
export project_behavior

# https://github.com/jmichel7/Combinat.jl
function _partitions(set::AbstractVector, k)
    res = Vector{Vector{eltype(set)}}[]
    if length(set) < k
        return res
    end
    if k == 1
        return [[collect(set)]]
    end
    for p in _partitions(set[1:end-1], k - 1)
        push!(res, vcat(p, [[set[end]]]))
    end
    for p in _partitions(set[1:end-1], k)
        for i in eachindex(p)
            u = copy(p)
            u[i] = vcat(u[i], [set[end]])
            push!(res, u)
        end
    end
    return res
end 

# Convert (i₁, i₂, ..., iₙ) into one index.
@inline function flatten_last(indices, sizes)
    idx = 1

    @inbounds for q in eachindex(sizes)
        idx = (idx - 1) * sizes[q] + indices[q]
    end

    return idx
end

function group_dims(C, partition)

    N = ndims(C) ÷ 2
    part_a, part_b = partition
    # reverse the order of the permutation to ensure that permutation is consistent with
    # the order given by flatten_last
    perm = vcat(reverse(part_a), reverse(part_b), N .+ reverse(part_a), N .+ reverse(part_b))
    grouped_sizes = (
                    prod(size(C, q) for q in part_a), 
                    prod(size(C, q) for q in part_b), 
                    prod(size(C, N+q) for q in part_a),
                    prod(size(C, N+q) for q in part_b)
                    )
    return reshape(permutedims(C, perm), grouped_sizes)

end

function ungroup_dims(
    CC::AbstractArray{T,4},
    partition,
    original_sizes::NTuple{N,Int},
) where {T,N}

    part_a, part_b = partition
    _shift = N ÷ 2
    # Must be identical to the permutation used by group_dims.
    perm = vcat(
        reverse(part_a),
        reverse(part_b),
        reverse(part_a) .+ _shift,
        reverse(part_b) .+ _shift,
    )

    ungrouped_sizes = ntuple(i -> original_sizes[perm[i]], length(original_sizes))

    C_permuted = reshape(CC, ungrouped_sizes)
    return permutedims(C_permuted, invperm(perm))
end


function kron_group(Ms, group, dim)

    # Dimensions of the resulting Array{eltype(Ms[1]),4}
    
    osizes = [size(Ms[q], 3) for q in group]
    msizes = [size(Ms[q], 4) for q in group]

    no = prod(osizes)
    nm = prod(msizes)

    result = Array{eltype(Ms[first(group)]),4}(
        undef, dim, dim, no, nm
    )

    for O in CartesianIndices(Tuple(osizes))
        oindices = Tuple(O)
        o = flatten_last(oindices, osizes)

        for M in CartesianIndices(Tuple(msizes))
            mindices = Tuple(M)
            m = flatten_last(mindices, msizes)

            # Kronecker product in the order specified by `group`
            q = first(group)

            K = Matrix(
                view(Ms[q], :, :, oindices[1], mindices[1])
            )

            for position in 2:length(group)
                q = group[position]
                K = kron(K, view(Ms[q],:,:,oindices[position],mindices[position]))
            end

            copyto!(view(result, :, :, o, m), K)
        end
    end

    return result
end


function kron_bipartition(Ms, partition, dims)
    length(partition) == 2 || throw(ArgumentError("Expected a bipartition with two groups"))

    A = kron_group(Ms, partition[1], dims[1])
    B = kron_group(Ms, partition[2], dims[2])

    return A, B
end

"""
    smallest_nonzero_eig(H, r; tol=eps(Float64))

    Computes the smallest non-zero eigenvalue of the matrix H, of rank(H) ≤ r.
    Returns the smallest eigenvalue implied by r if it exceeds tol, otherwise, return
    the smallest eigenvalue exceeding the tolerance.
"""
function smallest_nonzero_eig(H::Hermitian{T}, r::Int; tol=sqrt(eps(Float64))) where {T <: Complex}
    λ = eigvals(H)
    return λ[end - r + 1] > tol ? λ[end - r + 1] : first(filter(x -> x>tol, λ))
end

function smallest_nonzero_eig(H::Symmetric{T}, r::Int; tol=sqrt(eps(Float64))) where {T <: Real}
    λ = eigvals(H)
    return λ[end - r + 1] > tol ? λ[end - r + 1] : first(filter(x -> x>tol, λ))
end

function _check_povms(M::AbstractArray{Complex{T},4}) where {T<:Real}
    d, d2, o, m = size(M)
    d == d2 || throw(DimensionMismatch("POVM matrices must be square"))
    all(>(0), (d, o, m)) || throw(ArgumentError("POVM dimensions must be positive"))
    all(isfinite, M) || throw(ArgumentError("POVM entries must be finite"))
    tol = 100 * eps(T) * d * o
    for x in 1:m
        total = zeros(Complex{T}, d, d)
        for a in 1:o
            E = @view M[:, :, a, x]
            isapprox(E, E'; atol=tol, rtol=tol) || throw(ArgumentError("POVM effects must be Hermitian"))
            eigmin(Hermitian(E)) >= -tol || throw(ArgumentError("POVM effects must be positive semidefinite"))
            total .+= E
        end
        isapprox(total, Matrix{Complex{T}}(I, d, d); atol=tol, rtol=tol) ||
            throw(ArgumentError("POVM effects must sum to the identity for each setting"))
    end
    return nothing
end

function _check_oracle_call(lmo, C, maxiter, restarts, tol, exact_threshold)
    size(C) == _behavior_size(lmo) || throw(DimensionMismatch("C must have size (oa,ob,mx,my)"))
    all(isfinite, C) || throw(ArgumentError("C must be finite"))
    maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
    restarts >= 0 || throw(ArgumentError("restarts must be nonnegative"))
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive"))
    exact_threshold >= 0 || throw(ArgumentError("exact_threshold must be nonnegative"))
    return nothing
end

_random_isometry(rng, ::Type{T}, d, k) where {T} = Matrix(qr(randn(rng, Complex{T}, d, k)).Q)

function _random_povm(rng, ::Type{T}, d, o) where {T}
    Q = _random_isometry(rng, T, d * o, d)
    return [begin
        block = @view Q[(a-1)*d+1:a*d, :]
        block' * block
    end for a in 1:o]
end

# Reuse fixed SDP constraints, replacing only the linear objective.
function _solve_effects!(effects, model, variables, coefficients)
    d, _, o, m = size(effects)
    objective = @expression(model, sum(
        coefficients[i, j, a, x] * variables[a, x][j, i]
        for i in 1:d, j in 1:d, a in 1:o, x in 1:m
    ))
    set_objective_function(model, real(objective))
    optimize!(model)
    is_solved_and_feasible(model) || error("SDP failed with status $(termination_status(model))")
    for x in 1:m, a in 1:o
        effects[:, :, a, x] .= value.(variables[a, x])
    end
    all(isfinite, effects) || error("SDP returned non-finite effects")
    return effects
end
