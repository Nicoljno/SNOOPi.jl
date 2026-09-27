function fw_quadratic_f_and_grad(P::AbstractArray{T,2}) where {T<:Real}
    normp2 = 0.5 * dot(P, P)
    f = let P=P, normp2=normp2
        X -> 0.5 * dot(X, X) - dot(P, X) + normp2
    end
    grad! = let P=P
        (storage, X) -> begin
            @inbounds for i in eachindex(X)
                storage[i] = X[i] - P[i]
            end
        end
    end
    return f, grad!
end

function fw_quadratic_f_and_grad(P::AbstractArray{T,3}) where {T<:Real}
    normp2 = 0.5 * dot(P, P)
    f = let P=P, normp2=normp2
        X -> 0.5 * dot(X, X) - dot(P, X) + normp2
    end
    grad! = let P=P
        (storage, X) -> begin
            @inbounds for i in eachindex(X)
                storage[i] = X[i] - P[i]
            end
        end
    end
    return f, grad!
end

function fw_quadratic_f_and_grad(P::AbstractArray{T,4}) where {T<:Real}
    normp2 = 0.5 * dot(P, P)
    f = let P=P, normp2=normp2
        X -> 0.5 * dot(X, X) - dot(P, X) + normp2
    end
    grad! = let P=P
        (storage, X) -> begin
            @inbounds for i in eachindex(X)
                storage[i] = X[i] - P[i]
            end
        end
    end
    return f, grad!
end
export fw_quadratic_f_and_grad

function fw_quadratic_f_and_grad(P::AbstractArray{T, N}) where {T<:Real, N}
    normp2 = 0.5 * dot(P, P)
    f = let P=P, normp2=normp2
        X -> 0.5 * dot(X, X) - dot(P, X) + normp2
    end
    grad! = let P=P
        (storage, X) -> begin
            @inbounds for i in eachindex(X)
                storage[i] = X[i] - P[i]
            end
        end
    end
    return f, grad!
end
export fw_quadratic_f_and_grad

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