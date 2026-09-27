"""
    SchmidtNumberLMO{T}(
        mx, my, oa, ob, da, db, k, A, B,
    )

Workspace for the matrix-free bounded-Schmidt-rank entanglement LMO.

mx::Int: Alice settings
my::Int: Bob settings
oa::Int: Alice outcomes
ob::Int: Bob outcomes
da::Int: Alice's local Hilbert-space dimension
db::Int: Bob's local Hilbert-space dimension
k::Int: maximum Schmidt rank
A::Array{Complex{T},4}: Alice's trusted POVMs
B::Array{Complex{T},4}: Bob's trusted POVMs
L::Array{Complex{T},2}: da×k left matrix in Schmidt decomposition
R::Array{Complex{T},2}: db×k right matrix in Schmidt decomposition
TL::Array{Complex{T},2}: k×k buffer for re-gaugeing L and R
SA::Array{Complex{T},4}: k×k×oa×mx buffer for Sₐ = Σ_{b,y} C[a,b,x,y] * (R' * B[:,:,b,y]ᵀ * R)
SB::Array{Complex{T},4}: k×k×ob×my buffer for S_b = Σ_{a,x} C[a,b,x,y] * (L' * A[:,:,a,x] * L)
"""
struct SchmidtNumberLMO{T<:Real} <: FrankWolfe.LinearMinimizationOracle
    mx::Int      # Alice settings
    my::Int      # Bob settings
    oa::Int      # Alice outcomes
    ob::Int      # Bob outcomes
    da::Int       # local Hilbert-space dimension
    db::Int       # local Hilbert-space dimension
    k::Int       # maximum Schmidt rank

    A::Array{Complex{T},4}  # A[:, :, a, x] is da×da
    B::Array{Complex{T},4}  # B[:, :, b, y] is db×db

    L::Array{Complex{T},2}  # da×k left matrix in Schmidt decomposition
    R::Array{Complex{T},2}  # db×k right matrix in Schmidt decomposition
    TL::Array{Complex{T},2}  # k×k Gauge matrix

    SA::Array{Complex{T},4}  # k×k×oa×mx buffer for Sₐ = Σ_{b,y} C[a,b,x,y] * (R' * B[:,:,b,y]ᵀ * R)
    SB::Array{Complex{T},4}  # k×k×ob×my buffer for S_b = Σ_{a,x} C[a,b,x,y] * (L' * A[:,:,a,x] * L)

end

function SchmidtNumberLMO{T}(
    mx::Int, my::Int,
    oa::Int, ob::Int,
    da::Int, db::Int,
    k::Int,
    A::Array{Complex{T},4},
    B::Array{Complex{T},4},
) where {T<:Real}
    1 <= k <= da || throw(ArgumentError("k must satisfy 1 ≤ k ≤ da"))
    1 <= k <= db || throw(ArgumentError("k must satisfy 1 ≤ k ≤ db"))
    size(A) == (da, da, oa, mx) || throw(DimensionMismatch("A must have size (da,da,oa,mx)"))
    _check_povms(A)
    size(B) == (db, db, ob, my) || throw(DimensionMismatch("B must have size (db,db,ob,my)"))
    _check_povms(B)
    all(>(0), (mx, my, oa, ob)) || throw(ArgumentError("outcomes and settings must be positive"))

    L = zeros(Complex{T}, da, k)
    R = zeros(Complex{T}, db, k)
    TL = zeros(Complex{T}, k, k)

    SA = zeros(Complex{T}, k, k, oa, mx)
    SB = zeros(Complex{T}, k, k, ob, my)

    return SchmidtNumberLMO{T}(
        mx, my, oa, ob, da, db, k, A, B, L, R, TL, SA, SB
    )
end

struct MultipartiteLMO{N, T<:Real, L<:FrankWolfe.LinearMinimizationOracle} <: FrankWolfe.LinearMinimizationOracle
    dims::Union{Nothing,NTuple{N, Int}}
    lmos::Vector{L}
    partitions::Vector{Vector{Vector{Int}}}
    behavior_size::Tuple{Vararg{Int}}
end

"""
    MultipartiteLMO(
        dims, Ms, k; scenario=:entanglement, groups=2, optimizer=Ket.Hypatia.Optimizer
    )

Input:
- dims::NTuple{N, Int}: local Hilbert-space dimensions
- Ms::Vector{Array{Complex{T},4}}: trusted POVMs for each party
- k::Int: maximum Schmidt rank
- groups::Int: only bipartitions (`groups=2`) are supported

Returns an oracle over the union of Schmidt-rank-`k` atoms across all cuts.
For `scenario=:entanglement` all measurements are trusted and each cut caps
`k` by its smaller Hilbert-space dimension. At `k=1` this gives biseparable
behaviors. For `scenario=:steering`, both orientations of each cut are included:
only the second group's product POVMs are trusted, and `k` is capped by that
group's dimension. Measurements on the untrusted side supply only tensor sizes.
The steering model allows joint responses within the untrusted group.
Larger ranks do not describe GME alone. Use the explicit-cut constructor to
select particular trust orientations or combine different oracle types.
"""
function MultipartiteLMO(
    dims::NTuple{N, Int},
    Ms::Vector{Array{Complex{T},4}},
    k::Int;
    groups::Int = 2,
    scenario::Symbol = :entanglement,
    optimizer=Ket.Hypatia.Optimizer,
) where {N, T<:Real}

    N > 2 || throw(ArgumentError("Use SchmidtNumberLMO for bipartite systems"))
    groups == 2 || throw(ArgumentError("only bipartitions (groups=2) are supported"))
    scenario in (:entanglement, :steering) ||
        throw(ArgumentError("scenario must be :entanglement or :steering; use the outcomes/settings constructor for Bell"))
    length(Ms) == N || throw(DimensionMismatch("provide one POVM tensor per party"))
    all(>(0), dims) || throw(ArgumentError("local dimensions must be positive"))
    k >= 1 || throw(ArgumentError("k must be positive"))
    for q in 1:N
        size(Ms[q], 1) == size(Ms[q], 2) == dims[q] ||
            throw(DimensionMismatch("measurement dimensions must match dims"))
        _check_povms(Ms[q])
    end
    partitions = _partitions(1:N, groups)
    if scenario == :steering
        partitions = vcat(partitions, [reverse(part) for part in partitions])
    end
    lmos = map(partitions) do part
        da, db = [prod(dims[group]) for group in part]
        if scenario == :entanglement
            A, B = kron_bipartition(Ms, part, (da, db))
            SchmidtNumberLMO(A, B, min(k, da, db))
        else
            B = kron_group(Ms, part[2], db)
            oa = prod(size(Ms[q], 3) for q in part[1])
            mx = prod(size(Ms[q], 4) for q in part[1])
            SteeringLMO(B, oa, mx, min(k, db); optimizer)
        end
    end
    outcomes = Tuple(size(M, 3) for M in Ms)
    settings = Tuple(size(M, 4) for M in Ms)
    return MultipartiteLMO(outcomes, settings, lmos, partitions; dims, T)
end


struct SteeringLMO{T<:Real} <: FrankWolfe.LinearMinimizationOracle
    mx::Int      # Alice settings
    my::Int      # Bob settings
    oa::Int      # Alice outcomes
    ob::Int      # Bob outcomes
    db::Int      # Bob local Hilbert-space dimension
    k::Int       # maximum Schmidt rank

    τ::Array{Complex{T},4}  # τ[:, :, a, x] is k×k
    B::Array{Complex{T},4}  # B[:, :, b, y] is db×db

    R::Array{Complex{T},2}  # db×k right matrix in Schmidt decomposition

    SA::Array{Complex{T},4}  # k×k×oa×mx buffer for Sₐ = Σ_{b,y} C[a,b,x,y] * (R' * B[:,:,b,y]ᵀ * R)
    SB::Array{Complex{T},4}  # k×k×ob×my buffer for S_b = Σ_{a,x} C[a,b,x,y] * τ[:,:,a,x]

    model::JuMP.Model
    τ_variables::Matrix{Any}

end

"""
    SteeringLMO{T}(
        mx, my, oa, ob, db, k, B;
        optimizer=Ket.Hypatia.Optimizer
    )

Inputs:
- mx::Int: number of Alice's settings
- my::Int: number of Bob's settings
- oa::Int: number of Alice's outcomes
- ob::Int: number of Bob's outcomes
- db::Int: Bob's local Hilbert-space dimension
- k::Int: maximum Schmidt rank
- B::Array{Complex{T},4}: the B tensor
- optimizer::Any: the SDP optimizer to use, default is Ket.Hypatia.Optimizer

Returns a SteeringLMO{T} that can be used as a
linear minimization oracle for the Frank-Wolfe algorithm over
the set of behaviors with bounded Schmidt rank k.
"""
function SteeringLMO{T}(
    mx::Int, my::Int,
    oa::Int, ob::Int,
    db::Int,
    k::Int,
    B::Array{Complex{T},4};
    optimizer::Any=Ket.Hypatia.Optimizer,
) where {T<:Real}
    1 <= k <= db || throw(ArgumentError("k must satisfy 1 ≤ k ≤ db"))
    size(B) == (db, db, ob, my) || throw(DimensionMismatch("B must have size (db,db,ob,my)"))
    _check_povms(B)
    all(>(0), (mx, my, oa, ob)) || throw(ArgumentError("outcomes and settings must be positive"))

    τ = zeros(Complex{T}, k, k, oa, mx)
    R = zeros(Complex{T}, db, k)

    SA = zeros(Complex{T}, k, k, oa, mx)
    SB = zeros(Complex{T}, k, k, ob, my)

    model = Model(optimizer)
    set_silent(model)

    τ_variables = Matrix{Any}(undef, oa, mx)
    for x in 1:mx, a in 1:oa
        τ_variables[a, x] = @variable(
            model,
            [1:k, 1:k] in HermitianPSDCone(),
        )
    end

    identity_k = Matrix{Complex{T}}(I, k, k)
    for x in 1:mx
        @constraint(
            model,
            sum(τ_variables[a, x] for a in 1:oa) .== identity_k,
        )
    end
    @objective(model, Min, zero(T))

    return SteeringLMO{T}(
        mx, my, oa, ob, db, k, τ, B, R, SA, SB, model, τ_variables
    )
end


struct BellLMO{T<:Real} <: FrankWolfe.LinearMinimizationOracle
    mx::Int      # Alice settings
    my::Int      # Bob settings
    oa::Int      # Alice outcomes
    ob::Int      # Bob outcomes
    k::Int       # maximum Schmidt rank

    τ::Array{Complex{T},4}  # τ[:, :, a, x] is k×k
    σ::Array{Complex{T},4}  # σ[:, :, b, y] is k×k

    SA::Array{Complex{T},4}  # k×k×oa×mx buffer for Sₐ = Σ_{b,y} C[a,b,x,y] * σ[:,:,b,y]
    SB::Array{Complex{T},4}  # k×k×ob×my buffer for S_b = Σ_{a,x} C[a,b,x,y] * τ[:,:,a,x]

    A_model::JuMP.Model
    B_model::JuMP.Model
    τ_variables::Matrix{Any}
    σ_variables::Matrix{Any}

end

"""
    BellLMO{T}(
        mx, my, oa, ob, k;
        optimizer=Ket.Hypatia.Optimizer
    )

Inputs:
- mx::Int: number of Alice's settings
- my::Int: number of Bob's settings
- oa::Int: number of Alice's outcomes
- ob::Int: number of Bob's outcomes
- k::Int: maximum Schmidt rank
- optimizer::Any: the SDP optimizer to use, default is Ket.Hypatia.Optimizer

Returns a BellLMO{T} that can be used as a
linear minimization oracle for the Frank-Wolfe algorithm over
the set of Bell behaviors with bounded Schmidt rank k.
"""
function BellLMO{T}(
    mx::Int, my::Int,
    oa::Int, ob::Int,
    k::Int;
    optimizer::Any=Ket.Hypatia.Optimizer,
) where {T<:Real}
    k >= 1 || throw(ArgumentError("k must be positive"))
    all(>(0), (mx, my, oa, ob)) || throw(ArgumentError("outcomes and settings must be positive"))

    τ = zeros(Complex{T}, k, k, oa, mx)
    σ = zeros(Complex{T}, k, k, ob, my)

    SA = zeros(Complex{T}, k, k, oa, mx)
    SB = zeros(Complex{T}, k, k, ob, my)
    identity_k = Matrix{Complex{T}}(I, k, k)

    A_model = Model(optimizer)
    set_silent(A_model)

    τ_variables = Matrix{Any}(undef, oa, mx)
    for x in 1:mx, a in 1:oa
        τ_variables[a, x] = @variable(
            A_model,
            [1:k, 1:k] in HermitianPSDCone(),
        )
    end

    for x in 1:mx
        @constraint(
            A_model,
            sum(τ_variables[a, x] for a in 1:oa) .== identity_k,
        )
    end
    @objective(A_model, Min, zero(T))

    B_model = Model(optimizer)
    set_silent(B_model)

    σ_variables = Matrix{Any}(undef, ob, my)
    for y in 1:my, b in 1:ob
        σ_variables[b, y] = @variable(
            B_model,
            [1:k, 1:k] in HermitianPSDCone(),
        )
    end
    ρ_B = @variable(B_model, [1:k,1:k] in HermitianPSDCone())
    @constraint(B_model, tr(ρ_B) == 1)

    for y in 1:my
        @constraint(
            B_model,
            sum(σ_variables[b, y] for b in 1:ob) .== ρ_B,
        )
    end
    @objective(B_model, Min, zero(T))

    return BellLMO{T}(
        mx, my, oa, ob, k, τ, σ, SA, SB, A_model, B_model, τ_variables, σ_variables
    )
end

# Infer dimensions from measurement tensors for the common public workflow.
SchmidtNumberLMO(A::Array{Complex{T},4}, B::Array{Complex{T},4}, k::Int=1) where {T<:Real} =
    SchmidtNumberLMO{T}(size(A, 4), size(B, 4), size(A, 3), size(B, 3), size(A, 1), size(B, 1), k, A, B)
SteeringLMO(B::Array{Complex{T},4}, oa::Int, mx::Int, k::Int=1; kwargs...) where {T<:Real} =
    SteeringLMO{T}(mx, size(B, 4), oa, size(B, 3), size(B, 1), k, B; kwargs...)

_behavior_size(lmo::Union{SchmidtNumberLMO,SteeringLMO,BellLMO}) = (lmo.oa, lmo.ob, lmo.mx, lmo.my)
_behavior_size(lmo::MultipartiteLMO) = lmo.behavior_size

"""
    MultipartiteLMO(outcomes, settings, lmos, partitions; T=Float64, dims=nothing)

Construct a union oracle from explicit, oriented bipartitions and one bipartite
oracle per cut. `outcomes` and `settings` are tuples in party order. Each
partition is `[alice_group, bob_group]`, covering every party exactly once;
its oracle must have the corresponding grouped behavior size. Oracle types
may differ across cuts. The returned atoms have axes `(outcomes..., settings...)`.
`T` must match the cut oracles' behavior precision; `dims` is optional metadata.
The caller defines the trust model through the chosen cuts and oracles.
"""
function MultipartiteLMO(
    outcomes::NTuple{N,Int}, settings::NTuple{N,Int},
    lmos::AbstractVector{L}, partitions;
    T::Type{<:AbstractFloat}=Float64, dims=nothing,
) where {N,L<:FrankWolfe.LinearMinimizationOracle}
    N > 2 || throw(ArgumentError("use a bipartite oracle for two parties"))
    all(>(0), outcomes) && all(>(0), settings) ||
        throw(ArgumentError("outcomes and settings must be positive"))
    !isempty(lmos) && length(lmos) == length(partitions) ||
        throw(ArgumentError("provide one oracle per cut and at least one cut"))
    dims === nothing || (dims isa NTuple{N,Int} && all(>(0), dims)) ||
        throw(ArgumentError("dims must contain one positive dimension per party"))
    cuts = Vector{Vector{Int}}[]
    for (oracle, part) in zip(lmos, partitions)
        length(part) == 2 && all(!isempty, part) &&
            sort(vcat(part...)) == collect(1:N) ||
            throw(ArgumentError("each cut must partition all parties into two nonempty groups"))
        a, b = part
        expected = (prod(outcomes[q] for q in a), prod(outcomes[q] for q in b),
                    prod(settings[q] for q in a), prod(settings[q] for q in b))
        _behavior_size(oracle) == expected ||
            throw(DimensionMismatch("cut oracle does not match its grouped outcomes/settings"))
        push!(cuts, [collect(a), collect(b)])
    end
    return MultipartiteLMO{N,T,L}(dims, collect(lmos), cuts, (outcomes..., settings...))
end

"""
    MultipartiteLMO(outcomes, settings, k; T=Float64, groups=2,
                   optimizer=Ket.Hypatia.Optimizer)

Bell union oracle over all bipartitions, using a `BellLMO` of rank `k` for each
cut. No trusted measurements or local dimensions are required. Each group is
treated as a joint party: responses may signal between members of that group.
At `k=1` this is the convex hull of products of arbitrary group responses
(the Svetlichny-local model), not the fully local or nonsignaling-within-groups
model. At higher rank it is a grouped bounded-Schmidt-rank relaxation.
"""
function MultipartiteLMO(
    outcomes::NTuple{N,Int}, settings::NTuple{N,Int}, k::Int;
    T::Type{<:AbstractFloat}=Float64, groups::Int=2,
    optimizer=Ket.Hypatia.Optimizer,
) where {N}
    N > 2 || throw(ArgumentError("use BellLMO for two parties"))
    groups == 2 || throw(ArgumentError("only bipartitions (groups=2) are supported"))
    all(>(0), outcomes) && all(>(0), settings) ||
        throw(ArgumentError("outcomes and settings must be positive"))
    k >= 1 || throw(ArgumentError("k must be positive"))
    partitions = _partitions(1:N, 2)
    lmos = map(partitions) do part
        a, b = part
        BellLMO{T}(prod(settings[q] for q in a), prod(settings[q] for q in b),
                   prod(outcomes[q] for q in a), prod(outcomes[q] for q in b), k; optimizer)
    end
    return MultipartiteLMO(outcomes, settings, lmos, partitions; T)
end
