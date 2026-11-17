@testset "Multipartite oracle and tensor ordering       " begin
    sizes = (2,3,2,2,1,3)
    C = reshape(collect(1.0:prod(sizes)),sizes)
    partitions = SJ._partitions(1:3,2)
    @test length(partitions) == 3
    for partition in partitions
        grouped = SJ.group_dims(C,partition)
        @test SJ.ungroup_dims(grouped,partition,sizes) == C
        for I in CartesianIndices(C)
            a,b = partition
            indices = Tuple(I)
            ga = SJ.flatten_last(indices[a],sizes[a])
            gb = SJ.flatten_last(indices[b],sizes[b])
            gx = SJ.flatten_last(indices[3 .+ a],sizes[3 .+ a])
            gy = SJ.flatten_last(indices[3 .+ b],sizes[3 .+ b])
            @test grouped[ga,gb,gx,gy] == C[I]
        end
    end
    A = pauli_povms()
    B = zeros(ComplexF64,3,3,3,1)
    for b in 1:3
        B[b,b,b,1] = 1
    end
    Ms = [A[:,:,:,[1,2]],B,A]
    rng = MersenneTwister(50)
    C = randn(rng,sizes)
    lmo = SJ.MultipartiteLMO((2,3,2),Ms,3)
    @test sort(getfield.(lmo.lmos,:k)) == [2,2,3]
    p = compute_extreme_point(lmo,C; restarts=0, maxiter=3, rng)
    @test size(p) == sizes
    @test minimum(p) >= -1e-10
    @test dropdims(sum(p;dims=(1,2,3));dims=(1,2,3)) ≈ ones(2,1,3)
    H = sum(C[a,b,c,x,y,z] * kron(Ms[1][:,:,a,x],Ms[2][:,:,b,y],Ms[3][:,:,c,z])
            for a in 1:2, b in 1:3, c in 1:2, x in 1:2, y in 1:1, z in 1:3)
    @test dot(C,p) ≈ eigmin(Hermitian(H)) atol=1e-9
    # At rank one, compare the union oracle to the best separately optimized cut.
    oracle = SJ.MultipartiteLMO((2,3,2),Ms,1)
    atom = compute_extreme_point(oracle,C; restarts=0, maxiter=3, rng=MersenneTwister(51))
    reference = SJ.MultipartiteLMO((2,3,2),Ms,1)
    reference_rng = MersenneTwister(51)
    values = [begin
        grouped = SJ.group_dims(C,part)
        dot(grouped,compute_extreme_point(cut,grouped; restarts=0, maxiter=3, rng=reference_rng))
    end for (cut,part) in zip(reference.lmos,reference.partitions)]
    @test dot(C,atom) ≈ minimum(values)
    result = project_behavior(oracle,atom; initial=atom, lmo_options=(; restarts=0,maxiter=2))
    @test result.primal < 1e-20
    @test_throws ArgumentError SJ.MultipartiteLMO((2,3,2),Ms,1;groups=3)
    @test_throws DimensionMismatch SJ.MultipartiteLMO((2,2,2),Ms,1)
    @test_throws DimensionMismatch compute_extreme_point(oracle,zeros(2,2,2,1,1,1))
    @test :MultipartiteLMO ∉ names(SJ)
end

@testset "Multipartite steering, Bell, and explicit cuts" begin
    A = pauli_povms()[:,:,:,[3]]
    B = zeros(ComplexF64,3,3,3,1)
    for b in 1:3
        B[b,b,b,1] = 1
    end
    Ms = [A,B,A]
    outcomes, settings = (2,3,2), (1,1,1)
    sizes = (outcomes..., settings...)
    C = randn(MersenneTwister(60), sizes)
    factories = (
        () -> SJ.MultipartiteLMO((2,3,2),Ms,1; scenario=:steering),
        () -> SJ.MultipartiteLMO(outcomes,settings,1),
    )
    for factory in factories
        oracle = factory()
        reference = factory()
        atom = compute_extreme_point(oracle,C; restarts=0,maxiter=3,rng=MersenneTwister(61))
        rng = MersenneTwister(61)
        values = [begin
            grouped = SJ.group_dims(C,part)
            dot(grouped,compute_extreme_point(cut,grouped; restarts=0,maxiter=3,rng))
        end for (cut,part) in zip(reference.lmos,reference.partitions)]
        @test size(atom) == sizes
        @test minimum(atom) >= -2e-6
        @test sum(atom) ≈ 1 atol=2e-6
        @test dot(C,atom) ≈ minimum(values) atol=2e-6
        # With one computational-basis setting the full probability simplex is feasible.
        @test dot(C,atom) ≈ minimum(C) atol=2e-6
        result = project_behavior(oracle,atom; initial=atom,
            lmo_options=(;restarts=0,maxiter=2))
        @test result.primal < 1e-20
    end
    steering = SJ.MultipartiteLMO((2,3,2),Ms,9; scenario=:steering)
    @test length(steering.lmos) == 6
    @test all(lmo isa SJ.SteeringLMO for lmo in steering.lmos)
    for (cut,part) in zip(steering.lmos,steering.partitions)
        @test cut.k == prod(steering.dims[part[2]])
        @test reverse(part) in steering.partitions
    end
    bell = SJ.MultipartiteLMO(outcomes,(2,1,3),2)
    @test length(bell.lmos) == 3
    @test bell.dims === nothing
    @test all(lmo isa SJ.BellLMO && lmo.k == 2 for lmo in bell.lmos)

    # Unequal setting counts exercise both setting-axis grouping and reversed cuts.
    multi_settings = (2,1,3)
    multi_Ms = [repeat(A,1,1,1,2),B,pauli_povms()]
    multi_C = randn(MersenneTwister(63),outcomes...,multi_settings...)
    for factory in (
        () -> SJ.MultipartiteLMO((2,3,2),multi_Ms,1;scenario=:steering),
        () -> SJ.MultipartiteLMO(outcomes,multi_settings,1),
    )
        oracle, reference = factory(), factory()
        atom = compute_extreme_point(oracle,multi_C;
            restarts=0,maxiter=2,rng=MersenneTwister(64))
        rng = MersenneTwister(64)
        values = [begin
            grouped = SJ.group_dims(multi_C,part)
            dot(grouped,compute_extreme_point(cut,grouped;restarts=0,maxiter=2,rng))
        end for (cut,part) in zip(reference.lmos,reference.partitions)]
        @test dot(multi_C,atom) ≈ minimum(values) atol=2e-6
        @test size(atom) == size(multi_C)
        @test minimum(atom) >= -2e-6
        @test dropdims(sum(atom;dims=(1,2,3));dims=(1,2,3)) ≈ ones(multi_settings) atol=2e-6
    end

    # Combine different scenarios and reverse one cut; check grouping and selection.
    parts = [[[2,3],[1]], [[2],[1,3]], [[1,2],[3]]]
    trusted_A, trusted_B = SJ.kron_bipartition(Ms,parts[1],(6,2))
    trusted_right = SJ.kron_group(Ms,parts[2][2],4)
    cuts = FrankWolfe.LinearMinimizationOracle[
        SJ.SchmidtNumberLMO(trusted_A,trusted_B),
        SJ.SteeringLMO(trusted_right,3,1),
        SJ.BellLMO{Float64}(1,1,6,2,1),
    ]
    mixed = SJ.MultipartiteLMO(outcomes,settings,cuts,parts)
    p = compute_extreme_point(mixed,C; restarts=0,maxiter=3,rng=MersenneTwister(62))
    @test dot(C,p) ≈ minimum(C) atol=2e-6
    @test_throws ArgumentError SJ.MultipartiteLMO(outcomes,settings,cuts,parts[1:2])
    @test_throws ArgumentError SJ.MultipartiteLMO(outcomes,settings,cuts,
        [[[1,1],[3]],parts[2],parts[3]])
    @test_throws DimensionMismatch SJ.MultipartiteLMO(outcomes,settings,cuts,
        [[[1],[2,3]],parts[2],parts[3]])
    @test_throws ArgumentError SJ.MultipartiteLMO(outcomes,settings,1;groups=3)
    @test_throws ArgumentError SJ.MultipartiteLMO((2,0,2),settings,1)
    @test_throws ArgumentError SJ.MultipartiteLMO(outcomes,settings,0)
    @test_throws ArgumentError SJ.MultipartiteLMO((2,3,2),Ms,1;scenario=:unknown)
end
