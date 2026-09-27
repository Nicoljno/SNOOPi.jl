@testset "Multipartite oracle and tensor ordering" begin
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
