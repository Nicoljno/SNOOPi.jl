@testset "Bell oracle                                   " begin
    # Negative CHSH functional: minimum is -2 for local behaviors, -2sqrt(2) for qubits.
    C = [-Float64((-1)^(a+b+(x-1)*(y-1))) for a in 1:2, b in 1:2, x in 1:2, y in 1:2]
    local_lmo = SJ.BellLMO{Float64}(2,2,2,2,1)
    local_p = compute_extreme_point(local_lmo,C; maxiter=3, restarts=1, rng=MersenneTwister(40))
    check_behavior(local_p; atol=2e-6)
    @test dot(C,local_p) ≈ -2 atol=2e-6

    # Start from an explicit optimal qubit assemblage to test SDP constraints and sign conventions.
    lmo = SJ.BellLMO{Float64}(2,2,2,2,2)
    X, Z = ComplexF64[0 1;1 0], ComplexF64[1 0;0 -1]
    for y in 1:2, b in 1:2
        observable = (Z + (-1)^(y-1)*X)/sqrt(2)
        lmo.σ[:,:,b,y] = (I + (-1)^(b-1)*observable)/4
    end
    p = compute_extreme_point(lmo,C; maxiter=3, restarts=0, rng=MersenneTwister(41))
    check_behavior(p; atol=2e-6)
    @test dot(C,p) ≈ -2sqrt(2) atol=2e-6
    rho = sum(lmo.σ[:,:,:,1];dims=3)[:,:,1]
    @test real(tr(rho)) ≈ 1 atol=2e-6
    @test sum(lmo.σ[:,:,:,2];dims=3)[:,:,1] ≈ rho atol=2e-6
    for x in 1:2, a in 1:2
        @test eigmin(Hermitian(lmo.τ[:,:,a,x])) >= -2e-6
        @test eigmin(Hermitian(lmo.σ[:,:,a,x])) >= -2e-6
    end
    expected = [real(tr(lmo.τ[:,:,a,x]*lmo.σ[:,:,b,y])) for a in 1:2, b in 1:2, x in 1:2, y in 1:2]
    @test p ≈ expected atol=1e-10
    for attempt in 1:2
        oracle = SJ.BellLMO{Float64}(2,2,2,2,2)
        candidate = compute_extreme_point(oracle,C; maxiter=2, restarts=0, rng=MersenneTwister(42))
        check_behavior(candidate; atol=2e-6)
        @test dot(C,candidate) >= -2sqrt(2)-2e-6
    end
    @test_throws ArgumentError compute_extreme_point(lmo,C; restarts=-1)
    @test_throws ArgumentError SJ.BellLMO{Float64}(0,2,2,2,1)
    @test :BellLMO ∉ names(SJ)
end
