@testset "Steering oracle                               " begin
    B = pauli_povms()[:,:,:,[2,3]]
    C = randn(MersenneTwister(30),2,2,2,2)
    for k in 1:2
        lmo = SJ.SteeringLMO(B,2,2,k)
        p = compute_extreme_point(lmo,C; maxiter=3, restarts=1, rng=MersenneTwister(31))
        check_behavior(p; atol=2e-6)
        @test norm(lmo.R) ≈ 1
        for x in 1:2
            @test sum(lmo.τ[:,:,:,x];dims=3)[:,:,1] ≈ Matrix{ComplexF64}(I,k,k) atol=2e-6
            for a in 1:2
                @test eigmin(Hermitian(lmo.τ[:,:,a,x])) >= -2e-6
            end
        end
        # Reconstruct from the stored best iterate, not temporary last-pass variables.
        expected = [real(tr(lmo.τ[:,:,a,x] * lmo.R' * transpose(B[:,:,b,y]) * lmo.R))
                    for a in 1:2, b in 1:2, x in 1:2, y in 1:2]
        @test p ≈ expected atol=1e-10
        other = SJ.SteeringLMO(B,2,2,k)
        @test p ≈ compute_extreme_point(other,C; maxiter=3, restarts=1, rng=MersenneTwister(31)) atol=2e-6
    end
    # Alice-independent objective reduces to Bob's minimum eigenvalue exactly.
    Csimple = zeros(2,2,2,2)
    Csimple[:,1,1,1] .= 1
    lmo = SJ.SteeringLMO(B,2,2)
    p = compute_extreme_point(lmo,Csimple; maxiter=2, restarts=0, rng=MersenneTwister(32))
    @test dot(Csimple,p) ≈ 0 atol=2e-6
    res = project_behavior(lmo,p; lmo_options=(; maxiter=2, restarts=0, rng=MersenneTwister(33)), max_iteration=100)
    @test res.primal < 1e-6
    @test_throws ArgumentError compute_extreme_point(lmo,Csimple; maxiter=0)
    @test_throws ArgumentError SJ.SteeringLMO(B,0,2)
    @test_throws ArgumentError SJ.SteeringLMO(B,2,2,3)
    @test :SteeringLMO ∉ names(SJ)
end
