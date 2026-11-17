@testset "Schmidt-number oracle                         " begin
    A = pauli_povms()
    # Unequal dimensions and a complex basis on Bob's side.
    rng = MersenneTwister(11)
    B = zeros(ComplexF64,3,3,3,2)
    for y in 1:2
        U = Matrix(qr(randn(rng,ComplexF64,3,3)).Q)
        for b in 1:3
            B[:,:,b,y] = U[:,b] * U[:,b]'
        end
    end
    C = randn(rng,2,3,3,2)
    H = sum(C[a,b,x,y] * kron(A[:,:,a,x],B[:,:,b,y])
            for a in 1:2, b in 1:3, x in 1:3, y in 1:2)
    for k in 1:2
        lmo = SJ.SchmidtNumberLMO(A,B,k)
        p = compute_extreme_point(lmo,C; rng=MersenneTwister(12), restarts=1)
        M = lmo.L*lmo.R'
        @test norm(M) ≈ 1
        @test rank(M; atol=1e-9) <= k
        @test p ≈ born_behavior(M,A,B) atol=1e-12
        check_behavior(p)
        @test dot(C,p) >= eigmin(Hermitian(H))-1e-10
        if k == 2
            @test dot(C,p) ≈ eigmin(Hermitian(H)) atol=1e-10
        end
        other = SJ.SchmidtNumberLMO(A,B,k)
        @test p ≈ compute_extreme_point(other,C; rng=MersenneTwister(12), restarts=1)
        @test_throws ArgumentError compute_extreme_point(lmo,C; maxiter=0)
        @test_throws ArgumentError compute_extreme_point(lmo,C; restarts=-1)
        @test_throws DimensionMismatch compute_extreme_point(lmo,zeros(2,2,2,2))
    end
    # Dense and matrix-free half steps must solve the same Hermitian map.
    right = zeros(ComplexF64,2,2,2,3)
    for a in 1:2, x in 1:3
        R = randn(rng,ComplexF64,2,2)
        right[:,:,a,x] = R+R'
    end
    X, value = SJ._half_step(A,right)
    Y, iterative = SJ._half_step(A,right; exact_threshold=0, rng, tol=1e-11)
    Hmap = sum(kron(transpose(right[:,:,a,x]), A[:,:,a,x]) for a in 1:2, x in 1:3)
    @test value ≈ eigmin(Hermitian(Hmap))
    @test iterative ≈ value atol=1e-9
    @test norm(Hmap*vec(Y)-iterative*vec(Y)) < 1e-8
    # An exact excited eigenvector used to terminate Krylov at the wrong eigenvalue.
    diagonal = reshape(ComplexF64[0 0; 0 1],2,2,1,1)
    excited = reshape(ComplexF64[0,1],2,1)
    ground, energy = SJ._half_step(diagonal,ones(ComplexF64,1,1,1,1);
        initial_factor=excited, exact_threshold=0, rng=MersenneTwister(7))
    @test abs(energy) < 1e-12
    @test abs(ground[1]) ≈ 1
    @test_throws DimensionMismatch SJ._half_step(A,zeros(ComplexF64,2,2,1,3))
    @test_throws ArgumentError SJ.SchmidtNumberLMO(A,A,3)
    bad = copy(A); bad[1,1,1,1] = -1
    @test_throws ArgumentError SJ.SchmidtNumberLMO(bad,A)
    @test :SchmidtNumberLMO ∉ names(SJ)

    # A diagonal measurement maps the separable state ball into the probability simplex.
    Z = A[:,:,:,[3]]
    lmo = SJ.SchmidtNumberLMO(Z,Z)
    center = fill(0.25,2,2,1,1)
    @test SJ.separable_ball_radius(lmo) ≈ 1/sqrt(12)
    cert = set_certification(lmo,center,center; certify_test=1, ϵ_0=1.0)
    @test cert.sep
    @test cert.res.primal < 1e-20
    @test_throws ArgumentError set_certification(lmo,center,center .+ 0.01)
    @test_throws ArgumentError set_certification(lmo,center .+ 0.01,center)
    # Repeated settings have additional affine constraints, not an ambient-space ball.
    repeated = repeat(Z,1,1,1,2)
    lmo2 = SJ.SchmidtNumberLMO(repeated,Z)
    center2 = fill(0.25,2,2,2,1)
    inconsistent = copy(center2)
    inconsistent[1,1,1,1] += 0.01
    inconsistent[2,1,1,1] -= 0.01
    @test_throws ArgumentError set_certification(lmo2,inconsistent,center2)
end
