# Enumerate a small local polytope independently of the radius implementation.
function local_vertices(oa, ob, mx, my)
    vertices = Vector{Float64}[]
    for a in Iterators.product(ntuple(_ -> 1:oa, mx)...),
        b in Iterators.product(ntuple(_ -> 1:ob, my)...)
        v = zeros(oa,ob,mx,my)
        for x in 1:mx, y in 1:my
            v[a[x],b[y],x,y] = 1
        end
        push!(vertices,vec(v))
    end
    return reduce(hcat,vertices)
end

@testset "Bell local ball" begin
    rng = MersenneTwister(70)
    for (oa,ob,mx,my) in ((2,2,1,1), (2,2,2,2), (2,3,2,1), (1,3,2,2), (2,1,3,2))
        lmo = SJ.BellLMO{Float64}(mx,my,oa,ob,1)
        radius = SJ.separable_ball_radius(lmo)
        V = local_vertices(oa,ob,mx,my)
        center = fill(1/(oa*ob),size(V,1))
        U = V .- center
        G = U*U'/size(V,2)
        Ginv = pinv(G; rtol=1e-10)
        dual_vertices = Ginv*U
        @test radius ≈ inv(maximum(norm.(eachcol(dual_vertices)))) atol=1e-12
        @test SJ.separable_ball_radius(SJ.BellLMO{Float64}(mx,my,oa,ob,2)) == radius
        # Boundary points in random affine directions have explicit local decompositions.
        for _ in 1:5
            delta = U*randn(rng,size(V,2))
            delta .*= radius/norm(delta)
            weights = (1 .+ dual_vertices'*delta)/size(V,2)
            @test minimum(weights) >= -1e-12
            @test sum(weights) ≈ 1
            @test V*weights ≈ center+delta atol=1e-12
        end
    end
    @test SJ.separable_ball_radius(SJ.BellLMO{Float64}(1,1,2,3,1)) ≈ 1/sqrt(30)
    @test_throws ArgumentError SJ.separable_ball_radius(SJ.BellLMO{Float64}(2,3,1,1,1))
end

@testset "Membership certification" begin
    oracle = BoxLMO()
    centered = set_certification(oracle,[0.5],[0.5];radius=0.5,ϵ_0=1e18)
    @test centered.res.x == [0.5]
    @test only(centered.r) == 0
    # A deliberately small valid ball forces failed attempts and active-set reuse.
    result = set_certification(oracle,[0.8],[0.5]; radius=0.05,ϵ_0=4.0)
    @test result.sep
    @test length(result.r) > 1
    @test first(result.r) > 0.05
    @test last(result.r) <= 0.05
    epsilon = last(result.ϵ)
    target = [0.8] + epsilon*([0.8]-[0.5])
    ball_point = [0.5] + (target-result.res.x)/epsilon
    @test norm(ball_point-[0.5]) <= 0.05
    @test (result.res.x+epsilon*ball_point)/(1+epsilon) ≈ [0.8]
    @test sum(result.res.active_set.weights) ≈ 1
    @test minimum(result.res.active_set.weights) >= 0
    outside = set_certification(oracle,[1.2],[0.5]; radius=0.5,ϵ_0=1.0,ϵ_1=0.25,certify_test=3)
    @test !outside.sep
    @test outside.ϵ == [1,0.625,0.4375]
    timed = set_certification(oracle,[1.2],[0.5]; radius=0.5,timeout=0.0)
    @test !timed.sep
    @test timed.res.status == FrankWolfe.STATUS_TIMEOUT
    @test length(timed.r) == 1
    @test_throws ArgumentError set_certification(oracle,[0.8],[0.5];radius=NaN)
    @test_throws ArgumentError set_certification(oracle,[0.8],[0.5];radius=0.5,certify_test=0)
    @test_throws ArgumentError set_certification(oracle,[0.8],[0.5];radius=0.5,ϵ_1=1000)
    @test_throws ArgumentError set_certification(oracle,[NaN],[0.5];radius=0.5)
    @test_throws DimensionMismatch set_certification(oracle,[0.8],[0.5,0.5];radius=0.5)
    @test_throws ArgumentError set_certification(oracle,Float32[0.8],Float32[0.5];radius=0.5,ϵ_0=1e100)

    bell = SJ.BellLMO{Float64}(2,2,2,2,1)
    center = fill(0.25,2,2,2,2)
    vertex = zeros(2,2,2,2); vertex[1,1,:,:] .= 1
    p = 0.8center + 0.2vertex
    options = (;restarts=1,maxiter=3,rng=MersenneTwister(71))
    cert = set_certification(bell,p,center;ϵ_0=1.0,certify_test=5,lmo_options=options)
    @test cert.sep
    @test last(cert.r) <= SJ.separable_ball_radius(bell)
    epsilon = last(cert.ϵ)
    ball_point = center + (p+epsilon*(p-center)-cert.res.x)/epsilon
    check_behavior(ball_point;atol=2e-6)
    @test (cert.res.x+epsilon*ball_point)/(1+epsilon) ≈ p
    # A PR box violates CHSH and cannot be certified in the local model.
    pr = [Float64(xor(a-1,b-1) == (x-1)*(y-1))/2
          for a in 1:2,b in 1:2,x in 1:2,y in 1:2]
    rejected = set_certification(bell,pr,center;ϵ_0=1.0,certify_test=3,
        lmo_options=options,max_iteration=100)
    @test !rejected.sep
    @test length(rejected.r) == 3
    @test all(>(SJ.separable_ball_radius(bell)),rejected.r)
    @test_throws ArgumentError set_certification(bell,p,p)
    @test_throws ArgumentError set_certification(bell,p .+ 0.01,center)
    for party in 1:2
        signaling = copy(center)
        if party == 1
            signaling[1,1,1,1] += 0.01; signaling[2,1,1,1] -= 0.01
        else
            signaling[1,1,1,1] += 0.01; signaling[1,2,1,1] -= 0.01
        end
        @test_throws ArgumentError set_certification(bell,signaling,center)
    end
    @test_throws DimensionMismatch set_certification(bell,zeros(2,2,1,1),zeros(2,2,1,1))

    # Noncentral trusted-measurement certification exercises the other default ball.
    Z = pauli_povms()[:,:,:,[3]]
    trusted = SJ.SchmidtNumberLMO(Z,Z)
    p = reshape([0.4,0.1,0.1,0.4],2,2,1,1)
    cert = set_certification(trusted,p,fill(0.25,size(p));ϵ_0=1.0,
        lmo_options=(;restarts=1,maxiter=3,rng=MersenneTwister(72)))
    @test cert.sep
    @test last(cert.r) <= SJ.separable_ball_radius(trusted)
end
