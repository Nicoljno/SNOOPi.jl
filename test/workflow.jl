struct BoxLMO <: FrankWolfe.LinearMinimizationOracle end
FrankWolfe.compute_extreme_point(::BoxLMO, C; kwargs...) = Float64.(C .< 0)

@testset "Shared projection and post-processing         " begin
    for dims in ((3,), (2,3), (2,2,2), (2,2,1,2), (2,1,2,1,2,1))
        P = fill(1e8, dims)
        X = P .+ 1e-5
        f, grad! = fw_quadratic_f_and_grad(P)
        @test f(X) ≈ sum(abs2, X-P)/2
        storage = similar(P)
        grad!(storage, X)
        @test storage == X-P
        @test_throws DimensionMismatch grad!(zeros(1), X)
    end
    oracle = BoxLMO()
    calls = Ref(0)
    callback = (state, args...) -> (calls[] += 1; true)
    res = project_behavior(oracle, [2.0,-1.0]; callback)
    @test res.x ≈ [1,0]
    @test res.primal ≈ 1
    @test calls[] > 0
    res2 = project_behavior(oracle, [0.2,0.7]; active_set=res.active_set, gap_tol=1e-10, target_primal=1e-16)
    @test res2.x ≈ [0.2,0.7] atol=1e-7
    @test res2.active_set === res.active_set
    @test_throws ArgumentError project_behavior(oracle, [NaN])
    @test_throws DimensionMismatch project_behavior(oracle, [0.0]; initial=zeros(2))
    @test_throws ArgumentError SI._early_stop(gap_tol=-1)
    stop = SI._early_stop()
    @test stop((; primal=1.0, dual_gap=-0.1))
    @test !stop((; primal=0.0, dual_gap=1.0))
    @test !stop((; primal=1.0, dual_gap=0.0))
    @test !SI._early_stop(callback=(s,args...)->false)((; primal=1.0, dual_gap=1.0))

    v, W, result = visibility_threshold(oracle, [2.0], [0.0])
    @test v ≈ 0.5
    @test W[1] > 0
    @test result !== nothing
    @test first(visibility_threshold(oracle, [1.0], [0.0], 0.5)) ≈ v
    @test visibility_threshold(k -> oracle, [1,2], [2.0], [0.0]) == [(1,v),(2,v)]
    @test first(visibility_threshold(oracle, [0.5], [0.0])) == 1
    @test_throws ArgumentError visibility_threshold(oracle, [1.0], [0.0]; max_steps=0)

    inside = set_certification(oracle, [0.8], [0.5]; radius=0.5, ϵ_0=1.0)
    @test inside.sep
    @test inside.r[1] ≈ 0.1
    outside = set_certification(oracle, [1.2], [0.5]; radius=0.5, ϵ_0=1.0, certify_test=3)
    @test !outside.sep
    @test outside.res !== nothing
    @test outside.ϵ == [1,0.5,0.25]
    @test length(outside.r) == 3
    @test_throws ArgumentError set_certification(oracle, [0.8], [0.5])
    @test_throws ArgumentError set_certification(oracle, [0.8], [0.5]; radius=0)
    @test_throws ArgumentError set_certification(oracle, [0.8], [0.5]; radius=0.5, ϵ_0=0)
end
