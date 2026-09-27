# Fixed complex measurements: imaginary entries catch transpose/conjugation errors.
function pauli_povms()
    matrices = ([0 1; 1 0], [0 -im; im 0], [1 0; 0 -1])
    M = zeros(ComplexF64, 2, 2, 2, 3)
    for x in 1:3, a in 1:2
        M[:,:,a,x] = (I + (-1)^(a-1) * matrices[x]) / 2
    end
    return M
end

function check_behavior(p; atol=1e-7)
    @test all(isfinite, p)
    @test minimum(p) >= -atol
    @test dropdims(sum(p; dims=(1,2)); dims=(1,2)) ≈ ones(size(p,3), size(p,4)) atol=atol
    for x in axes(p,3), y in axes(p,4)
        @test vec(sum(p[:,:,x,y]; dims=2)) ≈ vec(sum(p[:,:,x,1]; dims=2)) atol=atol
        @test vec(sum(p[:,:,x,y]; dims=1)) ≈ vec(sum(p[:,:,1,y]; dims=1)) atol=atol
    end
end

# Independent explicit Born rule in the usual tensor-product basis.
function born_behavior(M, A, B)
    psi = vec(transpose(M))
    return [real(dot(psi, kron(A[:,:,a,x], B[:,:,b,y]) * psi))
            for a in axes(A,3), b in axes(B,3), x in axes(A,4), y in axes(B,4)]
end
