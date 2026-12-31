using Test, TestExtras
using TensorKit
using TensorKit: type_repr
using TensorOperations


spacelist = default_spacelist(fast_tests)

for V in spacelist
    I = sectortype(first(V))
    Istr = type_repr(I)
    symmetricbraiding = BraidingStyle(I) isa SymmetricBraiding
    println("---------------------------------------")
    println("Tensor contractions with symmetry: $Istr")
    println("---------------------------------------")
    @timedtestset "Tensor contractions with symmetry: $Istr" verbose = true begin
        V1, V2, V3, V4, V5 = V
        @timedtestset "Full trace: test self-consistency" begin
            if symmetricbraiding
                t = rand(ComplexF64, V1 ⊗ V2' ⊗ V2 ⊗ V1')
                t2 = permute(t, ((1, 2), (4, 3)))
                s = @constinferred tr(t2)
                @test conj(s) ≈ tr(t2')
                if !isdual(V1)
                    t2 = twist!(t2, 1)
                end
                if isdual(V2)
                    t2 = twist!(t2, 2)
                end
                ss = tr(t2)
                @tensor s2 = t[a, b, b, a]
                @tensor t3[a, b] := t[a, c, c, b]
                @tensor s3 = t3[a, a]
                @test ss ≈ s2
                @test ss ≈ s3
            end
            t = rand(ComplexF64, V1 ⊗ V2 ← V1 ⊗ V2) # avoid permutes
            ss = @constinferred tr(t)
            @test conj(ss) ≈ tr(t')
            @planar s2 = t[a b; a b]
            @planar t3[a; b] := t[a c; b c]
            @planar s3 = t3[a; a]

            @test ss ≈ s2
            @test ss ≈ s3
        end
        @timedtestset "Partial trace: test self-consistency" begin
            if symmetricbraiding
                t = rand(ComplexF64, V1 ⊗ V2 ⊗ V3 ← V1 ⊗ V2 ⊗ V3)
                @tensor t2[a; b] := t[c d b; c d a]
                @tensor t4[a b; c d] := t[e d c; e b a]
                @tensor t5[a; b] := t4[a c; b c]
                @test t2 ≈ t5
            end
            t = rand(ComplexF64, V3 ⊗ V4 ⊗ V5 ← V3 ⊗ V4 ⊗ V5) # compatible with module fusion
            @planar t2[a; b] := t[c a d; c b d]
            @planar t4[a b; c d] := t[e a b; e c d]
            @planar t5[a; b] := t4[a c; b c]
            @test t2 ≈ t5
        end
        @timedtestset "Planar contraction: test self-consistency" begin
            t = rand(ComplexF64, V1 ⊗ V2 ⊗ V3 ← (V4 ⊗ V5)')
            # neither index partition of this contraction is planar by itself,
            # only their cyclic rotations are
            @planar ρ[a; b] := t[a c d; e f] * t'[e f; b c d]
            @test space(ρ) == (V1 ← V1)
            @test ρ ≈ ρ'
            t1 = transpose(t, ((1,), (4, 5, 3, 2)))
            t2 = transpose(t', ((1, 2, 5, 4), (3,)))
            @test ρ ≈ t1 * t2
            if BraidingStyle(I) isa Bosonic
                # `@planar` and `@tensor` only agree for bosonic braiding
                @tensor ρ2[a; b] := t[a c d; e f] * conj(t[b c d; e f])
                @test ρ ≈ ρ2
            end
            # the intermediate result is allocated as a temporary
            @planar ρ3[a; b] := t[a c d; e f] * t'[e f; g c d] * ρ[g; b]
            @test ρ3 ≈ ρ * ρ
            # the same, but with a less trivial temporary
            @planar ρ4[a; b] := t[a c d; e f] * (t'[e f; g c d] * ρ[g; b])
            @test ρ4 ≈ ρ * ρ
        end
        if BraidingStyle(I) isa Bosonic && hasfusiontensor(I)
            @timedtestset "Trace: test via conversion" begin
                t = rand(ComplexF64, V1 ⊗ V2' ⊗ V3 ⊗ V2 ⊗ V1' ⊗ V3')
                @tensor t2[a, b] := t[c, d, b, d, c, a]
                @tensor t3[a, b] := convert(Array, t)[c, d, b, d, c, a]
                @test t3 ≈ convert(Array, t2)
            end
        end
        #TODO: find version that works for all multifusion cases
        symmetricbraiding && @timedtestset "Trace and contraction" begin
            t1 = rand(ComplexF64, V1 ⊗ V2 ⊗ V3)
            t2 = rand(ComplexF64, V2' ⊗ V4 ⊗ V1')
            t3 = t1 ⊗ t2
            @tensor ta[a, b] := t1[x, y, a] * t2[y, b, x]
            @tensor tb[a, b] := t3[x, y, a, y, b, x]
            @test ta ≈ tb
        end
        if BraidingStyle(I) isa Bosonic && hasfusiontensor(I)
            @timedtestset "Tensor contraction: test via conversion" begin
                A1 = randn(ComplexF64, V1' * V2', V3')
                A2 = randn(ComplexF64, V3 * V4, V5)
                rhoL = randn(ComplexF64, V1, V1)
                rhoR = randn(ComplexF64, V5, V5)' # test adjoint tensor
                H = randn(ComplexF64, V2 * V4, V2 * V4)
                @tensor HrA12[a, s1, s2, c] := rhoL[a, a'] * conj(A1[a', t1, b]) *
                    A2[b, t2, c'] * rhoR[c', c] * H[s1, s2, t1, t2]

                @tensor HrA12array[a, s1, s2, c] := convert(Array, rhoL)[a, a'] *
                    conj(convert(Array, A1)[a', t1, b]) * convert(Array, A2)[b, t2, c'] *
                    convert(Array, rhoR)[c', c] * convert(Array, H)[s1, s2, t1, t2]

                @test HrA12array ≈ convert(Array, HrA12)
            end
        end
        @timedtestset "Tensor product: test via norm preservation" begin
            for T in (Float32, ComplexF64)
                t1 = rand(T, V1, V5')
                t2 = rand(T, V2 ⊗ V3, V4')
                t = @constinferred (t1 ⊗ t2)
                @test norm(t) ≈ norm(t1) * norm(t2)
                # a factor with more than one index in the domain has a non-planar
                # intermediate space
                t2′ = transpose(t2, ((1,), (3, 2)))
                t′ = @constinferred (t1 ⊗ t2′)
                @test norm(t′) ≈ norm(t1) * norm(t2′)
                @test space(t′) == (V1 ⊗ V2 ← V5' ⊗ V4' ⊗ V3')
            end
        end
        if BraidingStyle(I) isa Bosonic && hasfusiontensor(I)
            @timedtestset "Tensor product: test via conversion" begin
                for T in (Float32, ComplexF64)
                    t1 = rand(T, V1, V5')
                    t2 = rand(T, V2 ⊗ V3, V4')
                    t = @constinferred (t1 ⊗ t2)
                    d1 = dim(codomain(t1))
                    d2 = dim(codomain(t2))
                    d3 = dim(domain(t1))
                    d4 = dim(domain(t2))
                    At = convert(Array, t)
                    @test reshape(At, (d1, d2, d3, d4)) ≈
                        reshape(convert(Array, t1), (d1, 1, d3, 1)) .*
                        reshape(convert(Array, t2), (1, d2, 1, d4))
                end
            end
        end
        symmetricbraiding && @timedtestset "Tensor product: test via tensor contraction" begin
            for T in (Float32, ComplexF64)
                t1 = rand(T, V1, V5')
                t2 = rand(T, V2 ⊗ V3, V4')
                t = @constinferred (t1 ⊗ t2)
                @tensor t′[1 2 3; 4 5] := t1[1; 4] * t2[2 3; 5]
                @test t ≈ t′
            end
        end
        @timedtestset "Tensor absorption" begin
            # absorbing small into large
            t1 = zeros((V1 ⊕ V1) ⊗ (V2 ⊕ V2), (V3 ⊗ (V4 ⊕ V4) ⊗ V5)')
            t2 = rand(V1 ⊗ V2, (V3 ⊗ V4 ⊗ V5)')
            t3 = @constinferred absorb(t1, t2)
            @test norm(t3) ≈ norm(t2)
            @test norm(t1) == 0
            t4 = @constinferred absorb!(t1, t2)
            @test t1 === t4
            @test t3 ≈ t4

            # absorbing large into small
            t1 = rand((V1 ⊕ V1) ⊗ (V2 ⊕ V2), (V3 ⊗ (V4 ⊕ V4) ⊗ V5)')
            t2 = zeros(V1 ⊗ V2, (V3 ⊗ V4 ⊗ V5)')
            t3 = @constinferred absorb(t2, t1)
            @test norm(t3) < norm(t1)
            @test norm(t2) == 0
            t4 = @constinferred absorb!(t2, t1)
            @test t2 === t4
            @test t3 ≈ t4
        end
    end
    TensorKit.empty_globalcaches!()
end

@timedtestset "Contraction outside `@tensor` rewinds the allocator" begin
    # `tensorfree!` is a no-op for a `BufferAllocator`, so the permuted copies of a
    # contraction are only given back by resetting it; outside `@tensor` there is no
    # surrounding checkpoint to do so.
    using .TestSetup: VRepU₁, VRepSU₂, VfRepSU₂
    @testset for V in (VRepU₁, VRepSU₂, VfRepSU₂)
        V1, V2, V3, V4 = V
        A = randn(V1 ⊗ V2 ⊗ V3)
        B = randn(V3' ⊗ V2' ⊗ V4)
        @tensor Cref[d; a] := A[a b c] * B[c b d]
        buffer = TensorOperations.BufferAllocator()
        for _ in 1:2
            C = TensorOperations.tensorcontract(
                A, ((1,), (2, 3)), false, B, ((2, 1), (3,)), false, ((2,), (1,)), true,
                TensorOperations.DefaultBackend(), buffer
            )
            @test isempty(buffer)
            @test C ≈ Cref
        end
        @test buffer.max_offset > 0
    end
end

@timedtestset "Deligne tensor product: test via conversion" begin
    using .TestSetup: Vtr, VRepℤ₂, VRepSU₂, VRepA4
    @testset for Vlist1 in (Vtr, VRepSU₂), Vlist2 in (VRepℤ₂, VRepA4)
        V1, V2, V3, V4, V5 = Vlist1
        W1, W2, W3, W4, W5 = Vlist2
        for T in (Float32, ComplexF64)
            t1 = rand(T, V2 ⊗ V3, (V4 ⊗ V5)')
            t2 = rand(T, W2, (W3 ⊗ W4)')
            t = @constinferred (t1 ⊠ t2)
            d1 = dim(codomain(t1))
            d2 = dim(codomain(t2))
            d3 = dim(domain(t1))
            d4 = dim(domain(t2))
            At = convert(Array, t)
            @test reshape(At, (d1, d2, d3, d4)) ≈
                reshape(convert(Array, t1), (d1, 1, d3, 1)) .*
                reshape(convert(Array, t2), (1, d2, 1, d4))
        end
    end
end

@timedtestset "tensortrace! / trace_permute! with adjoint source and destination" begin
    using .TestSetup: Vtr, VRepU₁, VRepSU₂, VfRepSU₂
    @testset for V in (Vtr, VRepU₁, VRepSU₂, VfRepSU₂)
        V1, V2, V3, V4 = V[1], V[2], V[3], V[4]
        α, β = 0.5 + 0.2im, 0.3 - 0.1im
        for (dom, cod, p, q) in (
                (V3 ⊗ V2, V1 ⊗ V2, ((1,), (3,)), ((2,), (4,))),
                # non-square tensor (numout != numin) exercises adjoint index relabeling
                (V4', V1 ⊗ V2 ⊗ V2', ((1,), (4,)), ((2,), (3,))),
            )
            A = randn(ComplexF64, cod ← dom)
            pa = TensorKit.adjointtensorindices(A, p)
            qa = TensorKit.adjointtensorindices(A, q)
            Vdst = TensorOperations.tensoradd_structure(A, p, false)
            Vdst_c = TensorOperations.tensoradd_structure(A, p, true)

            # Plain source, plain and adjoint destinations
            D0 = randn(ComplexF64, Vdst)
            Dref = TensorOperations.tensortrace(A, p, q, false, α)
            Dref_b = Dref + β * D0

            D1 = copy(D0)
            TensorOperations.tensortrace!(D1, A, p, q, false, α, β)
            @test D1 ≈ Dref_b

            D2 = copy(D0')
            TensorKit.trace_permute!(D2', A, p, q, α, β)
            @test D2' ≈ Dref_b

            D3 = copy(D0')
            TensorOperations.tensortrace!(D3', A, p, q, false, α, β)
            @test D3' ≈ Dref_b

            # Conjugated/adjoint source, plain and adjoint destinations
            C0 = randn(ComplexF64, Vdst_c)
            Cref = TensorOperations.tensortrace(copy(A'), pa, qa, false, α)
            Cref_b = Cref + β * C0

            C1 = copy(C0)
            TensorOperations.tensortrace!(C1, A, p, q, true, α, β)
            @test C1 ≈ Cref_b

            C2 = copy(C0)
            TensorKit.trace_permute!(C2, A', pa, qa, α, β)
            @test C2 ≈ Cref_b

            C3 = copy(C0')
            TensorKit.trace_permute!(C3', A', pa, qa, α, β)
            @test C3' ≈ Cref_b

            C4 = copy(C0')
            TensorOperations.tensortrace!(C4', A, p, q, true, α, β)
            @test C4' ≈ Cref_b
        end
    end
end
