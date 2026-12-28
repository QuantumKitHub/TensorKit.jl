using Test, TestExtras
using TensorKit
using LinearAlgebra: LinearAlgebra
using MatrixAlgebraKit: DefaultAlgorithm, diagview


spacelist = factorization_spacelist(fast_tests)

eltypes = (Float32, ComplexF64)

for V in spacelist
    I = sectortype(first(V))
    Istr = TensorKit.type_repr(I)
    println("---------------------------------------")
    println("QR and LQ decompositions with symmetry: $Istr")
    println("---------------------------------------")
    @timedtestset "QR and LQ decompositions with symmetry: $Istr" verbose = true begin
        V1, V2, V3, V4, V5 = V
        W = V1 ⊗ V2 ⊗ V3
        Vd = fuse(V1 ⊗ V2)

        @testset "QR decomposition" begin
            for T in eltypes,
                    t in (
                        rand(T, W, W), rand(T, W, W)',
                        rand(T, (V1 ⊗ V2 ⊗ V3), (V4 ⊗ V5)'), rand(T, (V1 ⊗ V2 ⊗ V3), (V4 ⊗ V5)')',
                        rand(T, (V1 ⊗ V2)', (V3 ⊗ V4 ⊗ V5)), rand(T, (V1 ⊗ V2)', (V3 ⊗ V4 ⊗ V5))',
                        DiagonalTensorMap(rand(T, reduceddim(Vd)), Vd),
                    )

                Q, R = @constinferred qr_full(t)
                @test Q * R ≈ t
                @test isunitary(Q)

                Q, R = @constinferred qr_full(t, DefaultAlgorithm())
                @test Q * R ≈ t
                @test isunitary(Q)

                Q, R = @constinferred qr_compact(t)
                @test Q * R ≈ t
                @test isisometric(Q)

                Q, R = @constinferred qr_compact(t, DefaultAlgorithm())
                @test Q * R ≈ t
                @test isisometric(Q)

                Q, R = @constinferred left_orth(t)
                @test Q * R ≈ t
                @test isisometric(Q)

                Q, R = @constinferred left_orth(t, DefaultAlgorithm())
                @test Q * R ≈ t
                @test isisometric(Q)

                # Compute only R by passing an empty basis output.
                V0 = zerospace(spacetype(t))
                Q0 = t isa DiagonalTensorMap ? DiagonalTensorMap(T[], V0) : similar(t, V0 ← V0)
                for positive in (false, true), alg in ((; positive), DefaultAlgorithm(; positive))
                    Q, R = @constinferred left_orth(t; positive)
                    R0 = similar(R)
                    Q2, R2 = @constinferred left_orth!(copy(t), (Q0, R0); alg)
                    @test dim(Q2) == 0
                    @test space(R2) == space(R)
                    @test R2 ≈ R
                    @test Q * R2 ≈ t
                end

                N = @constinferred qr_null(t)
                @test isisometric(N)
                @test norm(N' * t) ≈ 0 atol = 100 * eps(norm(t))

                N = @constinferred qr_null(t, DefaultAlgorithm())
                @test isisometric(N)
                @test norm(N' * t) ≈ 0 atol = 100 * eps(norm(t))

                N = @constinferred left_null(t)
                @test isisometric(N)
                @test norm(N' * t) ≈ 0 atol = 100 * eps(norm(t))

                N = @constinferred left_null(t, DefaultAlgorithm())
                @test isisometric(N)
                @test norm(N' * t) ≈ 0 atol = 100 * eps(norm(t))
            end

            # empty tensor
            for T in eltypes
                t = rand(T, V1 ⊗ V2, zerospace(V1))

                Q, R = @constinferred qr_full(t)
                @test Q * R ≈ t
                @test isunitary(Q)
                @test dim(R) == dim(t) == 0

                Q, R = @constinferred qr_full(t, DefaultAlgorithm())
                @test Q * R ≈ t
                @test isunitary(Q)
                @test dim(R) == dim(t) == 0

                Q, R = @constinferred qr_compact(t)
                @test Q * R ≈ t
                @test isisometric(Q)
                @test dim(Q) == dim(R) == dim(t)

                Q, R = @constinferred qr_compact(t, DefaultAlgorithm())
                @test Q * R ≈ t
                @test isisometric(Q)
                @test dim(Q) == dim(R) == dim(t)

                Q, R = @constinferred left_orth(t)
                @test Q * R ≈ t
                @test isisometric(Q)
                @test dim(Q) == dim(R) == dim(t)

                Q, R = @constinferred left_orth(t, DefaultAlgorithm())
                @test Q * R ≈ t
                @test isisometric(Q)
                @test dim(Q) == dim(R) == dim(t)

                N = @constinferred qr_null(t)
                @test isunitary(N)
                @test norm(N' * t) ≈ 0 atol = 100 * eps(norm(t))

                N = @constinferred qr_null(t, DefaultAlgorithm())
                @test isunitary(N)
                @test norm(N' * t) ≈ 0 atol = 100 * eps(norm(t))
            end
        end

        @testset "LQ decomposition" begin
            for T in eltypes,
                    t in (
                        rand(T, W, W), rand(T, W, W)',
                        rand(T, (V1 ⊗ V2), (V3 ⊗ V4 ⊗ V5)'), rand(T, (V1 ⊗ V2), (V3 ⊗ V4 ⊗ V5)')',
                        rand(T, (V1 ⊗ V2 ⊗ V3)', (V4 ⊗ V5)), rand(T, (V1 ⊗ V2 ⊗ V3)', (V4 ⊗ V5))',
                        DiagonalTensorMap(rand(T, reduceddim(Vd)), Vd),
                    )

                L, Q = @constinferred lq_full(t)
                @test L * Q ≈ t
                @test isunitary(Q)

                L, Q = @constinferred lq_full(t, DefaultAlgorithm())
                @test L * Q ≈ t
                @test isunitary(Q)

                L, Q = @constinferred lq_compact(t)
                @test L * Q ≈ t
                @test isisometric(Q; side = :right)

                L, Q = @constinferred lq_compact(t, DefaultAlgorithm())
                @test L * Q ≈ t
                @test isisometric(Q; side = :right)

                L, Q = @constinferred right_orth(t)
                @test L * Q ≈ t
                @test isisometric(Q; side = :right)

                L, Q = @constinferred right_orth(t, DefaultAlgorithm())
                @test L * Q ≈ t
                @test isisometric(Q; side = :right)

                # Compute only L by passing an empty basis output.
                V0 = zerospace(spacetype(t))
                Q0 = t isa DiagonalTensorMap ? DiagonalTensorMap(T[], V0) : similar(t, V0 ← V0)
                for positive in (false, true), alg in ((; positive), DefaultAlgorithm(; positive))
                    L, Q = @constinferred right_orth(t; positive)
                    L0 = similar(L)
                    L2, Q2 = @constinferred right_orth!(copy(t), (L0, Q0); alg)
                    @test dim(Q2) == 0
                    @test space(L2) == space(L)
                    @test L2 ≈ L
                    @test L2 * Q ≈ t
                end

                Nᴴ = @constinferred lq_null(t)
                @test isisometric(Nᴴ; side = :right)
                @test norm(t * Nᴴ') ≈ 0 atol = 100 * eps(norm(t))

                Nᴴ = @constinferred lq_null(t, DefaultAlgorithm())
                @test isisometric(Nᴴ; side = :right)
                @test norm(t * Nᴴ') ≈ 0 atol = 100 * eps(norm(t))
            end

            for T in eltypes
                # empty tensor
                t = rand(T, zerospace(V1), V1 ⊗ V2)

                L, Q = @constinferred lq_full(t)
                @test L * Q ≈ t
                @test isunitary(Q)
                @test dim(L) == dim(t) == 0

                L, Q = @constinferred lq_full(t, DefaultAlgorithm())
                @test L * Q ≈ t
                @test isunitary(Q)
                @test dim(L) == dim(t) == 0

                L, Q = @constinferred lq_compact(t)
                @test L * Q ≈ t
                @test isisometric(Q; side = :right)
                @test dim(Q) == dim(L) == dim(t)

                L, Q = @constinferred lq_compact(t, DefaultAlgorithm())
                @test L * Q ≈ t
                @test isisometric(Q; side = :right)
                @test dim(Q) == dim(L) == dim(t)

                L, Q = @constinferred right_orth(t)
                @test L * Q ≈ t
                @test isisometric(Q; side = :right)
                @test dim(Q) == dim(L) == dim(t)

                L, Q = @constinferred right_orth(t, DefaultAlgorithm())
                @test L * Q ≈ t
                @test isisometric(Q; side = :right)
                @test dim(Q) == dim(L) == dim(t)

                Nᴴ = @constinferred lq_null(t)
                @test isunitary(Nᴴ)
                @test norm(t * Nᴴ') ≈ 0 atol = 100 * eps(norm(t))

                Nᴴ = @constinferred lq_null(t, DefaultAlgorithm())
                @test isunitary(Nᴴ)
                @test norm(t * Nᴴ') ≈ 0 atol = 100 * eps(norm(t))
            end
        end
    end
end

@timedtestset "Factorizations with blocks that the input does not have" begin
    # t only has a block in sector 0; the codomain also has sector 1 and the domain sector -1
    V1 = U1Space(0 => 2, 1 => 3)
    V2 = U1Space(0 => 3, -1 => 2)
    V3 = U1Space(-1 => 3)
    c₊, c₋ = U1Irrep(1), U1Irrep(-1)
    for T in eltypes
        t = randn(T, V1 ← V2)
        @test collect(blocksectors(t)) == [U1Irrep(0)]

        Q, R = qr_full(t)
        @test Q * R ≈ t
        @test isunitary(Q)
        @test block(Q, c₊) == one(block(Q, c₊))

        L, Q = lq_full(t)
        @test L * Q ≈ t
        @test isunitary(Q)
        @test block(Q, c₋) == one(block(Q, c₋))

        U, S, Vᴴ = svd_full(t)
        @test U * S * Vᴴ ≈ t
        @test isunitary(U) && isunitary(Vᴴ)

        N = qr_null(t)
        @test isisometric(N)
        @test norm(N' * t) ≈ 0 atol = 100 * eps(norm(t))
        @test TensorKit.hasblock(N, c₊)

        Nᴴ = lq_null(t)
        @test isisometric(Nᴴ; side = :right)
        @test norm(t * Nᴴ') ≈ 0 atol = 100 * eps(norm(t))
        @test TensorKit.hasblock(Nᴴ, c₋)

        # V1 and V3 have no sector in common, so every block must be filled in.
        t0 = randn(T, V1 ← V3)
        @test isempty(blocksectors(t0))
        U, S, Vᴴ = svd_full(t0)
        @test U == id(V1)
        @test isempty(blocksectors(S))
        @test Vᴴ == id(V3)
        @test qr_null(t0) == id(V1)
        @test lq_null(t0) == id(V3)

        # P = √(t' * t) vanishes in the sectors in which t has no block
        V = U1Space(0 => 1, -1 => 2)
        tp = randn(T, V1 ← V)
        P = similar(tp, V ← V)
        fill!(block(P, c₋), T(NaN))
        W, P = left_polar!(copy(tp), (similar(tp), P))
        @test W * P ≈ tp
        @test iszero(block(P, c₋))

        # An adjoint would dispatch back to left_polar!. Exercise right_polar! directly.
        tr = randn(T, V ← V1)
        fill!(block(P, c₋), T(NaN))
        P, Wᴴ = right_polar!(copy(tr), (P, similar(tr)))
        @test P * Wᴴ ≈ tr
        @test iszero(block(P, c₋))

        P, Wᴴ = right_polar(tp')
        @test P * Wᴴ ≈ tp'
        @test iszero(block(P, c₋))
    end
end
