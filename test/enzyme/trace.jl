using Test, TestExtras
using TensorKit
using TensorOperations
using VectorInterface: One, Zero
using Enzyme, EnzymeTestUtils

spacelist = ad_spacelist(fast_tests)
eltypes = (Float64, ComplexF64)

is_ci = get(ENV, "CI", "false") == "true"
rTαs = is_ci ? (Active,) : (Const, Active)
rTβs = is_ci ? (Active,) : (Const, Active)
fTαs = is_ci ? (Duplicated,) : (Const, Duplicated)
fTβs = is_ci ? (Duplicated,) : (Const, Duplicated)
TCs = is_ci ? (Duplicated,) : (Const, Duplicated)
TAs = is_ci ? (Duplicated,) : (Const, Duplicated)

@timedtestset "Enzyme - TensorOperations (trace)" begin
    @timedtestset verbose = true "$(TensorKit.type_repr(sectortype(eltype(V)))) ($T)" for V in spacelist, T in eltypes
        atol = default_tol(T)
        rtol = default_tol(T)
        symmetricbraiding = BraidingStyle(sectortype(eltype(V))) isa SymmetricBraiding
        symmetricbraiding && @timedtestset "trace_permute!" begin
            k1 = rand(0:2)
            k2 = rand(1:2)
            V1 = map(v -> rand(Bool) ? v' : v, rand(V, k1))
            V2 = map(v -> rand(Bool) ? v' : v, rand(V, k2))

            (_p, _q) = randindextuple(k1 + 2 * k2, k1)
            p = _repartition(_p, rand(0:k1))
            q = _repartition(_q, k2)
            ip = _repartition(invperm(linearize((_p, _q))), rand(0:(k1 + 2 * k2)))
            A = randn(T, permute(prod(V1) ⊗ prod(V2) ← prod(V2), ip))

            α = randn(T)
            β = randn(T)
            C = randn!(TensorOperations.tensoralloc_add(T, A, p, false, Val(false)))
            for TC in TCs, TA in TAs
                for Tα in rTαs, Tβ in rTβs
                    EnzymeTestUtils.test_reverse(
                        TensorKit.trace_permute!, TC,
                        (copy(C), TC), (A, TA), (p, Const), (q, Const),
                        (α, Tα), (β, Tβ), (TensorOperations.DefaultBackend(), Const);
                        atol, rtol,
                        testset_name = "trace_permute! reverse TC $TC TA $TA Tα $Tα Tβ $Tβ",
                    )
                end
                for Tα in fTαs, Tβ in fTβs
                    EnzymeTestUtils.test_forward(
                        TensorKit.trace_permute!, TC,
                        (copy(C), TC), (A, TA), (p, Const), (q, Const),
                        (α, Tα), (β, Tβ), (TensorOperations.DefaultBackend(), Const);
                        atol, rtol,
                        testset_name = "trace_permute! forward TC $TC TA $TA Tα $Tα Tβ $Tβ",
                    )
                end
            end
        end
        @timedtestset "planartrace!" begin
            # a random planar trace with at least one remaining leg and one traced pair, or `nothing`
            # for multifusion sectors whose random spaces have mismatched units, or empty output
            function randplanartrace()
                k1 = rand(1:2)
                k2 = 1
                V1 = map(v -> rand(Bool) ? v' : v, rand(V, k1))
                V2 = map(v -> rand(Bool) ? v' : v, rand(V, k2))
                V3 = prod(x -> x ⊗ x', V2[1:k2]; init = one(V[1]))
                V4 = prod(x -> x ⊗ x', V2[(k2 + 1):end]; init = one(V[1]))

                k′ = rand(0:(k1 + 2k2))
                (_p, _q) = randcircshift(k′, k1 + 2k2 - k′, k1)
                p = _repartition(_p, rand(0:k1))
                q = (tuple(_q[1:2:end]...), tuple(_q[2:2:end]...))
                ip = _repartition(invperm(linearize((_p, _q))), k′)
                W = try
                    permute(prod(V1) ⊗ V3 ← V4, ip)
                catch e
                    e isa SpaceMismatch || rethrow()
                    return nothing
                end
                return dim(TensorKit.select(W, p)) > 0 ? (W, p, q) : nothing
            end
            trace = nothing
            for _ in 1:50
                trace = randplanartrace()
                isnothing(trace) || break
            end
            if !isnothing(trace)
                W, p, q = trace
                A = randn(T, W)
                α = randn(T)
                β = randn(T)
                C = randn!(TensorOperations.tensoralloc_add(T, A, p, false, Val(false)))
                for Tα in rTαs, Tβ in rTβs
                    EnzymeTestUtils.test_reverse(TensorKit.planartrace!, Duplicated, (C, Duplicated), (A, Duplicated), (p, Const), (q, Const), (α, Tα), (β, Tβ), (TensorOperations.DefaultBackend(), Const), (TensorOperations.DefaultAllocator(), Const); atol, rtol, testset_name = "planartrace reverse Tα $Tα Tβ $Tβ")
                end
                for Tα in fTαs, Tβ in fTβs
                    EnzymeTestUtils.test_forward(TensorKit.planartrace!, Duplicated, (C, Duplicated), (A, Duplicated), (p, Const), (q, Const), (α, Tα), (β, Tβ), (TensorOperations.DefaultBackend(), Const), (TensorOperations.DefaultAllocator(), Const); atol, rtol, testset_name = "planartrace forward Tα $Tα Tβ $Tβ")
                end
                # the pullback of adjoint tensors goes through their subblocks
                ba = (TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator())
                ΔC = randn!(similar(C))
                ΔA = zerovector(A)
                TensorKit.planartrace_pullback_ΔA!(ΔA, ΔC, A, p, q, α, ba...)
                ΔA′ = zerovector(copy(A'))'
                TensorKit.planartrace_pullback_ΔA!(ΔA′, copy(ΔC')', copy(A')', p, q, α, ba...)
                @test copy(ΔA′) ≈ ΔA
            end
        end
    end

    @timedtestset "tensortrace! (conjA=true)" begin
        atol = default_tol(ComplexF64)
        rtol = default_tol(ComplexF64)
        ba = ((TensorOperations.DefaultBackend(), Const), (TensorOperations.DefaultAllocator(), Const))
        for (V1, V2, V3) in (
                (ℂ^2, ℂ^2, ℂ^3),
                (U1Space(0 => 1, 1 => 1), U1Space(0 => 1, -1 => 1), U1Space(0 => 1, 1 => 1)),
            )
            A = randn(ComplexF64, V1 ⊗ V2 ← V3 ⊗ V2)
            p, q = ((1,), (3,)), ((2,), (4,))
            α, β = randn(ComplexF64), randn(ComplexF64)
            C = randn!(TensorOperations.tensoralloc_add(ComplexF64, A, p, true, Val(false)))
            EnzymeTestUtils.test_reverse(
                TensorOperations.tensortrace!, Duplicated,
                (copy(C), Duplicated), (A, Duplicated),
                (p, Const), (q, Const), (true, Const),
                (α, Active), (β, Active), ba...;
                atol, rtol,
                testset_name = "tensortrace! conjA=true reverse $(TensorKit.type_repr(sectortype(V1)))",
            )
            EnzymeTestUtils.test_forward(
                TensorOperations.tensortrace!, Duplicated,
                (copy(C), Duplicated), (A, Duplicated),
                (p, Const), (q, Const), (true, Const),
                (α, Duplicated), (β, Duplicated), ba...;
                atol, rtol,
                testset_name = "tensortrace! conjA=true forward $(TensorKit.type_repr(sectortype(V1)))",
            )
        end
    end
end
