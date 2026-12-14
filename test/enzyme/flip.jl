using Test, TestExtras
using TensorKit
using TensorOperations: TensorOperations
using Enzyme, EnzymeTestUtils
using Random

spacelist = ad_spacelist(fast_tests)
eltypes = (Float64, ComplexF64)

is_ci = get(ENV, "CI", "false") == "true"

@timedtestset "Enzyme - Index Manipulations (flip and twist):" begin
    @timedtestset "$(TensorKit.type_repr(sectortype(eltype(V)))) ($T) TA ($TA)" for V in spacelist, T in eltypes, TA in (Duplicated,)
        atol = default_tol(T)
        rtol = default_tol(T)
        has_braiding = BraidingStyle(sectortype(eltype(V))) isa HasBraiding
        if has_braiding
            A = randn(T, V[1] ⊗ V[2] ← (V[3] ⊗ V[4] ⊗ V[5])')
            if !(T <: Real && !(sectorscalartype(sectortype(A)) <: Real))
                EnzymeTestUtils.test_reverse(twist!, TA, (A, TA), (1, Const); atol, rtol, fkwargs = (inv = false,))
                EnzymeTestUtils.test_reverse(twist!, TA, (A, TA), ([1, 3], Const); atol, rtol, fkwargs = (inv = true,))
                if !is_ci
                    EnzymeTestUtils.test_reverse(twist!, TA, (A, TA), (1, Const); atol, rtol)
                    EnzymeTestUtils.test_reverse(twist!, TA, (A, TA), ([1, 3], Const); atol, rtol)
                end
                EnzymeTestUtils.test_forward(twist!, TA, (A, TA), (1, Const); atol, rtol, fkwargs = (inv = false,))
                EnzymeTestUtils.test_forward(twist!, TA, (A, TA), ([1, 3], Const); atol, rtol, fkwargs = (inv = true,))
                if !is_ci
                    EnzymeTestUtils.test_forward(twist!, TA, (A, TA), (1, Const); atol, rtol)
                    EnzymeTestUtils.test_forward(twist!, TA, (A, TA), ([1, 3], Const); atol, rtol)
                end
            end
            α = randn(T)
            β = randn(T)
            C = randn!(similar(A, TensorKit.promote_twist(A)))
            EnzymeTestUtils.test_reverse(twist!, TA, (copy(C), TA), (A, TA), ((1, 3), Const), (α, Active), (β, Active); atol, rtol, fkwargs = (inv = true,))
            EnzymeTestUtils.test_forward(twist!, TA, (copy(C), TA), (A, TA), ((1, 3), Const), (α, Duplicated), (β, Duplicated); atol, rtol, fkwargs = (inv = false,))
            if !is_ci
                EnzymeTestUtils.test_reverse(twist!, TA, (copy(C), TA), (A, TA), ([2, 4], Const), (α, Const), (β, Const); atol, rtol)
                EnzymeTestUtils.test_forward(twist!, TA, (copy(C), TA), (A, TA), ([2, 4], Const), (α, Const), (β, Const); atol, rtol)
                bac = ((TensorOperations.DefaultBackend(), Const), (TensorOperations.DefaultAllocator(), Const))
                EnzymeTestUtils.test_reverse(twist!, TA, (copy(C), TA), (A, TA), ((true, false, true, false, false), Const), (α, Active), (β, Active), bac...; atol, rtol, fkwargs = (inv = true,))
                EnzymeTestUtils.test_forward(twist!, TA, (copy(C), TA), (A, TA), ((true, false, true, false, false), Const), (α, Duplicated), (β, Duplicated), bac...; atol, rtol)
            end
            EnzymeTestUtils.test_reverse(flip, TA, (A, TA), (1, Const); atol, rtol, fkwargs = (inv = false,))
            EnzymeTestUtils.test_reverse(flip, TA, (A, TA), ([1, 3], Const); atol, rtol, fkwargs = (inv = true,))
            if !is_ci
                EnzymeTestUtils.test_reverse(flip, TA, (A, TA), (1, Const); atol, rtol)
                EnzymeTestUtils.test_reverse(flip, TA, (A, TA), ([1, 3], Const); atol, rtol)
            end

            EnzymeTestUtils.test_forward(flip, TA, (A, TA), (1, Const); atol, rtol, fkwargs = (inv = false,))
            EnzymeTestUtils.test_forward(flip, TA, (A, TA), ([1, 3], Const); atol, rtol, fkwargs = (inv = true,))
            if !is_ci
                EnzymeTestUtils.test_forward(flip, TA, (A, TA), (1, Const); atol, rtol)
                EnzymeTestUtils.test_forward(flip, TA, (A, TA), ([1, 3], Const); atol, rtol)
            end
            W = V[4]'
            for TD in unique((T, real(T)))
                D = DiagonalTensorMap(randn(TD, reduceddim(W)), W)
                EnzymeTestUtils.test_reverse(flip, TA, (D, TA), (1, Const); atol, rtol, fkwargs = (inv = false,), testset_name = "flip reverse DiagonalTensorMap{$TD}")
            end
        end
    end
end
