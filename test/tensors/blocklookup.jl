using Test
using TensorKit

@testset "Missing block sectors" begin
    V = U1Space(0 => 2, 1 => 3)
    W = U1Space(0 => 2, 2 => 4)
    A = rand(ComplexF64, V ← W)
    D = DiagonalTensorMap(rand(5), V)
    for t in (A, A', D)
        @test blocks(t)[U1Irrep(0)] == block(t, U1Irrep(0))
        @test_throws SectorMismatch blocks(t)[Trivial()]
        @test_throws KeyError blocks(t)[U1Irrep(3)]
        @test size(block(t, U1Irrep(3))) == (0, 0)
    end
    for (c, sz) in ((U1Irrep(1), (3, 0)), (U1Irrep(2), (0, 4)))
        @test_throws KeyError blocks(A)[c]
        @test_throws KeyError blocks(A')[c]
        @test size(block(A, c)) == sz
        @test size(block(A', c)) == reverse(sz)
    end
end
