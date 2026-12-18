using Test, TestExtras
using TensorKit
using ChainRulesCore: rrule, unthunk
using MatrixAlgebraKit: DefaultAlgorithm, power_pushforward!, power_pullback!

"""Build a diagonal spectrum and a full direction mixing the spin-half multiplicities."""
function power_inputs()
    D = DiagonalTensorMap([16.0, 2.0, 1.0], SU₂Space(0 => 1, 1 // 2 => 2))
    G = TensorMap(one(D))
    block(G, SU2Irrep(1 // 2))[1, 2] = 1
    return D, G
end

"""Check the global cutoff and the two blockwise derivatives on the selected backend."""
function test_power_blocks(to_device = identity)
    return @testset "Diagonal powers across sectors" begin
        D, G = map(to_device, power_inputs())
        R = @testinferred power(D, -1.0; rtol = 1 / 8)
        @test Array(R.data) == [1 / 16, 1 / 2, 0]

        dR = @testinferred power_pushforward!(G, D, R, copy(G), -1.0)
        @test only(Array(block(dR, SU2Irrep(0)))) == -1 / 256
        @test Array(block(dR, SU2Irrep(1 // 2))) == [-1 / 4 1 / 2; 0 0]
        dA = @testinferred power_pullback!(copy(G), D, R, G, -1.0)
        @test dA ≈ G + dR

        # Equal packed lengths do not imply matching sector multiplicities.
        other = DiagonalTensorMap(similar(D.data), SU₂Space(0 => 2, 1 // 2 => 1))
        @test_throws SpaceMismatch power!(D, -1.0, other)
    end
end

"""Check that only the exponent cotangent retains the sector weights."""
function test_chainrules_power()
    return @testset "Sector weights in the power pullback" begin
        D, G = power_inputs()
        _, back = @testinferred rrule(power, D, -1.0, DefaultAlgorithm(; rtol = 1 / 8))
        _, dD, dp, _ = @testinferred back(G)
        @test dD.data ≈ [-1 / 256, -1 / 4, 0]
        @test unthunk(dp) ≈ log(16) / 16 + log(2)
    end
end
