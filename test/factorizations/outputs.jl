using Test, TestExtras
using TensorKit
using MatrixAlgebraKit: project_hermitian!, project_antihermitian!, project_isometric!, exponential!

@timedtestset "Outputs without a block that the input has" begin
    V = U1Space(0 => 2, 1 => 1)
    W = U1Space(0 => 2)
    A = randn(ComplexF64, V ← V)
    B = randn(ComplexF64, W ← W)
    s = TensorKit.SectorVector{Float64}(undef, W)
    sc = TensorKit.SectorVector{ComplexF64}(undef, W)

    @test_throws SpaceMismatch project_hermitian!(copy(A), copy(B))
    @test_throws SpaceMismatch project_antihermitian!(copy(A), copy(B))
    @test_throws SpaceMismatch project_isometric!(copy(A), copy(B))
    @test_throws SpaceMismatch exponential!(copy(A), copy(B))
    @test_throws SpaceMismatch exponential!((0.5, copy(A)), copy(B))
    @test_throws SpaceMismatch svd_vals!(copy(A), s)
    @test_throws SpaceMismatch eigh_vals!(A + A', s)
    @test_throws SpaceMismatch eig_vals!(copy(A), sc)
    @test_throws SpaceMismatch qr_compact!(copy(A), (randn(ComplexF64, V ← W), randn(ComplexF64, W ← V)))
    @test_throws SpaceMismatch svd_compact!(copy(A), (randn(ComplexF64, V ← W), DiagonalTensorMap{Float64}(undef, W), randn(ComplexF64, W ← V)))

    # Q and P can have the right number of blocks but miss an input sector.
    X = U1Space(0 => 2, -1 => 1)
    F = similar(A, X ← X)
    @test_throws SpaceMismatch qr_full!(copy(A), (F, similar(A)))
    @test_throws SpaceMismatch lq_full!(copy(A), (similar(A), F))
    @test_throws SpaceMismatch left_polar!(copy(A), (similar(A), F))
    @test_throws SpaceMismatch right_polar!(copy(A), (F, similar(A)))
    @test_throws SpaceMismatch qr_full!(copy(A), (similar(A), similar(B)))
    @test_throws ArgumentError qr_full!(copy(B), (similar(B), similar(A)))

    # a null space can be empty: `A` has full rank in every sector
    N = qr_null(A)
    @test dim(domain(N)) == 0
    @test isempty(blocksectors(N))
    Nᴴ = lq_null(A)
    @test dim(codomain(Nᴴ)) == 0
end

@timedtestset "Outputs without any blocks are not computed" begin
    V = U1Space(0 => 2, 1 => 1)
    t = randn(ComplexF64, V ← V)
    V0 = zerospace(V)
    Q, R = qr_compact!(copy(t), (similar(t, V ← V0), similar(t, V ← V)))
    @test R ≈ qr_compact(t)[2]

    # Omitting Q or P leaves only the input sectors to process.
    F0 = similar(t, V0 ← V0)
    @test qr_full!(copy(t), (F0, similar(t)))[2] ≈ qr_full(t)[2]
    @test lq_full!(copy(t), (similar(t), F0))[1] ≈ lq_full(t)[1]
    @test left_polar!(copy(t), (similar(t), F0))[1] ≈ left_polar(t)[1]
    @test right_polar!(copy(t), (F0, similar(t)))[2] ≈ right_polar(t)[2]
end

@timedtestset "Full factors with disjoint sectors" begin
    V = U1Space(0 => 2, 1 => 1)
    W = U1Space(-1 => 3)
    A = randn(ComplexF64, V ← W)
    @test isempty(blocksectors(A))

    U, S, Vᴴ = svd_full(A)
    @test U == id(V)
    @test isempty(blocksectors(S))
    @test Vᴴ == id(W)
    @test qr_null(A) == id(V)
    @test lq_null(A) == id(W)
end
