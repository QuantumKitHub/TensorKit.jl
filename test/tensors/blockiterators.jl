using Test
using TensorKit
using TensorKit: Dictionaries, hasblock
using LinearAlgebra: mul!, dot

@testset "Block lookup" begin
    V = U1Space(0 => 2, 1 => 3)
    W = U1Space(0 => 2, 2 => 4)
    A = rand(ComplexF64, V ← W)
    D = DiagonalTensorMap(rand(5), V)
    B = rand(ComplexF64, V ⊗ V ← W)
    @test typeof(blocks(A)) === typeof(blocks(B))
    @test size(block(A, U1Irrep(1))) == (3, 0)
    @test size(block(A, U1Irrep(2))) == (0, 4)
    @test size(block(A, U1Irrep(3))) == (0, 0)
    @test summary(blocks(A')) == "adjoint of " * summary(blocks(A))
    for t in (A, A', D, BraidingTensor(V, V))
        bs = blocks(t)
        @test eltype(bs) === typeof(first(bs))
        @test isconcretetype(Dictionaries.tokentype(bs))
        @test Dictionaries.istokenizable(bs)
        next = Dictionaries.iteratetoken(bs)
        for (c, b) in bs
            @test hasblock(bs, c)
            found, token = Dictionaries.gettoken(bs, c)
            @test found
            @test bs[c] == block(t, c) == b
            @test Dictionaries.gettokenvalue(bs, token) == b
            token, state = next
            @test Dictionaries.gettokenvalue(bs, token) == b
            next = Dictionaries.iteratetoken(bs, state)
        end
        @test isnothing(next)
        @test !hasblock(bs, U1Irrep(3))
        @test !first(Dictionaries.gettoken(bs, U1Irrep(3)))
    end
end

@testset "Output sector absent from the inner space" begin
    V = U1Space(0 => 2, 1 => 3)
    W = U1Space(0 => 2)
    A = rand(ComplexF64, V ← W)
    C = rand(ComplexF64, V ← V)
    b = block(C, U1Irrep(1))
    for β in (false, TensorKit.Zero(), 0.0)
        fill!(b, NaN)
        mul!(C, A, A', 2.5, β)
        @test iszero(b)
    end
    for β in (1.0, 2.5)
        fill!(b, 2)
        mul!(C, A, A', 2.5, β)
        @test all(==(2β), b)
    end
end

@testset "Block lookup without tokens" begin
    # a trivial-sector tensor that is not a `TensorMap` uses the sector as token
    t = BraidingTensor(ℂ^2, ℂ^3)
    bs = blocks(t)
    @test !Dictionaries.istokenizable(bs)
    @test Dictionaries.tokentype(bs) === Trivial
    token, state = Dictionaries.iteratetoken(bs)
    @test token == Trivial()
    @test isnothing(Dictionaries.iteratetoken(bs, state))
    @test hasblock(bs, Trivial())
    @test Dictionaries.gettoken(bs, Trivial()) == (true, Trivial())
    @test bs[Trivial()] == block(t, Trivial())
end

@testset "Sorted union of block sectors" begin
    V = U1Space(i => 2 for i in -3:3)
    W = U1Space(i => 1 for i in 0:5)
    ts = (rand(V ⊗ V ← V), rand(W ← V)', DiagonalTensorMap(rand(reduceddim(W)), W))
    iters = map(blocks, ts)
    u = TensorKit.SortedSectorUnion(map(keys, iters))
    cs = sort!(unique!(vcat(map(t -> collect(blocksectors(t)), ts)...)))
    @test collect(u) == cs
    @test isempty(collect(TensorKit.SortedSectorUnion((U1Irrep[], U1Irrep[]))))
    seen = U1Irrep[]
    TensorKit.foreachsector(iters...) do c, tokens
        push!(seen, c)
        for (iter, t, (found, token)) in zip(iters, ts, tokens)
            @test found == hasblock(iter, c)
            found && @test Dictionaries.gettokenvalue(iter, token) == block(t, c)
        end
    end
    @test seen == cs
end

@testset "Block iterator with cached metadata" begin
    V = U1Space(0 => 1, 1 => 2)
    t = rand(V ← V)
    # BlockTensorKit stores a cache alongside the sectors in the iterator's structure.
    iter = TensorKit.BlockIterator(t, (blocksectors(t), nothing))
    @test collect(keys(iter)) == collect(blocksectors(t))
    seen = U1Irrep[]
    TensorKit.foreachsector(iter) do c, tokens
        push!(seen, c)
        @test only(tokens) == (true, c)
    end
    @test seen == collect(blocksectors(t))
end

@testset "Block loops over tensors and block iterators" begin
    V = U1Space(0 => 2, 1 => 1, -1 => 3)
    t1, t2 = randn(V ← V), randn(V ← V)
    # tensors, their block iterators, or a mix give the same loop
    for args in ((t1, t2), (blocks(t1), blocks(t2)), (t1, blocks(t2)))
        seen = Pair{U1Irrep, Float64}[]
        TensorKit.foreachblock(args...) do c, (b1, b2)
            push!(seen, c => sum(b1 .* b2))
            return nothing
        end
        @test seen == [c => sum(block(t1, c) .* block(t2, c)) for c in blocksectors(t1)]
        @test TensorKit.mapreduceblock((c, (b1, b2)) -> dim(c) * dot(b1, b2), +, 0.0, args...) ≈ dot(t1, t2)
        @test TensorKit.allblocks((c, (b1, b2)) -> size(b1) == size(b2), args...)
    end
    # a sector that only one of the tensors has
    t3 = randn(U1Space(0 => 2) ← U1Space(0 => 2))
    @test_throws KeyError TensorKit.foreachblock((c, bs) -> nothing, t1, t3)
    sectors = U1Irrep[]
    TensorKit.foreachsector(t3, t1) do c, ((found3, _), (found1, _))
        found1 && push!(sectors, c)
        @test found3 == (c == U1Irrep(0))
        return nothing
    end
    @test sectors == collect(blocksectors(t1))
end

@testset "Empty blocks of a given size" begin
    V = U1Space(0 => 2, 1 => 1)
    t = randn(V ← V)
    for (iter, sz) in ((blocks(t), (3, 0)), (blocks(t), (0, 2)), (blocks(t'), (0, 4)))
        b = TensorKit._emptyblock(iter, sz)
        @test size(b) == sz
        @test b isa eltype(iter).parameters[2]
    end
    @test_throws ArgumentError TensorKit._emptyblock(blocks(t), (1, 1))
    d = DiagonalTensorMap(randn(reduceddim(V)), V)
    @test size(TensorKit._emptyblock(blocks(d), (0, 0))) == (0, 0)
    @test_throws ArgumentError TensorKit._emptyblock(blocks(d), (2, 0))
end
