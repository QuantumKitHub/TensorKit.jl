using Test
using TensorKit: SortedVectorDict, Dictionaries

@testset "SortedVectorDict tokens" begin
    d = SortedVectorDict(3 => :b, 1 => :a)
    @test Dictionaries.tokentype(d) === Int
    next = Dictionaries.iteratetoken(d)
    for (i, (key, value)) in enumerate(d)
        token, state = next
        @test token == i
        next = Dictionaries.iteratetoken(d, state)
        @test Dictionaries.gettoken(d, key) == (true, i)
        @test Dictionaries.istokenassigned(d, i)
        @test Dictionaries.gettokenvalue(d, i) == d[key] == value
    end
    @test isnothing(next)
    for key in (0, 2, 4)
        @test !first(Dictionaries.gettoken(d, key))
        @test !haskey(d, key)
        @test_throws KeyError d[key]
        @test get(d, key, :missing) === :missing
        @test get(() -> :missing, d, key) === :missing
    end
    delete!(d, 2)
    @test length(d) == 2
    delete!(d, 1)
    @test Dictionaries.gettoken(d, 3) == (true, 1)
    @test d[3] === :b

    empty!(d)
    @test !first(Dictionaries.gettoken(d, 1))
end
