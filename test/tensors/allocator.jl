using Test, TensorKit
using TensorOperations: TensorOperations as TO

struct _AllocErr <: Exception end
mutable struct _TrackAlloc
    allocs::Int; frees::Int; live::IdSet{Any}; cp::Int; resets::Int; fail_on::Int
end
_TrackAlloc(; fail_on = 0) = _TrackAlloc(0, 0, IdSet{Any}(), 0, 0, fail_on)
_balanced(a) = a.allocs == a.frees && isempty(a.live) && a.cp == a.resets
function TO.tensoralloc(::Type{A}, s, ::Val{true}, a::_TrackAlloc) where {A <: AbstractArray}
    a.fail_on > 0 && a.allocs + 1 == a.fail_on && throw(_AllocErr())
    a.allocs += 1
    buf = TO.tensoralloc(A, s, Val(true), TO.DefaultAllocator())
    push!(a.live, buf); return buf
end
TO.tensorfree!(buf::AbstractArray, a::_TrackAlloc) = (delete!(a.live, buf); a.frees += 1; nothing)
TO.allocator_checkpoint!(a::_TrackAlloc) = (a.cp += 1; nothing)
TO.allocator_reset!(a::_TrackAlloc, _) = (a.resets += 1; nothing)

@testset "blas_contract! exception safety" begin
    V = Vect[U1Irrep](0 => 2, 1 => 2)
    A, B, C = randn(ComplexF64, V ⊗ V ← V ⊗ V), randn(ComplexF64, V ⊗ V ← V ⊗ V), zeros(ComplexF64, V ⊗ V ← V ⊗ V)
    f(al) = TO.tensorcontract!(C, A, ((1, 3), (2, 4)), false, B, ((3, 1), (2, 4)), false, ((3, 1), (4, 2)), 1.0, 0.0, TO.DefaultBackend(), al)
    base = _TrackAlloc(); f(base); @test _balanced(base) && base.allocs >= 1
    for k in 1:base.allocs
        al = _TrackAlloc(; fail_on = k)
        @test_throws _AllocErr f(al)
        @test _balanced(al)
    end
end
