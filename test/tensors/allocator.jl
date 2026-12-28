using Test, TensorKit
using TensorKit: planarcontract!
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

@testset "planarcontract! exception safety" begin
    Vf = Vect[FermionParity](0 => 2, 1 => 2)
    Af, Bf, Cf = randn(ComplexF64, Vf ⊗ Vf' ← Vf ⊗ Vf'), randn(ComplexF64, Vf ⊗ Vf' ← Vf ⊗ Vf'), zeros(ComplexF64, Vf ⊗ Vf' ← Vf ⊗ Vf')
    rot2 = ((4, 3), (2, 1))
    f(al) = planarcontract!(Cf, Af, rot2, Bf, rot2, rot2, 1.0, 0.0, TO.DefaultBackend(), al)
    base = _TrackAlloc(); f(base); @test _balanced(base) && base.allocs >= 1
    for k in 1:base.allocs
        al = _TrackAlloc(; fail_on = k)
        @test_throws _AllocErr f(al)
        @test _balanced(al)
    end
end
