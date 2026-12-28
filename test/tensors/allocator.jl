using Test
using TensorKit: _with_temp_buffers
using TensorOperations: TensorOperations as TO

struct _AllocErr <: Exception end
struct _FreeErr <: Exception end
mutable struct _TrackAlloc
    allocs::Int; frees::Int; live::IdSet{Any}; cp::Int; resets::Int; fail_on::Int; fail_free_on::Int
end
_TrackAlloc(; fail_on = 0, fail_free_on = 0) = _TrackAlloc(0, 0, IdSet{Any}(), 0, 0, fail_on, fail_free_on)
_balanced(a) = a.allocs == a.frees && isempty(a.live) && a.cp == a.resets
function TO.tensoralloc(::Type{A}, s, ::Val{true}, a::_TrackAlloc) where {A <: AbstractArray}
    a.fail_on > 0 && a.allocs + 1 == a.fail_on && throw(_AllocErr())
    a.allocs += 1
    buf = TO.tensoralloc(A, s, Val(true), TO.DefaultAllocator())
    push!(a.live, buf); return buf
end
function TO.tensorfree!(buf::AbstractArray, a::_TrackAlloc)
    delete!(a.live, buf); a.frees += 1
    a.fail_free_on > 0 && a.frees == a.fail_free_on && throw(_FreeErr())
    return nothing
end
TO.allocator_checkpoint!(a::_TrackAlloc) = (a.cp += 1; nothing)
TO.allocator_reset!(a::_TrackAlloc, _) = (a.resets += 1; nothing)

@testset "_with_temp_buffers exception safety" begin
    for k in 1:3
        al = _TrackAlloc(; fail_on = k)
        @test_throws _AllocErr _with_temp_buffers(_ -> nothing, Vector{Float64}, 8, 3, al)
        @test _balanced(al)
    end
    al_free = _TrackAlloc(; fail_free_on = 1)
    @test_throws _FreeErr _with_temp_buffers(_ -> nothing, Vector{Float64}, 8, 3, al_free)
    @test _balanced(al_free)
    @test isnothing(_with_temp_buffers(_ -> error("unused"), Vector{Float64}, 8, 0, _TrackAlloc()))
end
