# Basic algebra
#---------------
Base.copy(t::AbstractTensorMap) = Base.copy!(similar(t), t)

Base.:-(t::AbstractTensorMap) = VectorInterface.scale(t, -one(scalartype(t)))

Base.:+(t1::AbstractTensorMap, t2::AbstractTensorMap) = VectorInterface.add(t1, t2)
function Base.:-(t1::AbstractTensorMap, t2::AbstractTensorMap)
    return VectorInterface.add(t1, t2, -one(scalartype(t1)))
end

Base.:*(t::AbstractTensorMap, α::Number) = VectorInterface.scale(t, α)
Base.:*(α::Number, t::AbstractTensorMap) = VectorInterface.scale(t, α)

Base.:/(t::AbstractTensorMap, α::Number) = *(t, one(scalartype(t)) / α)
Base.:\(α::Number, t::AbstractTensorMap) = *(t, one(scalartype(t)) / α)

LinearAlgebra.normalize!(t::AbstractTensorMap, p::Real = 2) = scale!(t, inv(norm(t, p)))
LinearAlgebra.normalize(t::AbstractTensorMap, p::Real = 2) = scale(t, inv(norm(t, p)))

"""
    _nrm2!(out, x)

Write the 2-norm of the array `x` into the 1-element array `out`, without copying it to the host.
Used to normalize GPU-backed tensors without synchronizing; the GPU extensions provide methods.
"""
function _nrm2! end

# destination allocation for matrix multiplication
# note that we don't fall back to `tensoralloc_contract` since that needs to account for
# permutations, which might require complex scalartypes even if the inputs are real.
function compose_dest(A::AbstractTensorMap, B::AbstractTensorMap)
    S = check_spacetype(A, B)
    M = promote_storagetype(TO.promote_contract(scalartype(A), scalartype(B), One), A, B)
    TTC = tensormaptype(S, numout(A), numin(B), M)
    structure = codomain(A) ← domain(B)
    return TO.tensoralloc(TTC, structure, Val(false))
end

"""
    compose(t1::AbstractTensorMap, t2::AbstractTensorMap) -> AbstractTensorMap

Return the `AbstractTensorMap` that implements the composition of the two tensor maps `t1`
and `t2`.
"""
function compose(A::AbstractTensorMap, B::AbstractTensorMap)
    C = compose_dest(A, B)
    return mul!(C, A, B)
end
Base.:*(t1::AbstractTensorMap, t2::AbstractTensorMap) = compose(t1, t2)

Base.exp(t::AbstractTensorMap) = exponential(t)
function Base.:^(t::AbstractTensorMap, p::Integer)
    return p < 0 ? Base.power_by_squaring(inv(t), -p) : Base.power_by_squaring(t, p)
end

# Special purpose constructors
#------------------------------
Base.zero(t::AbstractTensorMap) = VectorInterface.zerovector(t)
function Base.one(t::AbstractTensorMap)
    domain(t) == codomain(t) ||
        throw(SectorMismatch("no identity if domain and codomain are different"))
    return one!(similar(t))
end
function one!(t::AbstractTensorMap)
    domain(t) == codomain(t) ||
        throw(SectorMismatch("no identity if domain and codomain are different"))
    foreachblock(blocks(t)) do _, (b,)
        one!(b)
        return nothing
    end
    return t
end

@doc """
    id([T::Type=Float64,] V::TensorSpace) -> TensorMap
    id!(t::AbstractTensorMap) -> AbstractTensorMap

Construct the identity endomorphism on space `V`, i.e. return a `t::TensorMap` with
`domain(t) == codomain(t) == V`, where either `scalartype(t) = T` if `T` is a `Number` type
or `storagetype(t) = T` if `T` is a `DenseVector` type.
""" id, id!

id(V::TensorSpace) = id(Float64, V)
function id(A::Type, V::TensorSpace{S}) where {S}
    W = V ← V
    N = length(codomain(W))
    dst = tensormaptype(S, N, N, A)(undef, W)
    return id!(dst)
end
const id! = one!

@doc """
    isomorphism([T::Type=Float64,] codomain::TensorSpace, domain::TensorSpace) -> TensorMap
    isomorphism([T::Type=Float64,] codomain ← domain) -> TensorMap
    isomorphism([T::Type=Float64,] domain → codomain) -> TensorMap
    isomorphism!(t::AbstractTensorMap) -> AbstractTensorMap

Construct a specific isomorphism between the codomain and the domain, i.e. return a
`t::TensorMap` where either `scalartype(t) = T` if `T` is a `Number` type or
`storagetype(t) = T` if `T` is a `DenseVector` type. If the spaces are not isomorphic, an
error will be thrown.

!!! note
    There is no canonical choice for a specific isomorphism, but the current choice is such
    that `isomorphism(cod, dom) == inv(isomorphism(dom, cod))`.

See also [`unitary`](@ref) when `InnerProductStyle(cod) === EuclideanInnerProduct()`.
""" isomorphism, isomorphism!

function isomorphism!(t::AbstractTensorMap)
    domain(t) ≅ codomain(t) ||
        throw(SpaceMismatch(lazy"domain and codomain are not isomorphic: $(space(t))"))
    foreachblock(blocks(t)) do _, (b,)
        one!(b)
        return nothing
    end
    return t
end

@doc """
    unitary([T::Type=Float64,] codomain::TensorSpace, domain::TensorSpace) -> TensorMap
    unitary([T::Type=Float64,] codomain ← domain) -> TensorMap
    unitary([T::Type=Float64,] domain → codomain) -> TensorMap
    unitary!(t::AbstractTensorMap) -> AbstractTensorMap

Construct a specific unitary morphism between the codomain and the domain, i.e. return a
`t::TensorMap` where either `scalartype(t) = T` if `T` is a `Number` type or
`storagetype(t) = T` if `T` is a `DenseVector` type. If the spaces are not isomorphic, or
the spacetype does not have a Euclidean inner product, an error will be thrown.

!!! note
    There is no canonical choice for a specific unitary, but the current choice is such that
    `unitary(cod, dom) == inv(unitary(dom, cod)) = adjoint(unitary(dom, cod))`.

See also [`isomorphism`](@ref) and [`isometry`](@ref).
""" unitary, unitary!

function unitary!(t::AbstractTensorMap)
    InnerProductStyle(t) === EuclideanInnerProduct() || throw_invalid_innerproduct(:unitary)
    return isomorphism!(t)
end

@doc """
    isometry([T::Type=Float64,] codomain::TensorSpace, domain::TensorSpace) -> TensorMap
    isometry([T::Type=Float64,] codomain ← domain) -> TensorMap
    isometry([T::Type=Float64,] domain → codomain) -> TensorMap
    isometry!(t::AbstractTensorMap) -> AbstractTensorMap

Construct a specific isometry between the codomain and the domain, i.e. return a
`t::TensorMap` where either `scalartype(t) = T` if `T` is a `Number` type or
`storagetype(t) = T` if `T` is a `DenseVector` type. The isometry `t` then satisfies
`t' * t = id(domain)` and `(t * t')^2 = t * t'`. If the spaces do not allow for such an 
isometric inclusion, an error will be thrown.

See also [`isomorphism`](@ref) and [`unitary`](@ref).
""" isometry, isometry!

function isometry!(t::AbstractTensorMap)
    InnerProductStyle(t) === EuclideanInnerProduct() ||
        throw_invalid_innerproduct(:isometry)
    domain(t) ≾ codomain(t) ||
        throw(SpaceMismatch(lazy"domain and codomain are not isometrically embeddable: $(space(t))"))
    foreachblock(blocks(t)) do _, (b,)
        one!(b)
        return nothing
    end
    return t
end

# expand methods with default arguments
for morphism in (:isomorphism, :unitary, :isometry)
    morphism! = Symbol(morphism, :!)
    @eval begin
        $morphism(V::TensorMapSpace) = $morphism(Float64, V)
        $morphism(codomain::TensorSpace, domain::TensorSpace) = $morphism(codomain ← domain)
        function $morphism(A::Type, codomain::TensorSpace, domain::TensorSpace)
            return $morphism(A, codomain ← domain)
        end
        function $morphism(A::Type, V::TensorMapSpace{S, N₁, N₂}) where {S, N₁, N₂}
            t = tensormaptype(S, N₁, N₂, A)(undef, V)
            return $morphism!(t)
        end
        $morphism(t::AbstractTensorMap) = $morphism!(similar(t))
    end
end

# Diagonal tensors
# ----------------
function LinearAlgebra.diag(t::AbstractTensorMap)
    return SectorDict(c => LinearAlgebra.diag(b) for (c, b) in blocks(t))
end
function LinearAlgebra.diagm(codom::VectorSpace, dom::VectorSpace, v::SectorDict)
    return TensorMap(
        SectorDict(
            c => LinearAlgebra.diagm(blockdim(codom, c), blockdim(dom, c), b)
                for (c, b) in v
        ), codom ← dom
    )
end
function LinearAlgebra.isdiag(t::AbstractTensorMap)
    return allblocks((_, (b,)) -> LinearAlgebra.isdiag(b), blocks(t))
end

# In-place methods
#------------------

# Copy, adjoint and fill:
function Base.copy!(tdst::AbstractTensorMap, tsrc::AbstractTensorMap)
    space(tdst) == space(tsrc) || throw(SpaceMismatch("$(space(tdst)) ≠ $(space(tsrc))"))
    foreachblock(blocks(tdst), blocks(tsrc)) do _, (bdst, bsrc)
        copy!(bdst, bsrc)
        return nothing
    end
    return tdst
end
function Base.copy!(tdst::TensorMap, tsrc::TensorMap)
    space(tdst) == space(tsrc) || throw(SpaceMismatch("$(space(tdst)) ≠ $(space(tsrc))"))
    copy!(tdst.data, tsrc.data)
    return tdst
end
function Base.fill!(t::AbstractTensorMap, value::Number)
    foreachblock(blocks(t)) do _, (b,)
        fill!(b, value)
        return nothing
    end
    return t
end
function Base.fill!(t::TensorMap, value::Number)
    fill!(t.data, value)
    return t
end
function LinearAlgebra.adjoint!(tdst::AbstractTensorMap, tsrc::AbstractTensorMap)
    InnerProductStyle(tdst) === EuclideanInnerProduct() ||
        throw_invalid_innerproduct(:adjoint!)
    space(tdst) == adjoint(space(tsrc)) ||
        throw(SpaceMismatch("$(space(tdst)) ≠ adjoint($(space(tsrc)))"))
    foreachblock(blocks(tdst), blocks(tsrc)) do _, (bdst, bsrc)
        adjoint!(StridedView(bdst), StridedView(bsrc))
        return nothing
    end
    return tdst
end

# Basic vector space methods: recycle VectorInterface implementation
function LinearAlgebra.rmul!(t::AbstractTensorMap, α::Number)
    return iszero(α) ? zerovector!(t) : scale!(t, α)
end
function LinearAlgebra.lmul!(α::Number, t::AbstractTensorMap)
    return iszero(α) ? zerovector!(t) : scale!(t, α)
end

function LinearAlgebra.mul!(t1::AbstractTensorMap, t2::AbstractTensorMap, α::Number)
    return scale!(t1, t2, α)
end
function LinearAlgebra.mul!(t1::AbstractTensorMap, α::Number, t2::AbstractTensorMap)
    return scale!(t1, t2, α)
end

# TODO: remove VectorInterface namespace when we renamed TensorKit.add!
function LinearAlgebra.axpy!(α::Number, t1::AbstractTensorMap, t2::AbstractTensorMap)
    return VectorInterface.add!(t2, t1, α)
end
function LinearAlgebra.axpby!(
        α::Number, t1::AbstractTensorMap, β::Number, t2::AbstractTensorMap
    )
    return VectorInterface.add!(t2, t1, α, β)
end

# inner product and norm only valid for spaces with Euclidean inner product
LinearAlgebra.dot(t1::AbstractTensorMap, t2::AbstractTensorMap) = inner(t1, t2)

function LinearAlgebra.norm(t::AbstractTensorMap, p::Real = 2)
    InnerProductStyle(t) === EuclideanInnerProduct() || throw_invalid_innerproduct(:norm)
    init = float(zero(real(scalartype(t))))
    return _norm(blocks(t), p, init)
end
function _norm(blockiter, p::Real, init::Number)
    if p == Inf
        return mapreduce(max, blockiter; init = init) do (c, b)
            return oftype(init, maximum(abs, b; init))
        end
    elseif p > 0 # finite positive p
        np = init
        for (c, b) in blockiter
            np += oftype(init, dim(c) * norm(b, p)^p)
        end
        return np^(inv(oftype(np, p)))
    else
        msg = "Norm with non-positive p is not defined for `AbstractTensorMap`"
        throw(ArgumentError(msg))
    end
end
function LinearAlgebra.norm(t::TensorMap, p::Real = 2)
    InnerProductStyle(t) === EuclideanInnerProduct() || throw_invalid_innerproduct(:norm)
    init = float(zero(real(scalartype(t))))
    # performance specialization:
    if FusionStyle(sectortype(t)) isa UniqueFusion
        return p == Inf ? maximum(abs, t.data; init) : norm(t.data, p)
    else
        return _norm(blocks(t), p, init)
    end
end

_default_rtol(t) = eps(real(float(scalartype(t)))) * min(dim(domain(t)), dim(codomain(t)))

function LinearAlgebra.rank(
        t::AbstractTensorMap;
        atol::Real = 0, rtol::Real = atol > 0 ? 0 : _default_rtol(t)
    )
    r = zero(dimscalartype(sectortype(t)))
    iszero(dim(t)) && return r
    S = MatrixAlgebraKit.svd_vals(t)
    tol = max(atol, rtol * maximum(parent(S)))
    for (c, b) in pairs(S)
        if !isempty(b)
            r += dim(c) * count(>(tol), b)
        end
    end
    return r
end

function LinearAlgebra.cond(t::AbstractTensorMap, p::Real = 2)
    if p == 2
        if dim(t) == 0
            domain(t) == codomain(t) ||
                throw(SpaceMismatch("`cond` requires domain and codomain to be the same"))
            return zero(real(float(scalartype(t))))
        end
        S = MatrixAlgebraKit.svd_vals(t)
        maxS = maximum(parent(S))
        minS = minimum(parent(S))
        return iszero(maxS) ? oftype(maxS, Inf) : (maxS / minS)
    else
        throw(ArgumentError("cond currently only defined for p=2"))
    end
end

# TensorMap trace
function LinearAlgebra.tr(t::AbstractTensorMap)
    domain(t) == codomain(t) ||
        throw(SpaceMismatch("Trace of a tensor only exist when domain == codomain"))
    s = zero(scalartype(t)) * zero(dimscalartype(sectortype(t)))
    return mapreduceblock((c, (b,)) -> dim(c) * tr(b), +, s, blocks(t))
end

# LinearAlgebra's BLAS wrappers do not accept `VectorInterface.One`/`Zero` before
# VectorInterface v0.7, e.g. `herk_wrapper!` (hit by `mul!(C, A, A')`) calls `isreal`.
_blasscalar(α::Number) = α
@static if !(One <: Real)
    _blasscalar(::One) = true
    _blasscalar(::Zero) = false
end

# TensorMap multiplication
function LinearAlgebra.mul!(
        tC::AbstractTensorMap, tA::AbstractTensorMap, tB::AbstractTensorMap, α = true, β = false
    )
    compose(space(tA), space(tB)) == space(tC) ||
        throw(SpaceMismatch(lazy"$(space(tC)) ≠ $(space(tA)) * $(space(tB))"))
    α, β = _blasscalar(α), _blasscalar(β)

    # `foreachsector` is a function barrier on the block iterators, which do not depend on the
    # number of indices, such that tensors of different ranks share the compiled block loop
    iterC, iterA, iterB = blocks(tC), blocks(tA), blocks(tB)
    @timeit_debug GLOBAL_TIMER "dense: matmul" begin
        foreachsector(iterC, iterA, iterB) do c, ((hasC, tokenC), (hasA, tokenA), (hasB, tokenB))
            hasC || return nothing
            C = gettokenvalue(iterC, tokenC)
            if hasA && hasB
                mul!(C, gettokenvalue(iterA, tokenA), gettokenvalue(iterB, tokenB), α, β)
            elseif iszero(β)
                # Overwrite even if C contains NaNs.
                zerovector!(C)
            elseif !isone(β)
                scale!(C, β)
            end
            return nothing
        end
    end
    return tC
end

# TODO: consider spawning threads for different blocks, support backends

# TensorMap inverse
function Base.inv(t::AbstractTensorMap)
    cod = codomain(t)
    dom = domain(t)
    cod ≅ dom ||
        throw(SpaceMismatch("codomain $cod and domain $dom are not isomorphic: no inverse"))
    T = float(scalartype(t))
    tinv = similar(t, T, dom ← cod)
    foreachblock(blocks(t), blocks(tinv)) do _, (b, binv)
        ldiv!(lu(b), one!(binv))
        return nothing
    end
    return tinv
end
function LinearAlgebra.pinv(t::AbstractTensorMap; kwargs...)
    T = float(scalartype(t))
    tpinv = similar(t, T, domain(t) ← codomain(t))
    # TODO: fix so that `rtol` used total tensor norm instead of per block
    foreachblock(blocks(t), blocks(tpinv)) do _, (b, bpinv)
        copy!(bpinv, pinv(b; kwargs...))
        return nothing
    end
    return tpinv
end
function Base.:(\)(t1::AbstractTensorMap, t2::AbstractTensorMap)
    codomain(t1) == codomain(t2) ||
        throw(SpaceMismatch("non-matching codomains in t1 \\ t2"))

    T = float(promote_type(scalartype(t1), scalartype(t2)))
    t = similar(t1, T, domain(t1) ← domain(t2))
    _solve_blocks!(\, blocks(t), blocks(t1), blocks(t2))
    return t
end
function Base.:(/)(t1::AbstractTensorMap, t2::AbstractTensorMap)
    domain(t1) == domain(t2) ||
        throw(SpaceMismatch("non-matching domains in t1 / t2"))
    T = float(promote_type(scalartype(t1), scalartype(t2)))
    t = similar(t1, T, codomain(t1) ← codomain(t2))
    _solve_blocks!(/, blocks(t), blocks(t1), blocks(t2))
    return t
end
# `t1` has a block for a sector `c` of `t` if and only if `t2` has one; if not, the blocks of `t1`
# and `t2` are empty, `0 × n` and `0 × m` (for `\\`), and the solution vanishes
function _solve_blocks!(op, blocks, blocks1, blocks2)
    foreachsector(blocks, blocks1, blocks2) do c, ((has, token), (has1, token1), (_, token2))
        has || return nothing
        b = gettokenvalue(blocks, token)
        if has1
            copy!(b, op(gettokenvalue(blocks1, token1), gettokenvalue(blocks2, token2)))
        else
            zerovector!(b)
        end
        return nothing
    end
    return nothing
end

@deprecate exp!(t) exponential!(t)

# Sylvester equation with TensorMap objects:
function LinearAlgebra.sylvester(A::AbstractTensorMap, B::AbstractTensorMap, C::AbstractTensorMap)
    (codomain(A) == domain(A) == codomain(C) && codomain(B) == domain(B) == domain(C)) ||
        throw(SpaceMismatch())
    cod = domain(A)
    dom = codomain(B)
    T = float(promote_type(scalartype(A), scalartype(B), scalartype(C)))
    t = similar(C, T, cod ← dom)
    # `A` and `B` can have blocks for sectors that `t` and `C` do not have
    tblocks, Ablocks, Bblocks, Cblocks = blocks(t), blocks(A), blocks(B), blocks(C)
    foreachsector(tblocks, Ablocks, Bblocks, Cblocks) do c, ((has, token), tokA, tokB, tokC)
        has || return nothing
        a, bb, cc = _gettokenvalues(c, (Ablocks, Bblocks, Cblocks), (tokA, tokB, tokC))
        copy!(gettokenvalue(tblocks, token), sylvester(a, bb, cc))
        return nothing
    end
    return t
end

# functions that map ℝ to (a subset of) ℝ
for f in (:cos, :sin, :tan, :cot, :cosh, :sinh, :tanh, :coth, :atan, :acot, :asinh)
    sf = string(f)
    @eval function Base.$f(t::AbstractTensorMap)
        domain(t) == codomain(t) ||
            throw(SpaceMismatch("`$($sf)` of a tensor only exist when domain == codomain"))
        T = float(scalartype(t))
        tf = similar(t, T)
        foreachblock(blocks(t), blocks(tf)) do _, (b, bf)
            fb = MatrixAlgebraKit.$f(b)
            copy!(bf, T <: Real ? real(fb) : fb)
            return nothing
        end
        return tf
    end
end
# functions that don't map ℝ to (a subset of) ℝ
for f in (:sqrt, :log, :asin, :acos, :acosh, :atanh, :acoth)
    sf = string(f)
    @eval function Base.$f(t::AbstractTensorMap)
        domain(t) == codomain(t) ||
            throw(SpaceMismatch("`$($sf)` of a tensor only exist when domain == codomain"))
        T = complex(float(scalartype(t)))
        tf = similar(t, T)
        foreachblock(blocks(t), blocks(tf)) do _, (b, bf)
            copy!(bf, $f(b))
            return nothing
        end
        return tf
    end
end

"""
    catdomain(t1::AbstractTensorMap{<:Any, S, N₁, 1}, t2::AbstractTensorMap{<:Any, S, N₁, 1}) where {S, N₁}

Given two tensors that share the same codomain, and whose domain is a single
`ElementarySpace` (rank 1) with matching duality, return a new tensor `t` with that
same codomain and domain `V = domain(t1) ⊕ domain(t2)` — the tensor-map analogue of
`hcat`.

Throws a `SpaceMismatch` if the codomains don't match, or if `domain(t1)` and
`domain(t2)` have different duality (i.e. one is dual and the other isn't) — a direct
sum is only meaningful between spaces of matching duality.

See also [`catcodomain`](@ref).

# Examples
```jldoctest
julia> t1 = randn(ComplexF64, ℂ^2 ← ℂ^3);

julia> t2 = randn(ComplexF64, ℂ^2 ← ℂ^4);

julia> t3 = catdomain(t1, t2);

julia> only(domain(t3)) == only(domain(t1)) ⊕ only(domain(t2))
true
```
"""
function catdomain(t1::AbstractTensorMap{<:Any, S, N₁, 1}, t2::AbstractTensorMap{<:Any, S, N₁, 1}) where {S, N₁}
    codomain(t1) == codomain(t2) ||
        throw(
        SpaceMismatch("codomains of tensors to concatenate must match:\n$(codomain(t1)) ≠ $(codomain(t2))")
    )
    V1, = domain(t1)
    V2, = domain(t2)
    isdual(V1) == isdual(V2) ||
        throw(SpaceMismatch("cannot horizontally concatenate tensors whose domain has non-matching duality"))

    V = V1 ⊕ V2
    T = promote_type(scalartype(t1), scalartype(t2))
    t = similar(t1, T, codomain(t1) ← V)
    _cat_blocks!(blocks(t), blocks(t1), blocks(t2), Val(2))
    return t
end

"""
    catcodomain(t1::AbstractTensorMap{<:Any, S, 1, N₂}, t2::AbstractTensorMap{<:Any, S, 1, N₂}) where {S, N₂}

Given two tensors that share the same domain, and whose codomain is a single
`ElementarySpace` (rank 1) with matching duality, return a new tensor `t` with that
same domain and codomain `V = codomain(t1) ⊕ codomain(t2)` — the tensor-map analogue
of `vcat`.

Throws a `SpaceMismatch` if the domains don't match, or if `codomain(t1)` and
`codomain(t2)` have different duality (i.e. one is dual and the other isn't) — a
direct sum is only meaningful between spaces of matching duality.

See also [`catdomain`](@ref).

# Examples
```jldoctest
julia> t1 = randn(ComplexF64, ℂ^2 ← ℂ^3);

julia> t2 = randn(ComplexF64, ℂ^4 ← ℂ^3);

julia> t3 = catcodomain(t1, t2);

julia> only(codomain(t3)) == only(codomain(t1)) ⊕ only(codomain(t2))
true
```
"""
function catcodomain(t1::AbstractTensorMap{<:Any, S, 1, N₂}, t2::AbstractTensorMap{<:Any, S, 1, N₂}) where {S, N₂}
    domain(t1) == domain(t2) ||
        throw(SpaceMismatch("domains of tensors to concatenate must match:\n$(domain(t1)) ≠ $(domain(t2))"))
    V1, = codomain(t1)
    V2, = codomain(t2)
    isdual(V1) == isdual(V2) ||
        throw(SpaceMismatch("cannot vertically concatenate tensors whose codomain has non-matching duality"))

    V = V1 ⊕ V2
    T = promote_type(scalartype(t1), scalartype(t2))
    t = similar(t1, T, V ← domain(t1))
    _cat_blocks!(blocks(t), blocks(t1), blocks(t2), Val(1))
    return t
end

# copy the block of `iter` with lookup result `(found, token)` into `b` along dimension `d`, after
# the first `n` slices, and return the number of slices filled
function _cat_block!(b, d::Val, n::Int, iter, (found, token))
    found || return n
    bi = gettokenvalue(iter, token)
    m = size(bi, _valdim(d))
    _catslice(b, d, n .+ (1:m)) .= bi
    return n + m
end
_valdim(::Val{d}) where {d} = d
_catslice(b, ::Val{1}, r) = view(b, r, :)
_catslice(b, ::Val{2}, r) = view(b, :, r)
# concatenate the blocks of `t1` and `t2` along dimension `d`; `t1` or `t2` has no block for a
# sector `c` of `t` if its concatenated space does not contain `c`
function _cat_blocks!(blocks, blocks1, blocks2, d::Val)
    foreachsector(blocks, blocks1, blocks2) do c, ((has, token), tok1, tok2)
        has || return nothing
        b = gettokenvalue(blocks, token)
        n = _cat_block!(b, d, 0, blocks1, tok1)
        _cat_block!(b, d, n, blocks2, tok2)
        return nothing
    end
    return nothing
end

"""
    absorb(tdst::AbstractTensorMap, tsrc::AbstractTensorMap)
    absorb!(tdst::AbstactTensorMap, tsrc::AbstractTensorMap)

Absorb the contents of `tsrc` into `tdst`, which may have different sizes of data.
This is equivalent to the following operation on dense arrays, but also works for symmetric
tensors. Note also that this only overwrites the regions that are shared, and will do
nothing on the ones that are not, so it is up to the user to properly initialize the
destination.

```julia
sub_axes = map((x, y) -> 1:min(x, y), size(tdst), size(tsrc))
tdst[sub_axes...] .= tsrc[sub_axes...]
```
"""
absorb(tdst::AbstractTensorMap, tsrc::AbstractTensorMap) = absorb!(copy(tdst), tsrc)
function absorb!(tdst::AbstractTensorMap, tsrc::AbstractTensorMap)
    numin(tdst) == numin(tsrc) && numout(tdst) == numout(tsrc) ||
        throw(IndexError("Incompatible number of indices for source and destination"))
    S = check_spacetype(tdst, tsrc)
    dom = mapreduce(infimum, ⊗, domain(tdst), domain(tsrc); init = one(S))
    cod = mapreduce(infimum, ⊗, codomain(tdst), codomain(tsrc); init = one(S))
    for (f1, f2) in fusiontrees(cod ← dom)
        @inbounds data_dst = tdst[f1, f2]
        @inbounds data_src = tsrc[f1, f2]
        sub_axes = map(Base.OneTo ∘ min, size(data_dst), size(data_src))
        data_dst[sub_axes...] .= data_src[sub_axes...]
    end
    return tdst
end

# tensor product of tensors
"""
    ⊗(t1::AbstractTensorMap, t2::AbstractTensorMap, ...) -> TensorMap
    otimes(t1::AbstractTensorMap, t2::AbstractTensorMap, ...) -> TensorMap

Compute the tensor product between two `AbstractTensorMap` instances, which results in a
new `TensorMap` instance whose codomain is `codomain(t1) ⊗ codomain(t2)` and whose domain
is `domain(t1) ⊗ domain(t2)`.
"""
function ⊗(A::AbstractTensorMap, B::AbstractTensorMap)
    check_spacetype(A, B)

    # index tuples for the blockwise tensor product
    pA = ((codomainind(A)..., domainind(A)...), ())
    pB = ((), (codomainind(B)..., domainind(B)...))
    NA = numind(A)
    pAB = (
        (codomainind(A)..., (codomainind(B) .+ NA)...),
        (domainind(A)..., (domainind(B) .+ NA)...),
    )
    # note that we don't use `tensoralloc_contract`: its intermediate spaces are not
    # cyclically ordered, which is not allowed for `GenericUnit` sectors
    TC = TO.promote_contract(scalartype(A), scalartype(B))
    TTC = TO.tensorcontract_type(TC, A, pA, false, B, pB, false, pAB)
    structure = (codomain(A) ⊗ codomain(B)) ← (domain(A) ⊗ domain(B))
    C = TO.tensoralloc(TTC, structure, Val(false))
    zerovector!(C)

    # implement tensor product
    for (f1l, f1r) in fusiontrees(A)
        @inbounds a = A[f1l, f1r]
        for (f2l, f2r) in fusiontrees(B)
            @inbounds b = B[f2l, f2r]
            c1 = f1l.coupled # = f1r.coupled
            c2 = f2l.coupled # = f2r.coupled
            for c in c1 ⊗ c2, μ in 1:Nsymbol(c1, c2, c)
                for (fl, coeff1) in merge(f1l, f2l, c, μ)
                    for (fr, coeff2) in merge(f1r, f2r, c, μ)
                        TO.tensorcontract!(
                            C[fl, fr],
                            A[f1l, f1r], pA, false,
                            B[f2l, f2r], pB, false,
                            pAB,
                            coeff1 * conj(coeff2), One()
                        )
                    end
                end
            end
        end
    end
    return C
end

# deligne product of tensors
function ⊠(t1::AbstractTensorMap, t2::AbstractTensorMap)
    S1 = spacetype(t1)
    I1 = sectortype(S1)
    S2 = spacetype(t2)
    I2 = sectortype(S2)
    codom1 = codomain(t1) ⊠ one(S2)
    dom1 = domain(t1) ⊠ one(S2)
    t1′ = similar(t1, codom1 ← dom1)
    for (c, b) in blocks(t1)
        copy!(block(t1′, c ⊠ unit(I2)), b)
    end
    codom2 = one(S1) ⊠ codomain(t2)
    dom2 = one(S1) ⊠ domain(t2)
    t2′ = similar(t2, codom2 ← dom2)
    for (c, b) in blocks(t2)
        copy!(block(t2′, unit(I1) ⊠ c), b)
    end
    return t1′ ⊗ t2′
end
