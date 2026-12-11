# Implement full TensorOperations.jl interface
#----------------------------------------------
TO.tensorstructure(t::AbstractTensorMap) = space(t)
function TO.tensorstructure(t::AbstractTensorMap, iA::Int, conjA::Bool)
    return !conjA ? space(t, iA) : conj(space(t, iA))
end

function TO.tensoralloc(
        ::Type{TT}, structure::TensorMapSpace, istemp::Val, allocator = TO.DefaultAllocator()
    ) where {TT <: AbstractTensorMap}
    A = storagetype(TT)
    data = TO.tensoralloc(A, dim(structure), istemp, allocator)
    TT′ = tensormaptype(spacetype(structure), numout(structure), numin(structure), typeof(data))
    return TT′(data, structure)
end

function TO.tensorfree!(t::TensorMap, allocator = TO.DefaultAllocator())
    TO.tensorfree!(t.data, allocator)
    return nothing
end

TO.tensorscalar(t::AbstractTensorMap) = scalar(t)

function _canonicalize(
        p::Index2Tuple{N₁, N₂}, ::AbstractTensorMap{<:IndexSpace, N₁, N₂}
    ) where {N₁, N₂}
    return p
end
_canonicalize(p::Index2Tuple, t::AbstractTensorMap) = _canonicalize(linearize(p), t)
function _canonicalize(p::IndexTuple, t::AbstractTensorMap)
    p₁ = TupleTools.getindices(p, codomainind(t))
    p₂ = TupleTools.getindices(p, domainind(t))
    return (p₁, p₂)
end

# Whether a tensor can be viewed as a single contiguous array, such that
# the fusiontree machinery and act directly on the `t[]` view.
has_array_view(t) = has_array_view(typeof(t))
has_array_view(::Type) = false
has_array_view(::Type{T}) where {T <: TensorMap} = sectortype(T) === Trivial
has_array_view(::Type{T}) where {T <: AdjointTensorMap} = has_array_view(parenttype(T))

# tensoradd!
function TO.tensoradd!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool,
        α::Number, β::Number,
        backend, allocator
    )
    tdst, tsrc, p, _, conjA′, α′, β′ = unwrap_adjoints(C, A, _canonicalize(pA, C), nothing, conjA, α, β)
    _braid!(tdst, tsrc, p, conjA′, allind(tsrc), _notwist(tdst), α′, β′, backend, allocator)
    return C
end

function TO.tensoradd_type(
        TC, A::AbstractTensorMap, ::Index2Tuple{N₁, N₂}, ::Bool
    ) where {N₁, N₂}
    M = similarstoragetype(A, promote_permute(TC, sectortype(A)))
    return tensormaptype(spacetype(A), N₁, N₂, M)
end

function TO.tensoradd_structure(
        A::AbstractTensorMap, pA::Index2Tuple{N₁, N₂}, conjA::Bool
    ) where {N₁, N₂}
    if !conjA
        # don't use `permute` as this is also used when indices are traced
        return select(space(A), pA)
    else
        return TO.tensoradd_structure(adjoint(A), adjointtensorindices(A, pA), false)
    end
end

# tensortrace!
function TO.tensortrace!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, p::Index2Tuple, q::Index2Tuple,
        conjA::Bool,
        α::Number, β::Number, backend, allocator
    )
    if conjA
        A′ = adjoint(A)
        p′ = adjointtensorindices(A, _canonicalize(p, C))
        q′ = adjointtensorindices(A, q)
        trace_permute!(C, A′, p′, q′, α, β, backend)
    else
        trace_permute!(C, A, _canonicalize(p, C), q, α, β, backend)
    end
    return C
end

# tensorcontract!
function spacecheck_contract(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool,
        B::AbstractTensorMap, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple
    )
    return spacecheck_contract(space(C), space(A), pA, conjA, space(B), pB, conjB, pAB)
end
@noinline function spacecheck_contract(
        VC::TensorMapSpace,
        VA::TensorMapSpace, pA::Index2Tuple, conjA::Bool,
        VB::TensorMapSpace, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple
    )
    check_spacetype(VC, VA, VB)
    TO.tensorcontract(VA, pA, conjA, VB, pB, conjB, pAB) == VC ||
        throw(
        SpaceMismatch(
            lazy"""
            incompatible spaces for `tensorcontract(VA, $pA, $conjA, VB, $pB, $conjB, $pAB) -> VC`
            VA = $VA
            VB = $VB
            VC = $VC
            """
        )
    )
    return nothing
end

function TO.tensorcontract!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool,
        B::AbstractTensorMap, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple, α::Number, β::Number,
        backend, allocator
    )
    pAB′ = _canonicalize(pAB, C)
    @boundscheck spacecheck_contract(C, A, pA, conjA, B, pB, conjB, pAB′)
    if all(has_array_view, (C, A, B))
        TO.tensorcontract!(C[], A[], pA, conjA, B[], pB, conjB, pAB′, α, β, backend, allocator)
        return C
    end
    # adjoints are absorbed into the conjugation flags, which are passed down as values, such that
    # the contraction is compiled once for all four combinations
    A′, pA′, _, conjA′ = _unwrap_source(A, pA, nothing, conjA)
    B′, pB′, _, conjB′ = _unwrap_source(B, pB, nothing, conjB)
    contract!(C, A′, pA′, conjA′, B′, pB′, conjB′, pAB′, α, β, backend, allocator)
    return C
end

function TO.tensorcontract_type(
        TC,
        A::AbstractTensorMap, ::Index2Tuple, ::Bool,
        B::AbstractTensorMap, ::Index2Tuple, ::Bool,
        ::Index2Tuple{N₁, N₂}
    ) where {N₁, N₂}
    S = check_spacetype(A, B)
    M = promote_storagetype(promote_permute(TC, sectortype(S)), A, B)
    return tensormaptype(S, N₁, N₂, M)
end

function TO.tensorcontract_structure(
        A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool,
        B::AbstractTensorMap, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple{N₁, N₂}
    ) where {N₁, N₂}
    sA = TO.tensoradd_structure(A, pA, conjA)
    sB = TO.tensoradd_structure(B, pB, conjB)
    return permute(compose(sA, sB), pAB)
end

function TO.checkcontractible(
        tA::AbstractTensorMap, iA::Int, conjA::Bool,
        tB::AbstractTensorMap, iB::Int, conjB::Bool,
        label
    )
    sA = TO.tensorstructure(tA, iA, conjA)'
    sB = TO.tensorstructure(tB, iB, conjB)
    sA == sB ||
        throw(SpaceMismatch("incompatible spaces for $label: $sA ≠ $sB"))
    return nothing
end

TO.tensorcost(t::AbstractTensorMap, i::Int) = dim(space(t, i))

#----------------
# IMPLEMENTATONS
#----------------

# Trace implementation
#----------------------
"""
    trace_permute!(tdst::AbstractTensorMap, tsrc::AbstractTensorMap,
                   (p₁, p₂)::Index2Tuple, (q₁, q₂)::Index2Tuple,
                   α::Number, β::Number, backend = TO.DefaultBackend())

Return the updated `tdst`, which is the result of adding `α * tsrc` to `tdst` after permuting
the indices of `tsrc` according to `(p₁, p₂)` and furthermore tracing the indices in `q₁` and `q₂`.
"""
function trace_permute!(
        tdst::AbstractTensorMap,
        tsrc::AbstractTensorMap, (p₁, p₂)::Index2Tuple, (q₁, q₂)::Index2Tuple,
        α::Number, β::Number, backend = TO.DefaultBackend()
    )
    # some input checks
    S = check_spacetype(tdst, tsrc)
    I = sectortype(S)
    if !(BraidingStyle(I) isa SymmetricBraiding)
        throw(SectorMismatch("only tensors with symmetric braiding rules can be contracted; try `@planar` instead"))
    end
    (N₃ = length(q₁)) == length(q₂) ||
        throw(IndexError("number of trace indices does not match"))

    N₁, N₂ = length(p₁), length(p₂)

    @boundscheck begin
        space(tdst) == select(space(tsrc), (p₁, p₂)) ||
            throw(SpaceMismatch("trace: tsrc = $(codomain(tsrc))←$(domain(tsrc)),
                    tdst = $(codomain(tdst))←$(domain(tdst)), p₁ = $(p₁), p₂ = $(p₂)"))
        all(i -> space(tsrc, q₁[i]) == dual(space(tsrc, q₂[i])), 1:N₃) ||
            throw(SpaceMismatch("trace: tsrc = $(codomain(tsrc))←$(domain(tsrc)),
                    q₁ = $(q₁), q₂ = $(q₂)"))
    end

    @timeit_debug GLOBAL_TIMER "trace_permute!" begin
        if all(has_array_view, (tdst, tsrc))
            TO.tensortrace!(tdst[], tsrc[], (p₁, p₂), (q₁, q₂), false, α, β, backend)
        else
            _trace_permute!(FusionStyle(I), tdst, tsrc, (p₁, p₂), (q₁, q₂), α, β, backend)
        end
    end

    return tdst
end

function _trace_permute!(
        ::UniqueFusion, tdst::AbstractTensorMap, tsrc::AbstractTensorMap,
        (p₁, p₂), (q₁, q₂), α, β, backend
    )
    scale!(tdst, β)
    r₁, r₂ = (p₁..., q₁...), (p₂..., q₂...)
    N₁, N₂ = length(p₁), length(p₂)

    @timeit_debug GLOBAL_TIMER "dense: trace" for (f₁, f₂) in fusiontrees(tsrc)
        (f₁′, f₂′), coeff = permute((f₁, f₂), (r₁, r₂))
        f₁′′, g₁ = split(f₁′, N₁)
        f₂′′, g₂ = split(f₂′, N₂)
        g₁ == g₂ || continue
        coeff *= dim(g₁.coupled) / dim(g₁.uncoupled[1])
        for i in 2:length(g₁.uncoupled)
            if !(g₁.isdual[i])
                coeff *= twist(g₁.uncoupled[i])
            end
        end
        C = tdst[f₁′′, f₂′′]
        A = tsrc[f₁, f₂]
        α′ = α * coeff
        TO.tensortrace!(C, A, (p₁, p₂), (q₁, q₂), false, α′, One(), backend)
    end

    return tdst
end

function _trace_permute!(
        ::FusionStyle, tdst::AbstractTensorMap, tsrc::AbstractTensorMap,
        (p₁, p₂), (q₁, q₂), α, β, backend
    )
    scale!(tdst, β)
    r₁, r₂ = (p₁..., q₁...), (p₂..., q₂...)
    N₁, N₂ = length(p₁), length(p₂)

    for src in fusionblocks(tsrc)
        dst, U = permute(src, (r₁, r₂))
        @timeit_debug GLOBAL_TIMER "dense: trace" for (i, (f₁, f₂)) in enumerate(fusiontrees(src))
            for (j, (f₁′, f₂′)) in enumerate(fusiontrees(dst))
                coeff = U[j, i]
                iszero(coeff) && continue
                f₁′′, g₁ = split(f₁′, N₁)
                f₂′′, g₂ = split(f₂′, N₂)
                g₁ == g₂ || continue
                coeff *= dim(g₁.coupled) / dim(g₁.uncoupled[1])
                for i in 2:length(g₁.uncoupled)
                    if !(g₁.isdual[i])
                        coeff *= twist(g₁.uncoupled[i])
                    end
                end
                C = tdst[f₁′′, f₂′′]
                A = tsrc[f₁, f₂]
                α′ = α * coeff
                TO.tensortrace!(C, A, (p₁, p₂), (q₁, q₂), false, α′, One(), backend)
            end
        end
    end

    return tdst
end

# Contract implementation
#-------------------------
# TODO: contraction with either A or B a rank (1, 1) tensor does not require to
# permute the fusion tree and should therefore be special cased. This will speed
# up MPS algorithms
""" 
    contract!(C::AbstractTensorMap,
              A::AbstractTensorMap, (oindA, cindA)::Index2Tuple,
              B::AbstractTensorMap, (cindB, oindB)::Index2Tuple,
              (p₁, p₂)::Index2Tuple,
              α::Number, β::Number,
              backend, allocator)

Return the updated `C`, which is the result of adding `α * A * B` to `C` after permuting
the indices of `A` and `B` according to `(oindA, cindA)` and `(cindB, oindB)` respectively.
"""
function contract!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple,
        B::AbstractTensorMap, pB::Index2Tuple,
        pAB::Index2Tuple, α::Number, β::Number,
        backend, allocator
    )
    A′, pA′, _, conjA = _unwrap_source(A, pA, nothing, false)
    B′, pB′, _, conjB = _unwrap_source(B, pB, nothing, false)
    return contract!(C, A′, pA′, conjA, B′, pB′, conjB, pAB, α, β, backend, allocator)
end
# as above, with `conjA ? conj(A) : A` and `conjB ? conj(B) : B`, as in `TO.tensorcontract!`
function contract!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool,
        B::AbstractTensorMap, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple, α::Number, β::Number,
        backend, allocator
    )
    length(pA[2]) == length(pB[1]) ||
        throw(IndexError("number of contracted indices does not match"))

    @timeit_debug GLOBAL_TIMER "contract!" begin
        # find optimal contraction scheme by checking the following options:
        # - sorting the contracted inds of A or B to avoid permutations
        # - contracting B with A instead to avoid permutations
        pA′, pB′, pA″, pB″, pAB′ = _contract_candidates(pA, pB, pAB)

        # dims are permutation-invariant, so compute them once here rather than in every memcost call
        dA, dB, dC = dim(A), dim(B), dim(C)

        # keep order A en B, check possibilities for cind
        memcost1 = _contract_memcost(dA, dB, dC, C, A, pA′, conjA, B, pB′, conjB, pAB)
        memcost2 = _contract_memcost(dA, dB, dC, C, A, pA″, conjA, B, pB″, conjB, pAB)

        # reverse order A en B, check possibilities for cind
        memcost3 = _contract_memcost(dB, dA, dC, C, B, reverse(pB′), conjB, A, reverse(pA′), conjA, pAB′)
        memcost4 = _contract_memcost(dB, dA, dC, C, B, reverse(pB″), conjB, A, reverse(pA″), conjA, pAB′)

        return if min(memcost1, memcost2) <= min(memcost3, memcost4)
            if memcost1 <= memcost2
                return blas_contract!(C, A, pA′, conjA, B, pB′, conjB, pAB, α, β, backend, allocator)
            else
                return blas_contract!(C, A, pA″, conjA, B, pB″, conjB, pAB, α, β, backend, allocator)
            end
        else
            if memcost3 <= memcost4
                return blas_contract!(C, B, reverse(pB′), conjB, A, reverse(pA′), conjA, pAB′, α, β, backend, allocator)
            else
                return blas_contract!(C, B, reverse(pB″), conjB, A, reverse(pA″), conjA, pAB′, α, β, backend, allocator)
            end
        end
    end
end

# @noinline to avoid specialization
@noinline function _contract_candidates(pA::Index2Tuple, pB::Index2Tuple, pAB::Index2Tuple)
    N₁, N₂ = length(pA[1]), length(pB[2])

    qA = TupleTools.sortperm(pA[2])
    pA′ = Base.setindex(pA, TupleTools.getindices(pA[2], qA), 2)
    pB′ = Base.setindex(pB, TupleTools.getindices(pB[1], qA), 1)

    qB = TupleTools.sortperm(pB[1])
    pA″ = Base.setindex(pA, TupleTools.getindices(pA[2], qB), 2)
    pB″ = Base.setindex(pB, TupleTools.getindices(pB[1], qB), 1)

    pAB′ = (
        map(n -> ifelse(n > N₁, n - N₁, n + N₂), pAB[1]),
        map(n -> ifelse(n > N₁, n - N₁, n + N₂), pAB[2]),
    )
    return pA′, pB′, pA″, pB″, pAB′
end

function _contract_memcost(dimA, dimB, dimC, C, A, pA, conjA, B, pB, conjB, pAB)
    ipAB = TO.oindABinC(pAB, pA, pB)
    return dimA * !_isblascontractable(C, A, pA, conjA) + dimB * !_isblascontractable(C, B, pB, conjB) +
        dimC * !TO.isblasdestination(C, ipAB)
end

# whether `conjA ? conj(A) : A`, permuted by `pA`, can be multiplied into `C` without a copy: for
# `conj(A)`, it is then the adjoint of a permutation of `A` that shares its data
function _isblascontractable(C, A, pA, conjA::Bool)
    scalartype(A) === scalartype(C) || return false
    return conjA ? TO.isblascontractable(A, (pA[2], pA[1])) : TO.isblascontractable(A, pA)
end

function TO.isblascontractable(A::AbstractTensorMap, pA::Index2Tuple)
    return scalartype(A) <: LinearAlgebra.BlasFloat && has_shared_permute(A, pA)
end
function TO.isblasdestination(A::AbstractTensorMap, ipAB::Index2Tuple)
    return scalartype(A) <: LinearAlgebra.BlasFloat && has_shared_permute(A, ipAB)
end

# `tdst = twist(permute(tsrc, p), twistmask)`, with the twist folded into the coefficients of the permutation
function permute_twist!(tdst::AbstractTensorMap, tsrc::AbstractTensorMap, p::Index2Tuple, twistmask, backend, allocator)
    return permute_twist!(tdst, tsrc, p, false, twistmask, backend, allocator)
end
function permute_twist!(
        tdst::AbstractTensorMap, tsrc::AbstractTensorMap, p::Index2Tuple, conjsrc::Bool, twistmask, backend, allocator
    )
    tsrc′, p′, _, conjsrc′ = _unwrap_source(tsrc, p, nothing, conjsrc)
    return _braid!(tdst, tsrc′, p′, conjsrc′, allind(tsrc′), twistmask, One(), Zero(), backend, allocator)
end

# fermionic contractions need a twist of the contracted legs of either `A` or `B`:
# twist the one that is copied anyway, or the smallest if neither or both are copied
function contraction_twistmasks(A, pA, B, pB, conjB::Bool, copyA, copyB)
    twists = map(i -> isdual(conjB ? dual(space(B, i)) : space(B, i)), pB[1])
    notwistA, notwistB = map(Returns(false), linearize(pA)), map(Returns(false), linearize(pB))
    (BraidingStyle(sectortype(B)) isa Fermionic && any(twists)) || return notwistA, notwistB
    twistA = copyA ⊻ copyB ? copyA : dim(A) < dim(B)
    return twistA ? ((map(Returns(false), pA[1])..., twists...), notwistB) :
        (notwistA, (twists..., map(Returns(false), pB[2])...))
end

function blas_contract!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple,
        B::AbstractTensorMap, pB::Index2Tuple,
        pAB::Index2Tuple, α, β,
        backend, allocator
    )
    A′, pA′, _, conjA = _unwrap_source(A, pA, nothing, false)
    B′, pB′, _, conjB = _unwrap_source(B, pB, nothing, false)
    return blas_contract!(C, A′, pA′, conjA, B′, pB′, conjB, pAB, α, β, backend, allocator)
end
function blas_contract!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool,
        B::AbstractTensorMap, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple, α, β,
        backend, allocator
    )
    bstyle = BraidingStyle(sectortype(C))
    bstyle isa SymmetricBraiding ||
        throw(SectorMismatch("only tensors with symmetric braiding rules can be contracted; try `@planar` instead"))
    TC = scalartype(C)

    # check which tensors have to be permuted/copied
    copyA = !_isblascontractable(C, A, pA, conjA)
    copyB = !_isblascontractable(C, B, pB, conjB)

    twistmaskA, twistmaskB = contraction_twistmasks(A, pA, B, pB, conjB, copyA, copyB)
    copyA |= any(twistmaskA)
    copyB |= any(twistmaskB)

    # with only `TensorMap`s, `mul!` is replaced by its block loop, which takes the adjoints as flags
    blockwise = Val(C isa TensorMap && A isa TensorMap && B isa TensorMap)

    cp = TO.allocator_checkpoint!(allocator)
    # Bring A in the correct form for BLAS contraction: a copy, or a permutation of `A` that shares its
    # data, which enters as its adjoint for `conj(A)`
    if copyA
        Anew = @timeit_debug GLOBAL_TIMER "alloc: buffers" TO.tensoralloc_add(TC, A, pA, conjA, Val(true), allocator)
        permute_twist!(Anew, A, pA, conjA, twistmaskA, backend, allocator)
        opA, adjA = _muloperand(Anew, false, blockwise)
    else
        opA, adjA = conjA ? _muloperand(permute(A, (pA[2], pA[1])), true, blockwise) :
            _muloperand(permute(A, pA), false, blockwise)
    end

    # Bring B in the correct form for BLAS contraction
    if copyB
        Bnew = @timeit_debug GLOBAL_TIMER "alloc: buffers" TO.tensoralloc_add(TC, B, pB, conjB, Val(true), allocator)
        permute_twist!(Bnew, B, pB, conjB, twistmaskB, backend, allocator)
        opB, adjB = _muloperand(Bnew, false, blockwise)
    else
        opB, adjB = conjB ? _muloperand(permute(B, (pB[2], pB[1])), true, blockwise) :
            _muloperand(permute(B, pB), false, blockwise)
    end

    # Bring C in the correct form for BLAS contraction
    ipAB = TO.oindABinC(pAB, _trivialperm(pA), _trivialperm(pB))
    copyC = !TO.isblasdestination(C, ipAB)

    if copyC
        Cnew = @timeit_debug GLOBAL_TIMER "alloc: buffers" TO.tensoralloc_add(TC, C, ipAB, false, Val(true), allocator)
        _mul_adj!(Cnew, opA, adjA, opB, adjB, true, false)
        TO.tensoradd!(C, Cnew, pAB, false, α, β, backend, allocator)
        TO.tensorfree!(Cnew, allocator)
    else
        Cnew = permute(C, ipAB)
        _mul_adj!(Cnew, opA, adjA, opB, adjB, α, β)
    end

    copyA && TO.tensorfree!(Anew, allocator)
    copyB && TO.tensorfree!(Bnew, allocator)
    TO.allocator_reset!(allocator, cp)

    return C
end

# the operand of `mul!` and whether it enters as its adjoint: for `TensorMap`s only its blocks, whose
# type does not depend on the permutation, otherwise the tensor (or its adjoint) itself
_muloperand(t::TensorMap, adj::Bool, ::Val{true}) = (_blocklookup(t), adj)
_muloperand(t::AbstractTensorMap, adj::Bool, ::Val) = (adj ? adjoint(t) : t, false)

# the identity permutation of the result of permuting by `p`
_trivialperm((p₁, p₂)::Index2Tuple) = (ntuple(identity, length(p₁)), ntuple(i -> length(p₁) + i, length(p₂)))

# Scalar implementation
#-----------------------
function scalar(t::AbstractTensorMap{T, S, 0, 0}) where {T, S}
    Bs = collect(blocks(t))
    inds = findall(!iszero ∘ last, Bs)
    isempty(inds) && return zero(scalartype(t))
    return only(last(Bs[only(inds)]))
end
