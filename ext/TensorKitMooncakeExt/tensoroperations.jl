# tensorcontract!
# ---------------
# TODO: it might be beneficial to compare here if it would make sense to simply compute the
# rrule of permute-permute-gemm-permute, rather than using the contractions directly.
# This could possibly out save some permutations being carried out twice, at the cost of having
# to store some more intermediate objects.
# For example, the combination `ΔC, pΔC, false` appears in the pullback for ΔA and ΔB, so effectively
# this permutation is done multiple times.
@is_primitive(
    DefaultCtx,
    Tuple{
        typeof(TensorKit.blas_contract!),
        AbstractTensorMap,
        AbstractTensorMap, Index2Tuple, Bool,
        AbstractTensorMap, Index2Tuple, Bool,
        Index2Tuple,
        Number, Number,
        Any, Any,
    }
)

function Mooncake.rrule!!(
        ::CoDual{typeof(TensorKit.blas_contract!)},
        C_ΔC::CoDual{<:AbstractTensorMap},
        A_ΔA::CoDual{<:AbstractTensorMap}, pA_ΔpA::CoDual{<:Index2Tuple}, conjA_ΔconjA::CoDual{Bool},
        B_ΔB::CoDual{<:AbstractTensorMap}, pB_ΔpB::CoDual{<:Index2Tuple}, conjB_ΔconjB::CoDual{Bool},
        pAB_ΔpAB::CoDual{<:Index2Tuple},
        α_Δα::CoDual{<:Number}, β_Δβ::CoDual{<:Number},
        backend_Δbackend::CoDual, allocator_Δallocator::CoDual
    )
    # prepare arguments
    (C, ΔC), (A, ΔA), (B, ΔB) = arrayify.((C_ΔC, A_ΔA, B_ΔB))
    pA, pB, pAB = primal.((pA_ΔpA, pB_ΔpB, pAB_ΔpAB))
    conjA, conjB = primal.((conjA_ΔconjA, conjB_ΔconjB))
    α, β = primal.((α_Δα, β_Δβ))
    backend, allocator = primal.((backend_Δbackend, allocator_Δallocator))

    # primal call
    C_cache = copy(C)
    AB = if _needs_tangent(α)
        AB = TO.tensorcontract(A, pA, conjA, B, pB, conjB, pAB, One(), backend, allocator)
        add!(C, AB, α, β)
        AB
    else
        TensorKit.blas_contract!(C, A, pA, conjA, B, pB, conjB, pAB, α, β, backend, allocator)
        nothing
    end

    function blas_contract_pullback(::NoRData)
        copy!(C, C_cache)

        ΔAr = TensorKit.blas_contract_pullback_ΔA!(
            ΔA, ΔC, A, pA, conjA, B, pB, conjB, pAB, α, backend, allocator
        ) # this typically returns NoRData()
        ΔBr = TensorKit.blas_contract_pullback_ΔB!(
            ΔB, ΔC, A, pA, conjA, B, pB, conjB, pAB, α, backend, allocator
        ) # this typically returns NoRData()
        Δαr = pullback_dα(α, ΔC, AB)
        Δβr = pullback_dβ(β, ΔC, C)
        ΔCr = pullback_dC!(ΔC, β) # this typically returns NoRData()

        return NoRData(), NoRData(),
            NoRData(), NoRData(), NoRData(),
            NoRData(), NoRData(), NoRData(),
            NoRData(),
            Δαr, Δβr,
            NoRData(), NoRData()
    end

    return C_ΔC, blas_contract_pullback
end

function Mooncake.frule!!(
        ::Dual{typeof(TensorKit.blas_contract!)},
        C_ΔC::Dual{<:AbstractTensorMap},
        A_ΔA::Dual{<:AbstractTensorMap}, pA_ΔpA::Dual{<:Index2Tuple}, conjA_ΔconjA::Dual{Bool},
        B_ΔB::Dual{<:AbstractTensorMap}, pB_ΔpB::Dual{<:Index2Tuple}, conjB_ΔconjB::Dual{Bool},
        pAB_ΔpAB::Dual{<:Index2Tuple},
        α_Δα::Dual{<:Number}, β_Δβ::Dual{<:Number},
        backend_Δbackend::Dual, allocator_Δallocator::Dual
    )
    # prepare arguments
    (C, ΔC), (A, ΔA), (B, ΔB) = arrayify.((C_ΔC, A_ΔA, B_ΔB))
    pA, pB, pAB = primal.((pA_ΔpA, pB_ΔpB, pAB_ΔpAB))
    conjA, conjB = primal.((conjA_ΔconjA, conjB_ΔconjB))
    α, Δα = extract(α_Δα)
    β, Δβ = extract(β_Δβ)
    backend, allocator = primal.((backend_Δbackend, allocator_Δallocator))
    # ΔC′ = ΔC*β + C*Δβ + A*B*Δα + ΔA*B*α + A*ΔB*α
    if isa(Δβ, NoTangent)
        scale!(ΔC, β)
    else
        add!(ΔC, C, Δβ, β)
    end
    if !isa(Δα, NoTangent)
        TensorKit.blas_contract!(ΔC, A, pA, conjA, B, pB, conjB, pAB, Δα, One(), backend, allocator)
    end
    TensorKit.blas_contract!(ΔC, ΔA, pA, conjA, B, pB, conjB, pAB, α, One(), backend, allocator)
    TensorKit.blas_contract!(ΔC, A, pA, conjA, ΔB, pB, conjB, pAB, α, One(), backend, allocator)
    TensorKit.blas_contract!(C, A, pA, conjA, B, pB, conjB, pAB, α, β, backend, allocator)
    return C_ΔC
end

# tensortrace!
# ------------
@is_primitive(
    DefaultCtx,
    Tuple{
        typeof(TensorKit.trace_permute!),
        AbstractTensorMap,
        AbstractTensorMap, Index2Tuple, Index2Tuple,
        Number, Number,
        Any,
    }
)

function Mooncake.rrule!!(
        ::CoDual{typeof(TensorKit.trace_permute!)},
        C_ΔC::CoDual{<:AbstractTensorMap},
        A_ΔA::CoDual{<:AbstractTensorMap}, p_Δp::CoDual{<:Index2Tuple}, q_Δq::CoDual{<:Index2Tuple},
        α_Δα::CoDual{<:Number}, β_Δβ::CoDual{<:Number},
        backend_Δbackend::CoDual
    )
    # prepare arguments
    C, ΔC = arrayify(C_ΔC)
    A, ΔA = arrayify(A_ΔA)
    p = primal(p_Δp)
    q = primal(q_Δq)
    α, β = primal.((α_Δα, β_Δβ))
    backend = primal(backend_Δbackend)

    # primal call
    C_cache = copy(C)
    At = if _needs_tangent(α)
        At = TO.tensortrace(A, p, q, false, One(), backend)
        add!(C, At, α, β)
        At
    else
        TensorKit.trace_permute!(C, A, p, q, α, β, backend)
        nothing
    end

    function trace_permute_pullback(::NoRData)
        copy!(C, C_cache)

        ΔAr = TensorKit.trace_permute_pullback_ΔA!(ΔA, ΔC, A, p, q, α, backend) # this typically returns NoRData()

        Δαr = pullback_dα(α, ΔC, At)
        Δβr = pullback_dβ(β, ΔC, C)
        ΔCr = pullback_dC!(ΔC, β) # this typically returns NoRData()

        return NoRData(),
            NoRData(), NoRData(), NoRData(), NoRData(),
            Δαr, Δβr, NoRData()
    end

    return C_ΔC, trace_permute_pullback
end

function Mooncake.frule!!(
        ::Dual{typeof(TensorKit.trace_permute!)},
        C_ΔC::Dual{<:AbstractTensorMap},
        A_ΔA::Dual{<:AbstractTensorMap}, p_Δp::Dual{<:Index2Tuple}, q_Δq::Dual{<:Index2Tuple},
        α_Δα::Dual{<:Number}, β_Δβ::Dual{<:Number},
        backend_Δbackend::Dual
    )
    # prepare arguments
    C, ΔC = arrayify(C_ΔC)
    A, ΔA = arrayify(A_ΔA)
    p = primal(p_Δp)
    q = primal(q_Δq)
    α, Δα = extract(α_Δα)
    β, Δβ = extract(β_Δβ)
    backend = primal(backend_Δbackend)

    # dD = dα * tr(A) + α * tr(dA) + dβ * C + β * dC
    # dC1 = dβ * C + β * dC
    if isa(Δβ, NoTangent)
        scale!(ΔC, β)
    else
        add!(ΔC, C, Δβ, β)
    end
    if !isa(Δα, NoTangent)
        TensorKit.trace_permute!(ΔC, A, p, q, Δα, One(), backend)
    end
    TensorKit.trace_permute!(ΔC, ΔA, p, q, α, One(), backend)
    TensorKit.trace_permute!(C, A, p, q, α, β, backend)
    return C_ΔC
end

@is_primitive(
    DefaultCtx,
    Tuple{
        typeof(TensorKit.scalar),
        AbstractTensorMap,
    }
)
function Mooncake.rrule!!(::CoDual{typeof(TensorKit.scalar)}, t_dt::CoDual{<:AbstractTensorMap})
    t, dt = arrayify(t_dt)

    # need to identify the correct unit for contributing the pullback
    Bs = collect(blocks(t))
    inds = findall(!iszero ∘ last, Bs)
    c, val = if isempty(inds)
        # for multifusion sectors, several unit blocks can be structurally present and
        # simultaneously zero, by convention picking the first here.
        # TODO: should we throw an error in this case?
        first(first(Bs)), zero(scalartype(t))
    else
        c, b = Bs[only(inds)]
        c, only(b)
    end
    function scalar_pullback(Δval)
        block(dt, c) .+= Δval
        return NoRData(), NoRData()
    end

    return Mooncake.zero_fcodual(val), scalar_pullback
end
