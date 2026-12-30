# tensorcontract!
# ---------------
# TODO: it might be beneficial to compare here if it would make sense to simply compute the
# rrule of permute-permute-gemm-permute, rather than using the contractions directly.
# This could possibly out save some permutations being carried out twice, at the cost of having
# to store some more intermediate objects.
# For example, the combination `ΔC, pΔC, false` appears in the pullback for ΔA and ΔB, so effectively
# this permutation is done multiple times.

@noinline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(TensorKit.blas_contract!)},
        ::Type{RT},
        C::Annotation{<:AbstractTensorMap},
        A::Annotation{<:AbstractTensorMap},
        pA::Const{<:Index2Tuple},
        B::Annotation{<:AbstractTensorMap},
        pB::Const{<:Index2Tuple},
        pAB::Const{<:Index2Tuple},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
        backend::Const,
        allocator::Const
    ) where {RT}
    Ccache = isa(β, Const) || is_inactive(config, C) ? nothing : copy(C.val)
    A_needs_cache = EnzymeRules.overwritten(config)[3] && !(typeof(B) <: Const) && !(typeof(C) <: Const) && !is_inactive(config, A)
    Acache = A_needs_cache ? copy(A.val) : nothing
    B_needs_cache = EnzymeRules.overwritten(config)[5] && !(typeof(A) <: Const) && !(typeof(C) <: Const) && !is_inactive(config, B)
    Bcache = B_needs_cache ? copy(B.val) : nothing
    AB = if !isa(α, Const)
        AB = TO.tensorcontract(A.val, pA.val, false, B.val, pB.val, false, pAB.val, One(), backend.val, allocator.val)
        add!(C.val, AB, α.val, β.val)
        AB
    else
        TensorKit.blas_contract!(C.val, A.val, pA.val, B.val, pB.val, pAB.val, α.val, β.val, backend.val, allocator.val)
        nothing
    end
    primal = EnzymeRules.needs_primal(config) ? C.val : nothing
    shadow = EnzymeRules.needs_shadow(config) ? C.dval : nothing
    cache = (Ccache, Acache, Bcache, AB)
    return EnzymeRules.AugmentedReturn(primal, shadow, cache)
end

@noinline function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(TensorKit.blas_contract!)},
        ::Type{RT},
        cache,
        C::Annotation{<:AbstractTensorMap},
        A::Annotation{<:AbstractTensorMap},
        pA::Const{<:Index2Tuple},
        B::Annotation{<:AbstractTensorMap},
        pB::Const{<:Index2Tuple},
        pAB::Const{<:Index2Tuple},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
        backend::Const,
        allocator::Const
    ) where {RT}
    cacheC, cacheA, cacheB, AB = cache
    Cval = cacheC
    Aval = something(cacheA, A.val)
    Bval = something(cacheB, B.val)

    Δα = pullback_dα(α, C, AB)
    Δβ = pullback_dβ(β, C, Cval)

    if !is_inactive(config, A) && !is_inactive(config, C)
        TensorKit.blas_contract_pullback_ΔA!(
            A.dval, C.dval, Aval, pA.val, Bval, pB.val, pAB.val, α.val, backend.val, allocator.val
        ) # this typically returns nothing
    end
    if !is_inactive(config, B) && !is_inactive(config, C)
        TensorKit.blas_contract_pullback_ΔB!(
            B.dval, C.dval, Aval, pA.val, Bval, pB.val, pAB.val, α.val, backend.val, allocator.val
        ) # this typically returns nothing
    end
    !is_inactive(config, C) && pullback_dC!(C.dval, β.val) # this typically returns nothing
    return nothing, nothing, nothing, nothing, nothing, nothing, Δα, Δβ, nothing, nothing
end

@noinline function EnzymeRules.forward(
        config::EnzymeRules.FwdConfigWidth{1},
        func::Const{typeof(TensorKit.blas_contract!)},
        ::Type{RT},
        C::Annotation{<:AbstractTensorMap},
        A::Annotation{<:AbstractTensorMap},
        pA::Annotation{<:Index2Tuple},
        B::Annotation{<:AbstractTensorMap},
        pB::Annotation{<:Index2Tuple},
        pAB::Annotation{<:Index2Tuple},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
        backend::Const,
        allocator::Const
    ) where {RT}
    # ΔC′ = ΔC*β + C*Δβ + A*B*Δα + ΔA*B*α + A*ΔB*α
    if !isa(C, Const)
        if isa(β, Const)
            scale!(C.dval, β.val)
        else
            add!(C.dval, C.val, β.dval, β.val)
        end
        !isa(α, Const) && TensorKit.blas_contract!(C.dval, A.val, pA.val, B.val, pB.val, pAB.val, α.dval, One(), backend.val, allocator.val)
        !isa(A, Const) && TensorKit.blas_contract!(C.dval, A.dval, pA.val, B.val, pB.val, pAB.val, α.val, One(), backend.val, allocator.val)
        !isa(B, Const) && TensorKit.blas_contract!(C.dval, A.val, pA.val, B.dval, pB.val, pAB.val, α.val, One(), backend.val, allocator.val)
    end
    TensorKit.blas_contract!(C.val, A.val, pA.val, B.val, pB.val, pAB.val, α.val, β.val, backend.val, allocator.val)
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return C
    elseif EnzymeRules.needs_primal(config)
        return C.val
    elseif EnzymeRules.needs_shadow(config)
        return C.dval
    else
        return nothing
    end
end

# Without this rule Enzyme differentiates `add_transform!` and chokes on its multithreaded branch
@noinline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(TO.tensoradd!)},
        ::Type{RT},
        C::Annotation{<:AbstractTensorMap},
        A::Annotation{<:AbstractTensorMap},
        pA::Const{<:Index2Tuple},
        conjA::Const{Bool},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
        backend::Annotation,
        allocator::Annotation
    ) where {RT}
    Ccache = isa(β, Const) || is_inactive(config, C) ? nothing : copy(C.val)
    Ap = if !isa(α, Const)
        Ap = TO.tensoralloc_add(scalartype(A.val), A.val, pA.val, conjA.val, Val(false))
        TO.tensoradd!(Ap, A.val, pA.val, conjA.val, One(), Zero(), backend.val, allocator.val)
        add!(C.val, Ap, α.val, β.val)
        Ap
    else
        TO.tensoradd!(C.val, A.val, pA.val, conjA.val, α.val, β.val, backend.val, allocator.val)
        nothing
    end
    primal = EnzymeRules.needs_primal(config) ? C.val : nothing
    shadow = EnzymeRules.needs_shadow(config) ? C.dval : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, (Ccache, Ap))
end

@noinline function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(TO.tensoradd!)},
        ::Type{RT},
        cache,
        C::Annotation{<:AbstractTensorMap},
        A::Annotation{<:AbstractTensorMap},
        pA::Const{<:Index2Tuple},
        conjA::Const{Bool},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
        backend::Annotation,
        allocator::Annotation
    ) where {RT}
    Cval, Ap = cache
    Δα = pullback_dα(α, C, Ap)
    Δβ = pullback_dβ(β, C, Cval)
    if !is_inactive(config, A) && !is_inactive(config, C)
        ΔC = C.dval
        pdA = TO.repartition(invperm(linearize(pA.val)), numout(A.val))
        TA = VectorInterface.promote_add(ΔC, α.val)
        ΔAc = TO.tensoralloc_add(TA, ΔC, pdA, conjA.val, Val(false))
        TO.tensoradd!(ΔAc, ΔC, pdA, conjA.val, conjA.val ? α.val : conj(α.val), Zero(), backend.val, allocator.val)
        add!(A.dval, scalartype(A.dval) <: Real ? real(ΔAc) : ΔAc)
    end
    !is_inactive(config, C) && pullback_dC!(C.dval, β.val)
    return nothing, nothing, nothing, nothing, Δα, Δβ, nothing, nothing
end

@noinline function EnzymeRules.forward(
        config::EnzymeRules.FwdConfigWidth{1},
        func::Const{typeof(TO.tensoradd!)},
        ::Type{RT},
        C::Annotation{<:AbstractTensorMap},
        A::Annotation{<:AbstractTensorMap},
        pA::Annotation{<:Index2Tuple},
        conjA::Annotation{Bool},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
        backend::Annotation,
        allocator::Annotation
    ) where {RT}
    # ΔC′ = ΔC*β + C*Δβ + op(A)*Δα + op(ΔA)*α
    ba = (backend.val, allocator.val)
    if !isa(C, Const)
        if isa(β, Const)
            scale!(C.dval, β.val)
        else
            add!(C.dval, C.val, β.dval, β.val)
        end
        !isa(α, Const) && TO.tensoradd!(C.dval, A.val, pA.val, conjA.val, α.dval, One(), ba...)
        !isa(A, Const) && TO.tensoradd!(C.dval, A.dval, pA.val, conjA.val, α.val, One(), ba...)
    end
    TO.tensoradd!(C.val, A.val, pA.val, conjA.val, α.val, β.val, ba...)
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return C
    elseif EnzymeRules.needs_primal(config)
        return C.val
    elseif EnzymeRules.needs_shadow(config)
        return C.dval
    else
        return nothing
    end
end

@noinline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(TensorKit.trace_permute!)},
        ::Type{RT},
        C::Annotation{<:AbstractTensorMap},
        A::Annotation{<:AbstractTensorMap},
        p::Const{<:Index2Tuple},
        q::Const{<:Index2Tuple},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
        backend::Annotation
    ) where {RT}
    Ccache = isa(β, Const) || is_inactive(config, C) ? nothing : copy(C.val)
    At = if !isa(α, Const)
        At = TO.tensortrace(A.val, p.val, q.val, false, One(), backend.val)
        add!(C.val, At, α.val, β.val)
        At
    else
        TensorKit.trace_permute!(C.val, A.val, p.val, q.val, α.val, β.val, backend.val)
        nothing
    end
    primal = EnzymeRules.needs_primal(config) ? C.val : nothing
    shadow = EnzymeRules.needs_shadow(config) ? C.dval : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, (Ccache, At))
end

@noinline function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(TensorKit.trace_permute!)},
        ::Type{RT},
        cache,
        C::Annotation{<:AbstractTensorMap},
        A::Annotation{<:AbstractTensorMap},
        p::Const{<:Index2Tuple},
        q::Const{<:Index2Tuple},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
        backend::Annotation
    ) where {RT}
    Cval, At = cache
    if !is_inactive(config, A) && !is_inactive(config, C)
        TensorKit.trace_permute_pullback_ΔA!(A.dval, C.dval, A.val, p.val, q.val, α.val, backend.val)
    end
    Δα = pullback_dα(α, C, At)
    Δβ = pullback_dβ(β, C, Cval)
    !is_inactive(config, C) && pullback_dC!(C.dval, β.val)
    return nothing, nothing, nothing, nothing, Δα, Δβ, nothing
end

@noinline function EnzymeRules.forward(
        config::EnzymeRules.FwdConfigWidth{1},
        func::Const{typeof(TensorKit.trace_permute!)},
        ::Type{RT},
        C::Annotation{<:AbstractTensorMap},
        A::Annotation{<:AbstractTensorMap},
        p::Annotation{<:Index2Tuple},
        q::Annotation{<:Index2Tuple},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
        backend::Annotation
    ) where {RT}
    # ΔC′ = ΔC*β + C*Δβ + tr(A)*Δα + tr(ΔA)*α
    if !isa(C, Const)
        if isa(β, Const)
            scale!(C.dval, β.val)
        else
            add!(C.dval, C.val, β.dval, β.val)
        end
        !isa(α, Const) && TensorKit.trace_permute!(C.dval, A.val, p.val, q.val, α.dval, One(), backend.val)
        !isa(A, Const) && TensorKit.trace_permute!(C.dval, A.dval, p.val, q.val, α.val, One(), backend.val)
    end
    TensorKit.trace_permute!(C.val, A.val, p.val, q.val, α.val, β.val, backend.val)
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return C
    elseif EnzymeRules.needs_primal(config)
        return C.val
    elseif EnzymeRules.needs_shadow(config)
        return C.dval
    else
        return nothing
    end
end

# `scalar` on GPU tensors fails trying to differentiate a kernel
# without this
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(TensorKit.scalar)},
        ::Type{RT},
        t::Annotation{<:AbstractTensorMap{<:Any, <:Any, 0, 0}},
    ) where {RT}
    ret = func.val(t.val)
    primal = EnzymeRules.needs_primal(config) ? ret : nothing
    shadow = EnzymeRules.needs_shadow(config) ? zero(ret) : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(TensorKit.scalar)},
        dret::Active,
        cache,
        t::Annotation{<:AbstractTensorMap{<:Any, <:Any, 0, 0}},
    )
    if !is_inactive(config, t)
        last(first(blocks(t.dval))) .+= dret.val
    end
    return (nothing,)
end
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(TensorKit.scalar)},
        ::Type{<:Const},
        cache,
        t::Annotation{<:AbstractTensorMap{<:Any, <:Any, 0, 0}},
    )
    return (nothing,)
end
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfigWidth{1},
        func::Const{typeof(TensorKit.scalar)},
        ::Type{RT},
        t::Annotation{<:AbstractTensorMap{<:Any, <:Any, 0, 0}},
    ) where {RT}
    val = EnzymeRules.needs_primal(config) ? func.val(t.val) : nothing
    Δval = if !EnzymeRules.needs_shadow(config)
        nothing
    elseif isa(t, Const)
        zero(scalartype(t.val))
    else
        func.val(t.dval)
    end
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(val, Δval)
    elseif EnzymeRules.needs_primal(config)
        return val
    else
        return Δval
    end
end
