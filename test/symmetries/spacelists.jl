using Test, TestExtras
using TensorKit

@timedtestset "Test spaces: $(TensorKit.type_repr(sectortype(eltype(V))))" for V in full_spacelist()
    V1, V2, V3, V4, V5 = V
    for Vi in V
        @test TensorKit._allequal(leftunit, sectors(Vi))
        @test TensorKit._allequal(rightunit, sectors(Vi))
    end
    @test dim(V1 ⊗ V2 ⊗ V3 ← (V4 ⊗ V5)') > 0
    @test V1 ⊗ V2 ≾ (V3 ⊗ V4 ⊗ V5)'
    @test V1 ⊗ V2 ⊗ V3 ≿ (V4 ⊗ V5)'
end
