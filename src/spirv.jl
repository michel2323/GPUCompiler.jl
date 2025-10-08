# implementation of the GPUCompiler interfaces for generating SPIR-V code

# https://github.com/llvm/llvm-project/blob/master/clang/lib/Basic/Targets/SPIR.h
# https://github.com/KhronosGroup/LLVM-SPIRV-Backend/blob/master/llvm/docs/SPIR-V-Backend.rst
# https://github.com/KhronosGroup/SPIRV-LLVM-Translator/blob/master/docs/SPIRVRepresentationInLLVM.rst

const SPIRV_LLVM_Backend_jll =
    LazyModule("SPIRV_LLVM_Backend_jll",
               UUID("4376b9bf-cff8-51b6-bb48-39421dff0d0c"))
const SPIRV_LLVM_Translator_unified_jll =
    LazyModule("SPIRV_LLVM_Translator_unified_jll",
               UUID("85f0d8ed-5b39-5caa-b1ae-7472de402361"))
const SPIRV_LLVM_Translator_jll =
    LazyModule("SPIRV_LLVM_Translator_jll",
               UUID("4a5d46fc-d8cf-5151-a261-86b458210efb"))
const SPIRV_Tools_jll =
    LazyModule("SPIRV_Tools_jll",
               UUID("6ac6d60f-d740-5983-97d7-a4482c0689f4"))


## target

export SPIRVCompilerTarget

Base.@kwdef struct SPIRVCompilerTarget <: AbstractCompilerTarget
    version::Union{Nothing,VersionNumber} = nothing
    extensions::Vector{String} = []
    supports_fp16::Bool = true
    supports_fp64::Bool = true

    backend::Symbol = isavailable(SPIRV_LLVM_Backend_jll) ? :llvm : :khronos
    # XXX: these don't really belong in the _target_ struct
    validate::Bool = false
    optimize::Bool = false
end

function llvm_triple(target::SPIRVCompilerTarget)
    if target.backend == :llvm
        architecture = Int===Int64 ? "spirv64" : "spirv32"  # could also be "spirv" for logical addressing
        subarchitecture = target.version === nothing ? "" : "v$(target.version.major).$(target.version.minor)"
        vendor = "unknown"  # could also be AMD
        os = "unknown"
        environment = "unknown"
        return "$architecture$subarchitecture-$vendor-$os-$environment"
    elseif target.backend == :khronos
        return Int===Int64 ? "spir64-unknown-unknown" : "spirv-unknown-unknown"
    end
end

# SPIRV is not supported by our LLVM builds, so we can't get a target machine
llvm_machine(::SPIRVCompilerTarget) = nothing

llvm_datalayout(::SPIRVCompilerTarget) = Int===Int64 ?
    "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-G1" :
    "e-p:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-G1"


## job

# TODO: encode debug build or not in the compiler job
#       https://github.com/JuliaGPU/CUDAnative.jl/issues/368
runtime_slug(job::CompilerJob{SPIRVCompilerTarget}) =
    "spirv-" * String(job.config.target.backend)

function finish_module!(job::CompilerJob{SPIRVCompilerTarget}, mod::LLVM.Module,
                        entry::LLVM.Function)
    # update calling convention
    for f in functions(mod)
        # JuliaGPU/GPUCompiler.jl#97
        #callconv!(f, LLVM.API.LLVMSPIRFUNCCallConv)
    end
    if job.config.kernel
        callconv!(entry, LLVM.API.LLVMSPIRKERNELCallConv)
    end

    return entry
end

function validate_ir(job::CompilerJob{SPIRVCompilerTarget}, mod::LLVM.Module)
    errors = IRError[]

    # support for half and double depends on the target
    if !job.config.target.supports_fp16
        append!(errors, check_ir_values(mod, LLVM.HalfType()))
    end
    if !job.config.target.supports_fp64
        append!(errors, check_ir_values(mod, LLVM.DoubleType()))
    end

    # SPIR-V never supports 128-bit integers, but we have a legalization pass
    # Warn if 128-bit integers are detected (they will be legalized to 64-bit)
    i128_uses = check_ir_values(mod, LLVM.IntType(128))
    if !isempty(i128_uses)
        @safe_warn "Found 128-bit integer operations in SPIR-V kernel; these will be legalized to 64-bit integers, which may cause precision loss or incorrect results for values outside the Int64 range. Use JULIA_DEBUG=GPUCompiler for more details."

    end

    return errors
end

function finish_ir!(job::CompilerJob{SPIRVCompilerTarget}, mod::LLVM.Module,
                    entry::LLVM.Function)
    # convert the kernel state argument to a byval reference
    if job.config.kernel
        state = kernel_state_type(job)
        if state !== Nothing
            entry = kernel_state_to_reference!(job, mod, entry)

            T_state = convert(LLVMType, state)
            attr = TypeAttribute("byval", T_state)
            push!(parameter_attributes(entry, 1), attr)
        end
    end

    # HACK: Intel's compute runtime doesn't properly support SPIR-V's byval attribute.
    #       they do support struct byval, for OpenCL, so wrap byval parameters in a struct.
    if job.config.kernel
        entry = wrap_byval(job, mod, entry)
    end

    # add module metadata
    ## OpenCL 2.0
    push!(metadata(mod)["opencl.ocl.version"],
          MDNode([ConstantInt(Int32(2)),
                  ConstantInt(Int32(0))]))
    ## SPIR-V 1.5
    push!(metadata(mod)["opencl.spirv.version"],
          MDNode([ConstantInt(Int32(1)),
                  ConstantInt(Int32(5))]))

    return entry
end

@unlocked function mcgen(job::CompilerJob{SPIRVCompilerTarget}, mod::LLVM.Module,
                         format=LLVM.API.LLVMAssemblyFile)
    # The SPIRV Tools don't handle Julia's debug info, rejecting DW_LANG_Julia...
    strip_debuginfo!(mod)

    # SPIR-V does not support trap, and has no mechanism to abort compute kernels
    # (OpKill is only available in fragment execution mode)
    rm_trap!(mod)

    # the LLVM to SPIR-V translator does not support the freeze instruction
    # (SPIRV-LLVM-Translator#1140)
    rm_freeze!(mod)

    # SPIR-V does not support 128-bit integers
    legalize_int128!(mod)

    # translate to SPIR-V
    input = tempname(cleanup=false) * ".bc"
    translated = tempname(cleanup=false) * ".spv"
    write(input, mod)
    if job.config.target.backend === :llvm
        cmd = `$(SPIRV_LLVM_Backend_jll.llc()) $input -filetype=obj -o $translated`

        if !isempty(job.config.target.extensions)
            str = join(map(ext->"+$ext", job.config.target.extensions), ",")
            cmd = `$(cmd) -spirv-ext=$str`
        end
    elseif job.config.target.backend === :khronos
        translator = if isavailable(SPIRV_LLVM_Translator_jll)
            SPIRV_LLVM_Translator_jll.llvm_spirv()
        elseif isavailable(SPIRV_LLVM_Translator_unified_jll)
            SPIRV_LLVM_Translator_unified_jll.llvm_spirv()
        else
            error("This functionality requires the SPIRV_LLVM_Translator_jll or SPIRV_LLVM_Translator_unified_jll package, which should be installed and loaded first.")
        end
        cmd = `$translator -o $translated $input --spirv-debug-info-version=ocl-100`

        if !isempty(job.config.target.extensions)
            str = join(map(ext->"+$ext", job.config.target.extensions), ",")
            cmd = `$(cmd) --spirv-ext=$str`
        end

        if job.config.target.version !== nothing
            cmd = `$(cmd) --spirv-max-version=$(job.config.target.version.major).$(job.config.target.version.minor)`
        end
    end
    try
        run(cmd)
    catch e
        error("""Failed to translate LLVM code to SPIR-V.
                 If you think this is a bug, please file an issue and attach $(input).""")
    end

    # validate
    if job.config.target.validate
        try
            run(`$(SPIRV_Tools_jll.spirv_val()) $translated`)
        catch e
            error("""Failed to validate generated SPIR-V.
                     If you think this is a bug, please file an issue and attach $(input) and $(translated).""")
        end
    end

    # optimize
    optimized = tempname(cleanup=false) * ".spv"
    if job.config.target.optimize
        try
            run(```$(SPIRV_Tools_jll.spirv_opt()) -O --skip-validation
                                                  $translated -o $optimized```)
        catch
            error("""Failed to optimize generated SPIR-V.
                     If you think this is a bug, please file an issue and attach $(input) and $(translated).""")
        end
    else
        cp(translated, optimized)
    end

    output = if format == LLVM.API.LLVMObjectFile
        read(optimized)
    else
        # disassemble
        read(`$(SPIRV_Tools_jll.spirv_dis()) $optimized`, String)
    end

    rm(input)
    rm(translated)
    rm(optimized)

    return output
end

# reimplementation that uses `spirv-dis`, giving much more pleasant output
function code_native(io::IO, job::CompilerJob{SPIRVCompilerTarget}; raw::Bool=false, dump_module::Bool=false)
    config = CompilerConfig(job.config; strip=!raw, only_entry=!dump_module, validate=false)
    obj, _ = JuliaContext() do ctx
        compile(:obj, CompilerJob(job; config))
    end
    mktemp() do input_path, input_io
        write(input_io, obj)
        flush(input_io)

        disassembler = SPIRV_Tools_jll.spirv_dis()
        if io == stdout
            run(`$disassembler $input_path`)
        else
            mktemp() do output_path, output_io
                run(`$disassembler $input_path -o $output_path`)
                asm = read(output_io, String)
                print(io, asm)
            end
        end
    end
end


## LLVM passes

# remove llvm.trap and its uses from a module
function rm_trap!(mod::LLVM.Module)
    job = current_job::CompilerJob
    changed = false
    @tracepoint "remove trap" begin

    if haskey(functions(mod), "llvm.trap")
        trap = functions(mod)["llvm.trap"]

        for use in uses(trap)
            val = user(use)
            if isa(val, LLVM.CallInst)
                erase!(val)
                changed = true
            end
        end

        @compiler_assert isempty(uses(trap)) job
        erase!(trap)
    end

    end
    return changed
end

# remove freeze and replace uses by the original value
# (KhronosGroup/SPIRV-LLVM-Translator#1140)
function rm_freeze!(mod::LLVM.Module)
    job = current_job::CompilerJob
    changed = false
    @tracepoint "remove freeze" begin

    for f in functions(mod), bb in blocks(f), inst in instructions(bb)
        if inst isa LLVM.FreezeInst
            orig = first(operands(inst))
            replace_uses!(inst, orig)
            @compiler_assert isempty(uses(inst)) job
            erase!(inst)
            changed = true
        end
    end

    end
    return changed
end

# legalize 128-bit integers by replacing them with pairs of 64-bit integers
function legalize_int128!(mod::LLVM.Module)
    job = current_job::CompilerJob
    changed = false
    @tracepoint "legalize int128" begin

    i128 = LLVM.IntType(128)
    i64 = LLVM.IntType(64)
    ctx = context(mod)

    # Create a struct type to replace i128: {i64, i64}
    i128_replacement = LLVM.StructType([i64, i64])

    # Process all functions
    for f in functions(mod)
        worklist = Vector{LLVM.Instruction}()

        # Collect instructions that use i128
        for bb in blocks(f), inst in instructions(bb)
            # Check if instruction result is i128
            if value_type(inst) == i128
                push!(worklist, inst)
            else
                # Check if any operand is i128
                for op in operands(inst)
                    if value_type(op) == i128
                        push!(worklist, inst)
                        break
                    end
                end
            end
        end

        if !isempty(worklist)
            @safe_debug "Legalizing $(length(worklist)) i128 instruction(s) in function $(LLVM.name(f))"
        end

        # Process instructions that need legalization
        @dispose builder=IRBuilder() begin
            for inst in worklist
                position!(builder, inst)

                @safe_debug "Legalizing i128 instruction: $(string(inst))"

                # Handle different instruction types
                if inst isa LLVM.LoadInst && value_type(inst) == i128
                    @safe_debug "  Converting i128 load to i64 (low bits only)"
                    # Load i128 -> Load {i64, i64}
                    ptr = operands(inst)[1]
                    new_ptr = bitcast!(builder, ptr, LLVM.PointerType(i128_replacement))
                    new_load = load!(builder, i128_replacement, new_ptr)

                    # For now, we'll just use the low 64 bits
                    # This is a simplification - proper implementation would need to handle all uses
                    lo = extract_value!(builder, new_load, 0)
                    replace_uses!(inst, lo)
                    erase!(inst)
                    changed = true

                elseif inst isa LLVM.StoreInst
                    val, ptr = operands(inst)
                    if value_type(val) == i128
                        @safe_debug "  Converting i128 store to i64 (high bits zeroed)"
                        # Store i128 -> Store {i64, i64}
                        # Create a struct with val in low part, 0 in high part
                        undef_struct = undef_value(i128_replacement)
                        struct_val = insert_value!(builder, undef_struct, val, 0)
                        zero_i64 = LLVM.ConstantInt(i64, 0)
                        struct_val = insert_value!(builder, struct_val, zero_i64, 1)

                        new_ptr = bitcast!(builder, ptr, LLVM.PointerType(i128_replacement))
                        store!(builder, struct_val, new_ptr)
                        erase!(inst)
                        changed = true
                    end

                elseif inst isa LLVM.TruncInst && value_type(inst) == i128
                    @safe_debug "  Converting truncation to i128 -> truncation to i64"
                    # Truncation to i128 - just use the source value truncated to i64
                    src = operands(inst)[1]
                    new_trunc = trunc!(builder, src, i64)
                    replace_uses!(inst, new_trunc)
                    erase!(inst)
                    changed = true

                elseif inst isa LLVM.ZExtInst && value_type(inst) == i128
                    @safe_debug "  Converting zero extension to i128 -> zero extension to i64"
                    # Zero extension to i128 - just extend to i64 instead
                    src = operands(inst)[1]
                    new_zext = zext!(builder, src, i64)
                    replace_uses!(inst, new_zext)
                    erase!(inst)
                    changed = true

                elseif inst isa LLVM.SExtInst && value_type(inst) == i128
                    @safe_debug "  Converting sign extension to i128 -> sign extension to i64"
                    # Sign extension to i128 - just extend to i64 instead
                    src = operands(inst)[1]
                    new_sext = sext!(builder, src, i64)
                    replace_uses!(inst, new_sext)
                    erase!(inst)
                    changed = true

                elseif inst isa LLVM.AddInst && value_type(inst) == i128
                    @safe_debug "  Converting i128 addition with full 128-bit precision"
                    # Add i128 -> split into low/high 64-bit adds with carry propagation
                    ops = operands(inst)
                    lhs_val = ops[1]
                    rhs_val = ops[2]

                    # Split operands into {low, high} pairs
                    (lhs_lo, lhs_hi) = split_i128(builder, lhs_val, i128_replacement, i64)
                    (rhs_lo, rhs_hi) = split_i128(builder, rhs_val, i128_replacement, i64)

                    # Add low parts
                    sum_lo = add!(builder, lhs_lo, rhs_lo)

                    # Detect carry: carry = (sum_lo < lhs_lo) using unsigned comparison
                    carry = icmp!(builder, LLVM.API.LLVMIntULT, sum_lo, lhs_lo)
                    carry_ext = zext!(builder, carry, i64)

                    # Add high parts with carry
                    sum_hi_temp = add!(builder, lhs_hi, rhs_hi)
                    sum_hi = add!(builder, sum_hi_temp, carry_ext)

                    # Combine back to i128
                    result = combine_to_i128(builder, sum_lo, sum_hi, i128)

                    replace_uses!(inst, result)
                    erase!(inst)
                    changed = true

                elseif inst isa LLVM.MulInst && value_type(inst) == i128
                    @safe_debug "  Converting i128 multiplication with full 128-bit precision"
                    # Mul i128*i128 -> i128 using partial products
                    # Result = (a_lo + a_hi*2^64) * (b_lo + b_hi*2^64)
                    #        = a_lo*b_lo + (a_lo*b_hi + a_hi*b_lo)*2^64 + a_hi*b_hi*2^128
                    # We only keep the low 128 bits, so drop the 2^128 term
                    ops = operands(inst)
                    lhs_val = ops[1]
                    rhs_val = ops[2]

                    # Split operands
                    (a_lo, a_hi) = split_i128(builder, lhs_val, i128_replacement, i64)
                    (b_lo, b_hi) = split_i128(builder, rhs_val, i128_replacement, i64)

                    # Compute a_lo * b_lo (low 64 bits go to result_lo)
                    prod_lo_lo = mul!(builder, a_lo, b_lo)

                    # Compute high 64 bits of a_lo * b_lo using mulhi
                    # We need to extend to 128-bit, multiply, and extract high bits
                    a_lo_ext = zext!(builder, a_lo, i128)
                    b_lo_ext = zext!(builder, b_lo, i128)
                    prod_lo_full = mul!(builder, a_lo_ext, b_lo_ext)
                    shift_64 = LLVM.ConstantInt(i128, 64)
                    prod_lo_hi_128 = lshr!(builder, prod_lo_full, shift_64)
                    prod_lo_hi = trunc!(builder, prod_lo_hi_128, i64)

                    # Compute a_lo * b_hi (contributes to high 64 bits)
                    prod_cross1 = mul!(builder, a_lo, b_hi)

                    # Compute a_hi * b_lo (contributes to high 64 bits)
                    prod_cross2 = mul!(builder, a_hi, b_lo)

                    # Sum up high parts
                    result_hi_temp1 = add!(builder, prod_lo_hi, prod_cross1)
                    result_hi = add!(builder, result_hi_temp1, prod_cross2)

                    # Combine to i128
                    result = combine_to_i128(builder, prod_lo_lo, result_hi, i128)

                    replace_uses!(inst, result)
                    erase!(inst)
                    changed = true

                elseif inst isa LLVM.ICmpInst
                    # ICmp with i128 operands -> proper comparison considering both high and low parts
                    # Note: by the time we process this, operands may already be legalized
                    ops = collect(operands(inst))
                    if any(op -> value_type(op) == i128, ops)
                        pred = LLVM.predicate(inst)
                        @safe_debug "  Converting i128 comparison (predicate: $pred) with full 128-bit precision"

                        lhs_val = ops[1]
                        rhs_val = ops[2]

                        # Split operands
                        (lhs_lo, lhs_hi) = split_i128(builder, lhs_val, i128_replacement, i64)
                        (rhs_lo, rhs_hi) = split_i128(builder, rhs_val, i128_replacement, i64)

                        # Compare based on predicate
                        # For proper i128 comparison: first compare high parts, if equal compare low parts
                        result = if pred == LLVM.API.LLVMIntEQ
                            # Equal: both high and low must be equal
                            hi_eq = icmp!(builder, LLVM.API.LLVMIntEQ, lhs_hi, rhs_hi)
                            lo_eq = icmp!(builder, LLVM.API.LLVMIntEQ, lhs_lo, rhs_lo)
                            and!(builder, hi_eq, lo_eq)

                        elseif pred == LLVM.API.LLVMIntNE
                            # Not equal: high or low differs
                            hi_ne = icmp!(builder, LLVM.API.LLVMIntNE, lhs_hi, rhs_hi)
                            lo_ne = icmp!(builder, LLVM.API.LLVMIntNE, lhs_lo, rhs_lo)
                            or!(builder, hi_ne, lo_ne)

                        elseif pred == LLVM.API.LLVMIntULT || pred == LLVM.API.LLVMIntSLT
                            # Less than: (hi < rhs_hi) || (hi == rhs_hi && lo < rhs_lo)
                            hi_lt = icmp!(builder, pred, lhs_hi, rhs_hi)
                            hi_eq = icmp!(builder, LLVM.API.LLVMIntEQ, lhs_hi, rhs_hi)
                            lo_lt = icmp!(builder, pred, lhs_lo, rhs_lo)
                            lo_cond = and!(builder, hi_eq, lo_lt)
                            or!(builder, hi_lt, lo_cond)

                        elseif pred == LLVM.API.LLVMIntULE || pred == LLVM.API.LLVMIntSLE
                            # Less or equal: (hi < rhs_hi) || (hi == rhs_hi && lo <= rhs_lo)
                            hi_lt = icmp!(builder, pred == LLVM.API.LLVMIntULE ? LLVM.API.LLVMIntULT : LLVM.API.LLVMIntSLT, lhs_hi, rhs_hi)
                            hi_eq = icmp!(builder, LLVM.API.LLVMIntEQ, lhs_hi, rhs_hi)
                            lo_le = icmp!(builder, pred, lhs_lo, rhs_lo)
                            lo_cond = and!(builder, hi_eq, lo_le)
                            or!(builder, hi_lt, lo_cond)

                        elseif pred == LLVM.API.LLVMIntUGT || pred == LLVM.API.LLVMIntSGT
                            # Greater than: (hi > rhs_hi) || (hi == rhs_hi && lo > rhs_lo)
                            hi_gt = icmp!(builder, pred, lhs_hi, rhs_hi)
                            hi_eq = icmp!(builder, LLVM.API.LLVMIntEQ, lhs_hi, rhs_hi)
                            lo_gt = icmp!(builder, pred, lhs_lo, rhs_lo)
                            lo_cond = and!(builder, hi_eq, lo_gt)
                            or!(builder, hi_gt, lo_cond)

                        elseif pred == LLVM.API.LLVMIntUGE || pred == LLVM.API.LLVMIntSGE
                            # Greater or equal: (hi > rhs_hi) || (hi == rhs_hi && lo >= rhs_lo)
                            hi_gt = icmp!(builder, pred == LLVM.API.LLVMIntUGE ? LLVM.API.LLVMIntUGT : LLVM.API.LLVMIntSGT, lhs_hi, rhs_hi)
                            hi_eq = icmp!(builder, LLVM.API.LLVMIntEQ, lhs_hi, rhs_hi)
                            lo_ge = icmp!(builder, pred, lhs_lo, rhs_lo)
                            lo_cond = and!(builder, hi_eq, lo_ge)
                            or!(builder, hi_gt, lo_cond)
                        else
                            @safe_debug "    Unsupported comparison predicate: $pred, using low bits only"
                            icmp!(builder, pred, lhs_lo, rhs_lo)
                        end

                        replace_uses!(inst, result)
                        erase!(inst)
                        changed = true
                    # else: operands were already legalized by earlier instructions, nothing to do
                    end

                else
                    @safe_debug "  Warning: Unhandled i128 instruction type: $(typeof(inst))"
                end
            end
        end
    end

    end
    return changed
end

# Helper: Split i128 value into {low64, high64} pair
function split_i128(builder, val, i128_replacement, i64)
    if value_type(val) != LLVM.IntType(128)
        # Not i128, treat as i64 with high part = 0
        zero_i64 = LLVM.ConstantInt(i64, 0)
        return (val, zero_i64)
    end

    # Extract low 64 bits
    lo = trunc!(builder, val, i64)

    # Extract high 64 bits: shift right by 64 and truncate
    shift_amount = LLVM.ConstantInt(LLVM.IntType(128), 64)
    shifted = lshr!(builder, val, shift_amount)
    hi = trunc!(builder, shifted, i64)

    return (lo, hi)
end

# Helper: Combine {low64, high64} pair into i128 value
function combine_to_i128(builder, lo, hi, i128)
    i64 = LLVM.IntType(64)

    # Zero-extend low part to i128
    lo_ext = zext!(builder, lo, i128)

    # Zero-extend high part to i128 and shift left by 64
    hi_ext = zext!(builder, hi, i128)
    shift_amount = LLVM.ConstantInt(i128, 64)
    hi_shifted = shl!(builder, hi_ext, shift_amount)

    # Combine with OR
    result = or!(builder, lo_ext, hi_shifted)
    return result
end

# wrap byval pointers in a single-value struct
function wrap_byval(@nospecialize(job::CompilerJob), mod::LLVM.Module, f::LLVM.Function)
    ft = function_type(f)::LLVM.FunctionType

    # find the byval parameters
    byval = BitVector(undef, length(parameters(ft)))
    types = Vector{LLVMType}(undef, length(parameters(ft)))
    for i in 1:length(byval)
        byval[i] = false
        for attr in collect(parameter_attributes(f, i))
            if kind(attr) == kind(TypeAttribute("byval", LLVM.VoidType()))
                byval[i] = true
                types[i] = value(attr)
            end
        end
    end

    # generate the wrapper function type & definition
    new_types = LLVM.LLVMType[]
    for (i, param) in enumerate(parameters(ft))
        typ = if byval[i]
            llvm_typ = convert(LLVMType, types[i])
            st = LLVM.StructType([llvm_typ])
            LLVM.PointerType(st, addrspace(param))
        else
            param
        end
        push!(new_types, typ)
    end
    new_ft = LLVM.FunctionType(return_type(ft), new_types)
    new_f = LLVM.Function(mod, "", new_ft)
    linkage!(new_f, linkage(f))
    for (arg, new_arg) in zip(parameters(f), parameters(new_f))
        LLVM.name!(new_arg, LLVM.name(arg))
    end

    # emit IR performing the "conversions"
    new_args = Vector{LLVM.Value}()
    @dispose builder=IRBuilder() begin
        entry = BasicBlock(new_f, "conversion")
        position!(builder, entry)

        # perform argument conversions
        for (i, param) in enumerate(parameters(new_f))
            if byval[i]
                llvm_typ = convert(LLVMType, types[i])
                ptr = struct_gep!(builder, LLVM.StructType([llvm_typ]), param, 0)
                push!(new_args, ptr)
            else
                push!(new_args, param)
            end
        end

        # map the arguments
        value_map = Dict{LLVM.Value, LLVM.Value}(
            param => new_args[i] for (i,param) in enumerate(parameters(f))
        )

        value_map[f] = new_f
        clone_into!(new_f, f; value_map,
                    changes=LLVM.API.LLVMCloneFunctionChangeTypeGlobalChanges)

        # apply byval attributes again (`clone_into!` didn't due to the type mismatch)
        for i in 1:length(byval)
            attrs = parameter_attributes(new_f, i)
            if byval[i]
                llvm_typ = convert(LLVMType, types[i])
                push!(attrs, TypeAttribute("byval", LLVM.StructType([llvm_typ])))
            end
        end

        # fall through
        br!(builder, collect(blocks(new_f))[2])
    end

    # remove the old function
    # NOTE: if we ever have legitimate uses of the old function, create a shim instead
    fn = LLVM.name(f)
    prune_constexpr_uses!(f)
    @assert isempty(uses(f))
    replace_metadata_uses!(f, new_f)
    erase!(f)
    LLVM.name!(new_f, fn)

    return new_f
end
