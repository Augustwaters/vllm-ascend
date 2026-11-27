/*
 * moe-dispatch-v4-ext: torch binding adapter for the custom MoeDispatchV4Ext op
 * (ascend950, commAlg="" MTE, extended domain K<=32/N<=2048).
 * Licensed under the Apache License, Version 2.0.
 *
 * 输出 shape/dtype 规则镜像 op_host/moe_dispatch_v4_ext_infershape.cpp，
 * 仅覆盖 vllm_ascend MC2 路径配置空间：shared_expert_rank_num=0、无 elastic_info。
 */
#ifndef MOE_DISPATCH_V4_EXT_TORCH_ADPT_H
#define MOE_DISPATCH_V4_EXT_TORCH_ADPT_H

namespace vllm_ascend {

namespace {
constexpr int64_t ASSIST_INFO_NUM_PER_A = 128;
constexpr int64_t PER_GROUP_SIZE = 128;
constexpr int64_t MX_QUANT_SIZE = 32;

inline at::ScalarType DispatchExpandXDtype(const at::Tensor &x, int64_t quant_mode, int64_t y_dtype)
{
    if (y_dtype >= 0) {
        return static_cast<at::ScalarType>(y_dtype);
    }
    // quant_mode: 1=static 2=pertoken 3=pergroup -> int8；4/5=mx -> fp8_e4m3fn；0=非量化与 x 同
    if (quant_mode == 1 || quant_mode == 2 || quant_mode == 3) {
        return at::kChar;
    }
    if (quant_mode == 4 || quant_mode == 5) {
        return at::kFloat8_e4m3fn;
    }
    return x.scalar_type();
}

// 所有入参张量必须在同一张卡上（以 x 的设备为准），与 torch_npu 内置 MC2 op 封装层的检查对齐。
// 没有这项检查时，入参放错卡不会报错，kernel 会拿着别的设备上的地址执行（issues/007）。
inline void CheckDispatchInputsSameDevice(
    const at::Tensor &x, const at::Tensor &expert_ids, const c10::optional<at::Tensor> &scales,
    const c10::optional<at::Tensor> &x_active_mask, const c10::optional<at::Tensor> &expert_scales)
{
    const c10::Device dev = x.device();
    const std::pair<const char *, const at::Tensor *> inputs[] = {
        {"expert_ids", &expert_ids},
        {"scales", scales.has_value() ? &scales.value() : nullptr},
        {"x_active_mask", x_active_mask.has_value() ? &x_active_mask.value() : nullptr},
        {"expert_scales", expert_scales.has_value() ? &expert_scales.value() : nullptr}};
    for (const auto &input : inputs) {
        if (input.second != nullptr) {
            TORCH_CHECK(input.second->device() == dev,
                        "Expected all tensors to be on the same device, but got ", input.first,
                        " is on ", input.second->device(), ", different from other tensors on ", dev,
                        " (when checking argument in method wrapper__moe_dispatch_v4_ext)");
        }
    }
}
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> moe_dispatch_v4_ext(
    const at::Tensor &x, const at::Tensor &expert_ids, const c10::optional<at::Tensor> &scales,
    const c10::optional<at::Tensor> &x_active_mask, const c10::optional<at::Tensor> &expert_scales,
    c10::string_view group_ep, int64_t ep_world_size, int64_t ep_rank_id, int64_t moe_expert_num,
    c10::string_view group_tp, int64_t tp_world_size, int64_t tp_rank_id, int64_t expert_shard_type,
    int64_t shared_expert_num, int64_t shared_expert_rank_num, int64_t quant_mode, int64_t global_bs,
    int64_t expert_token_nums_type, c10::string_view comm_alg, int64_t y_dtype, int64_t zero_expert_num,
    int64_t copy_expert_num, int64_t const_expert_num)
{
    CheckDispatchInputsSameDevice(x, expert_ids, scales, x_active_mask, expert_scales);
    // 特殊专家个数：与 torch_npu 内置 op 的同名参数一致（缺省 0 = 行为与此前完全相同）。
    // 合法专家 id：[0, moe_expert_num) 为 MoE 专家，[moe_expert_num, +zero) 零专家，其后 copy、const（combine 侧处理）；
    // 约束 K <= moe_expert_num + zero + copy + const 由 Host(Tiling) 校验。
    TORCH_CHECK(zero_expert_num >= 0 && copy_expert_num >= 0 && const_expert_num >= 0,
                "zero_expert_num / copy_expert_num / const_expert_num must be >= 0, but got ", zero_expert_num, " / ",
                copy_expert_num, " / ", const_expert_num, " (when checking argument in method wrapper__moe_dispatch_v4_ext)");
    const int64_t bs = expert_ids.size(0);
    const int64_t k = expert_ids.size(1);
    const int64_t h = x.size(1);
    const int64_t local_expert_num = moe_expert_num / ep_world_size;
    const int64_t global_bs_real = (global_bs == 0) ? (bs * ep_world_size) : global_bs;
    const int64_t a = global_bs_real * std::min(local_expert_num, k);
    const bool has_expert_scales = expert_scales.has_value();

    auto expand_x = at::empty({a, h}, x.options().dtype(DispatchExpandXDtype(x, quant_mode, y_dtype)));

    at::Tensor dynamic_scales;
    if (quant_mode == 3) { // pergroup
        dynamic_scales = at::empty({a, (h + PER_GROUP_SIZE - 1) / PER_GROUP_SIZE}, x.options().dtype(at::kFloat));
    } else if (quant_mode == 4 || quant_mode == 5) { // mx quant: e8m0 scales
        dynamic_scales = at::empty({a, ((h + MX_QUANT_SIZE - 1) / MX_QUANT_SIZE + 1) / 2 * 2},
                                   x.options().dtype(at::kFloat8_e8m0fnu));
    } else if (quant_mode == 0 && scales.has_value()) {
        dynamic_scales = at::empty({a, scales->size(1)}, scales->options());
    } else {
        dynamic_scales = at::empty({a}, x.options().dtype(at::kFloat));
    }

    auto assist_info = at::empty({a * ASSIST_INFO_NUM_PER_A}, x.options().dtype(at::kInt));
    auto expert_token_nums = at::empty({local_expert_num}, x.options().dtype(at::kLong));
    auto ep_recv_counts = at::empty({ep_world_size * local_expert_num}, x.options().dtype(at::kInt));
    auto tp_recv_counts = at::empty({std::max(tp_world_size, static_cast<int64_t>(1))}, x.options().dtype(at::kInt));
    auto expand_scales = at::empty({has_expert_scales ? a : 0}, x.options().dtype(at::kFloat));

    c10::optional<at::Tensor> null_tensor; // 未使用的 optional 输入（elastic_info / performance_info）

    char *group_ep_ptr = const_cast<char *>(group_ep.data());
    char *group_tp_ptr = const_cast<char *>(group_tp.data());
    char *comm_alg_ptr = const_cast<char *>(comm_alg.data());

    EXEC_NPU_CMD(aclnnMoeDispatchV4Ext,
                 x,
                 expert_ids,
                 scales,
                 x_active_mask,
                 expert_scales,
                 null_tensor,  // elastic_info
                 null_tensor,  // performance_info
                 group_ep_ptr,
                 ep_world_size,
                 ep_rank_id,
                 moe_expert_num,
                 group_tp_ptr,
                 tp_world_size,
                 tp_rank_id,
                 expert_shard_type,
                 shared_expert_num,
                 shared_expert_rank_num,
                 quant_mode,
                 global_bs,
                 expert_token_nums_type,
                 comm_alg_ptr,
                 zero_expert_num,
                 copy_expert_num,
                 const_expert_num,
                 expand_x,
                 dynamic_scales,
                 assist_info,
                 expert_token_nums,
                 ep_recv_counts,
                 tp_recv_counts,
                 expand_scales);

    return std::make_tuple(expand_x, dynamic_scales, assist_info, expert_token_nums, ep_recv_counts, tp_recv_counts,
                           expand_scales);
}

} // namespace vllm_ascend

#endif // MOE_DISPATCH_V4_EXT_TORCH_ADPT_H
