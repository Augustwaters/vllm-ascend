/*
 * moe-combine-v4-ext: torch binding adapter for the custom MoeCombineV4Ext op
 * (ascend950, commAlg="" MTE, extended domain K<=32/N<=2048).
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef MOE_COMBINE_V4_EXT_TORCH_ADPT_H
#define MOE_COMBINE_V4_EXT_TORCH_ADPT_H

namespace vllm_ascend {

namespace {

// 所有入参张量必须在同一张卡上（以 expand_x 的设备为准），与 torch_npu 内置 MC2 op 封装层的检查对齐。
// 没有这项检查时，入参放错卡不会报错，kernel 会拿着别的设备上的地址执行（issues/007）。
inline void CheckCombineInputsSameDevice(
    const at::Tensor &expand_x, const at::Tensor &expert_ids, const at::Tensor &assist_info_for_combine,
    const at::Tensor &ep_send_counts, const at::Tensor &expert_scales, const c10::optional<at::Tensor> &tp_send_counts,
    const c10::optional<at::Tensor> &x_active_mask, const c10::optional<at::Tensor> &expand_scales,
    const c10::optional<at::Tensor> &ori_x, const c10::optional<at::Tensor> &const_expert_alpha1,
    const c10::optional<at::Tensor> &const_expert_alpha2, const c10::optional<at::Tensor> &const_expert_v)
{
    const c10::Device dev = expand_x.device();
    const std::pair<const char *, const at::Tensor *> inputs[] = {
        {"expert_ids", &expert_ids},
        {"assist_info_for_combine", &assist_info_for_combine},
        {"ep_send_counts", &ep_send_counts},
        {"expert_scales", &expert_scales},
        {"tp_send_counts", tp_send_counts.has_value() ? &tp_send_counts.value() : nullptr},
        {"x_active_mask", x_active_mask.has_value() ? &x_active_mask.value() : nullptr},
        {"expand_scales", expand_scales.has_value() ? &expand_scales.value() : nullptr},
        {"ori_x", ori_x.has_value() ? &ori_x.value() : nullptr},
        {"const_expert_alpha_1", const_expert_alpha1.has_value() ? &const_expert_alpha1.value() : nullptr},
        {"const_expert_alpha_2", const_expert_alpha2.has_value() ? &const_expert_alpha2.value() : nullptr},
        {"const_expert_v", const_expert_v.has_value() ? &const_expert_v.value() : nullptr}};
    for (const auto &input : inputs) {
        if (input.second != nullptr) {
            TORCH_CHECK(input.second->device() == dev,
                        "Expected all tensors to be on the same device, but got ", input.first,
                        " is on ", input.second->device(), ", different from other tensors on ", dev,
                        " (when checking argument in method wrapper__moe_combine_v4_ext)");
        }
    }
}

} // namespace

at::Tensor moe_combine_v4_ext(
    const at::Tensor &expand_x, const at::Tensor &expert_ids, const at::Tensor &assist_info_for_combine,
    const at::Tensor &ep_send_counts, const at::Tensor &expert_scales, const c10::optional<at::Tensor> &tp_send_counts,
    const c10::optional<at::Tensor> &x_active_mask, const c10::optional<at::Tensor> &expand_scales,
    c10::string_view group_ep, int64_t ep_world_size, int64_t ep_rank_id, int64_t moe_expert_num,
    c10::string_view group_tp, int64_t tp_world_size, int64_t tp_rank_id, int64_t expert_shard_type,
    int64_t shared_expert_num, int64_t shared_expert_rank_num, int64_t global_bs, int64_t out_dtype,
    int64_t comm_quant_mode, int64_t group_list_type, c10::string_view comm_alg,
    const c10::optional<at::Tensor> &ori_x, const c10::optional<at::Tensor> &const_expert_alpha1,
    const c10::optional<at::Tensor> &const_expert_alpha2, const c10::optional<at::Tensor> &const_expert_v,
    int64_t zero_expert_num, int64_t copy_expert_num, int64_t const_expert_num)
{
    CheckCombineInputsSameDevice(expand_x, expert_ids, assist_info_for_combine, ep_send_counts, expert_scales,
                                 tp_send_counts, x_active_mask, expand_scales, ori_x, const_expert_alpha1,
                                 const_expert_alpha2, const_expert_v);
    // 特殊专家：与 torch_npu 内置 op 的同名参数一致（缺省 0 / None = 行为与此前完全相同）。
    // 合法专家 id：[0, moe_expert_num) 为 MoE 专家，[moe_expert_num, +zero) 零专家（不贡献），其后 copy（输出 = 权重 × ori_x）、
    // const（输出 = 权重 × (a1·ori_x + a2·const_expert_v[c])，(a1, a2) = softmax(Σ Wc1[c]·ori_x, Σ Wc2[c]·ori_x)）。
    // copy / const 场景必传 ori_x (BS, H)；constExpertNum != 0 时必传 const_expert_alpha_1 / _2 / const_expert_v (constExpertNum, H)。
    TORCH_CHECK(zero_expert_num >= 0 && copy_expert_num >= 0 && const_expert_num >= 0,
                "zero_expert_num / copy_expert_num / const_expert_num must be >= 0, but got ", zero_expert_num, " / ",
                copy_expert_num, " / ", const_expert_num, " (when checking argument in method wrapper__moe_combine_v4_ext)");
    TORCH_CHECK(copy_expert_num == 0 || ori_x.has_value(),
                "ori_x is required when copy_expert_num > 0 (when checking argument in method wrapper__moe_combine_v4_ext)");
    TORCH_CHECK(const_expert_num == 0 ||
                    (const_expert_alpha1.has_value() && const_expert_alpha2.has_value() && const_expert_v.has_value() &&
                     ori_x.has_value()),
                "ori_x / const_expert_alpha_1 / const_expert_alpha_2 / const_expert_v are required when const_expert_num > 0 "
                "(when checking argument in method wrapper__moe_combine_v4_ext)");
    const int64_t bs = expert_ids.size(0);
    const int64_t h = expand_x.size(1);
    const at::ScalarType out_scalar_type =
        (out_dtype >= 0) ? static_cast<at::ScalarType>(out_dtype) : expand_x.scalar_type();
    auto x_out = at::empty({bs, h}, expand_x.options().dtype(out_scalar_type));

    c10::optional<at::Tensor> null_tensor; // 未使用的 optional 输入

    char *group_ep_ptr = const_cast<char *>(group_ep.data());
    char *group_tp_ptr = const_cast<char *>(group_tp.data());
    char *comm_alg_ptr = const_cast<char *>(comm_alg.data());

    EXEC_NPU_CMD(aclnnMoeCombineV4Ext,
                 expand_x,
                 expert_ids,
                 assist_info_for_combine,
                 ep_send_counts,
                 expert_scales,
                 tp_send_counts,
                 x_active_mask,
                 null_tensor,  // activation_scale
                 null_tensor,  // weight_scale
                 null_tensor,  // group_list
                 expand_scales,
                 null_tensor,  // shared_expert_x
                 null_tensor,  // elastic_info
                 ori_x,
                 const_expert_alpha1,
                 const_expert_alpha2,
                 const_expert_v,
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
                 global_bs,
                 out_dtype,
                 comm_quant_mode,
                 group_list_type,
                 comm_alg_ptr,
                 zero_expert_num,
                 copy_expert_num,
                 const_expert_num,
                 x_out);

    return x_out;
}

} // namespace vllm_ascend

#endif // MOE_COMBINE_V4_EXT_TORCH_ADPT_H
