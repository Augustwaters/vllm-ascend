/**
 * moe-combine-v4-ext: custom op aclnn wrapper (V4-compatible signature).
 * Mirrors CANN aclnnMoeDistributeCombineV4 A5 MTE path (commAlg=""):
 * Mc2Context tensor + inner V3-style op call + Nnopbase MTE server type.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include "aclnn_moe_combine_v4_ext.h"

#include <cstring>
#include <string>

#include "aclnn_kernels/common/op_error_check.h"
#include "securec.h"
#include "opdev/op_log.h"
#include "mc2_context.h"

#ifdef __cplusplus
extern "C" {
#endif

namespace {
constexpr size_t HCCL_GROUP_NAME_MAX = 128U;

enum NnopbaseHcclServerType {
    NNOPBASE_HCCL_SERVER_TYPE_AICPU = 0,
    NNOPBASE_HCCL_SERVER_TYPE_MTE,
    NNOPBASE_HCCL_SERVER_TYPE_END
};

// V3-style inner signature (generated from MoeCombineV4Ext def at package build time)
extern aclnnStatus aclnnInnerMoeCombineV4ExtGetWorkspaceSize(
    const aclTensor *context, const aclTensor *expandX, const aclTensor *expertIds,
    const aclTensor *assistInfoForCombine, const aclTensor *epSendCounts, const aclTensor *expertScales,
    const aclTensor *tpSendCountsOptional, const aclTensor *xActiveMaskOptional,
    const aclTensor *activationScaleOptional, const aclTensor *weightScaleOptional, const aclTensor *groupListOptional,
    const aclTensor *expandScalesOptional, const aclTensor *sharedExpertXOptional, const aclTensor *elasticInfoOptional,
    const aclTensor *oriXOptional, const aclTensor *constExpertAlpha1Optional, const aclTensor *constExpertAlpha2Optional,
    const aclTensor *constExpertVOptional, const aclTensor *performanceInfoOptional, int64_t epWorldSize,
    int64_t epRankId, int64_t moeExpertNum, int64_t cclBufferSize, int64_t tpWorldSize, int64_t tpRankId,
    int64_t expertShardType, int64_t sharedExpertNum, int64_t sharedExpertRankNum, int64_t globalBs, int64_t outDtype,
    int64_t commQuantMode, int64_t groupListType, char *commAlgOptional, int64_t zeroExpertNum, int64_t copyExpertNum,
    int64_t constExpertNum, const aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);

extern aclnnStatus aclnnInnerMoeCombineV4Ext(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                             aclrtStream stream);
} // namespace

extern "C" void __attribute__((weak)) NnopbaseSetHcclServerType(void *executor, NnopbaseHcclServerType sType);

aclnnStatus aclnnMoeCombineV4ExtGetWorkspaceSize(
    const aclTensor *expandX, const aclTensor *expertIds, const aclTensor *assistInfoForCombine,
    const aclTensor *epSendCounts, const aclTensor *expertScales, const aclTensor *tpSendCountsOptional,
    const aclTensor *xActiveMaskOptional, const aclTensor *activationScaleOptional,
    const aclTensor *weightScaleOptional, const aclTensor *groupListOptional, const aclTensor *expandScalesOptional,
    const aclTensor *sharedExpertXOptional, const aclTensor *elasticInfoOptional, const aclTensor *oriXOptional,
    const aclTensor *constExpertAlpha1Optional, const aclTensor *constExpertAlpha2Optional,
    const aclTensor *constExpertVOptional, const aclTensor *performanceInfoOptional, const char *groupEp,
    int64_t epWorldSize, int64_t epRankId, int64_t moeExpertNum, const char *groupTp, int64_t tpWorldSize,
    int64_t tpRankId, int64_t expertShardType, int64_t sharedExpertNum, int64_t sharedExpertRankNum, int64_t globalBs,
    int64_t outDtype, int64_t commQuantMode, int64_t groupListType, const char *commAlg, int64_t zeroExpertNum,
    int64_t copyExpertNum, int64_t constExpertNum, aclTensor *xOut, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    (void)groupTp; // TP 域预留参数
    OP_LOGD("", "aclnnMoeCombineV4Ext WorkspaceSize start");
    CHECK_RET(expandX != nullptr && expertIds != nullptr && assistInfoForCombine != nullptr && xOut != nullptr,
              ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(groupEp != nullptr && strnlen(groupEp, HCCL_GROUP_NAME_MAX) > 0, ACLNN_ERR_PARAM_NULLPTR);

    char commAlgBuf[HCCL_GROUP_NAME_MAX] = {0};
    if (commAlg != nullptr) {
        (void)strncpy_s(commAlgBuf, HCCL_GROUP_NAME_MAX, commAlg, HCCL_GROUP_NAME_MAX - 1);
    }
    // commAlg="ccu" 不在本扩展支持域（K<=32/N<=2048 仅覆盖 commAlg="" MTE 路径）
    CHECK_RET(commAlg == nullptr || std::strcmp(commAlg, "ccu") != 0, ACLNN_ERR_PARAM_INVALID);

    aclTensor *mc2Context = nullptr;
    uint64_t hcclBuffSize = 0;
    const char *opName = "moe_distribute_v2"; // 与 CANN V4 共享 context 命名
    auto ctxRet = Mc2Aclnn::Mc2Context::GetMc2ContextTensor(groupEp, opName, hcclBuffSize, mc2Context);
    CHECK_RET(ctxRet == ACLNN_SUCCESS, ctxRet);

    // outDtype 以 xOut 实际 dtype 为准（ge::DataType），避免调用侧枚举口径不一致
    const int64_t outDtypeGe = static_cast<int64_t>(xOut->GetDataType());
    (void)outDtype;

    aclnnStatus ret = aclnnInnerMoeCombineV4ExtGetWorkspaceSize(
        mc2Context, expandX, expertIds, assistInfoForCombine, epSendCounts, expertScales, tpSendCountsOptional,
        xActiveMaskOptional, activationScaleOptional, weightScaleOptional, groupListOptional, expandScalesOptional,
        sharedExpertXOptional, elasticInfoOptional, oriXOptional, constExpertAlpha1Optional, constExpertAlpha2Optional,
        constExpertVOptional, performanceInfoOptional, epWorldSize, epRankId, moeExpertNum,
        static_cast<int64_t>(hcclBuffSize), tpWorldSize, tpRankId, expertShardType, sharedExpertNum,
        sharedExpertRankNum, globalBs, outDtypeGe, commQuantMode, groupListType, commAlgBuf, zeroExpertNum,
        copyExpertNum, constExpertNum, xOut, workspaceSize, executor);

    if (NnopbaseSetHcclServerType != nullptr) {
        NnopbaseSetHcclServerType(*executor, NNOPBASE_HCCL_SERVER_TYPE_MTE);
    }
    return ret;
}

aclnnStatus aclnnMoeCombineV4Ext(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                 aclrtStream stream)
{
    OP_LOGD("", "aclnnMoeCombineV4Ext start");
    return aclnnInnerMoeCombineV4Ext(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
