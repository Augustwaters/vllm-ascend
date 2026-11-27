/**
 * moe-dispatch-v4-ext: custom op aclnn wrapper (V4-compatible signature).
 * Mirrors CANN aclnnMoeDistributeDispatchV4 A5 MTE path (commAlg=""):
 * Mc2Context tensor + inner V3-style op call + Nnopbase MTE server type.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include "aclnn_moe_dispatch_v4_ext.h"

#include <cstring>
#include <string>

#include "aclnn_kernels/common/op_error_check.h"
#include "securec.h"
#include "opdev/op_log.h"
#include "mc2_context.h"

#define HCCL_CHANNEL_SUPPORT_VERSION 89999700
#if __has_include("version/hcomm_version.h")
#include "version/hcomm_version.h"
#else
#define HCOMM_VERSION_NUM (HCCL_CHANNEL_SUPPORT_VERSION)
#endif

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

// V3-style inner signature (generated from MoeDispatchV4Ext def at package build time)
extern aclnnStatus aclnnInnerMoeDispatchV4ExtGetWorkspaceSize(
    const aclTensor *context, const aclTensor *x, const aclTensor *expertIds, const aclTensor *scalesOptional,
    const aclTensor *xActiveMaskOptional, const aclTensor *expertScalesOptional, const aclTensor *elasticInfoOptional,
    const aclTensor *performanceInfoOptional, int64_t epWorldSize, int64_t epRankId, int64_t moeExpertNum,
    int64_t cclBufferSize, int64_t tpWorldSize, int64_t tpRankId, int64_t expertShardType, int64_t sharedExpertNum,
    int64_t sharedExpertRankNum, int64_t quantMode, int64_t globalBs, int64_t expertTokenNumsType,
    char *commAlgOptional, int64_t zeroExpertNum, int64_t copyExpertNum, int64_t constExpertNum, int64_t yDtype,
    const aclTensor *expandXOut, const aclTensor *dynamicScalesOut, const aclTensor *assistInfoForCombineOut,
    const aclTensor *expertTokenNumsOut, const aclTensor *epRecvCountOut, const aclTensor *tpRecvCountOut,
    const aclTensor *expandScalesOut, uint64_t *workspaceSize, aclOpExecutor **executor);

extern aclnnStatus aclnnInnerMoeDispatchV4Ext(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                              aclrtStream stream);
} // namespace

extern "C" void __attribute__((weak)) NnopbaseSetHcclServerType(void *executor, NnopbaseHcclServerType sType);

aclnnStatus aclnnMoeDispatchV4ExtGetWorkspaceSize(
    const aclTensor *x, const aclTensor *expertIds, const aclTensor *scalesOptional,
    const aclTensor *xActiveMaskOptional, const aclTensor *expertScalesOptional, const aclTensor *elasticInfoOptional,
    const aclTensor *performanceInfoOptional, const char *groupEp, int64_t epWorldSize, int64_t epRankId,
    int64_t moeExpertNum, const char *groupTp, int64_t tpWorldSize, int64_t tpRankId, int64_t expertShardType,
    int64_t sharedExpertNum, int64_t sharedExpertRankNum, int64_t quantMode, int64_t globalBs,
    int64_t expertTokenNumsType, const char *commAlg, int64_t zeroExpertNum, int64_t copyExpertNum,
    int64_t constExpertNum, aclTensor *expandXOut, aclTensor *dynamicScalesOut, aclTensor *assistInfoForCombineOut,
    aclTensor *expertTokenNumsOut, aclTensor *epRecvCountsOut, aclTensor *tpRecvCountsOut, aclTensor *expandScalesOut,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    (void)groupTp; // TP 域预留参数，V4 ext 不支持
    OP_LOGD("", "aclnnMoeDispatchV4Ext WorkspaceSize start");
    CHECK_RET(x != nullptr && expertIds != nullptr && expandXOut != nullptr && assistInfoForCombineOut != nullptr &&
                  expertTokenNumsOut != nullptr && epRecvCountsOut != nullptr,
              ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(groupEp != nullptr && strnlen(groupEp, HCCL_GROUP_NAME_MAX) > 0, ACLNN_ERR_PARAM_NULLPTR);

    char commAlgBuf[HCCL_GROUP_NAME_MAX] = {0};
    if (commAlg != nullptr) {
        (void)strncpy_s(commAlgBuf, HCCL_GROUP_NAME_MAX, commAlg, HCCL_GROUP_NAME_MAX - 1);
    }
    // commAlg="ccu" 不在本扩展支持域（K<=32/N<=2048 仅覆盖 commAlg="" MTE 路径）
    CHECK_RET(commAlg == nullptr || std::strcmp(commAlg, "ccu") != 0, ACLNN_ERR_PARAM_INVALID);

    int64_t yDtype = expandXOut->GetDataType();
    aclTensor *mc2Context = nullptr;
    uint64_t hcclBuffSize = 0;
    const char *opName = "moe_distribute_v2"; // 与 CANN V4 共享 context 命名
    auto ctxRet = Mc2Aclnn::Mc2Context::GetMc2ContextTensor(groupEp, opName, hcclBuffSize, mc2Context);
    CHECK_RET(ctxRet == ACLNN_SUCCESS, ctxRet);

    aclnnStatus ret = aclnnInnerMoeDispatchV4ExtGetWorkspaceSize(
        mc2Context, x, expertIds, scalesOptional, xActiveMaskOptional, expertScalesOptional, elasticInfoOptional,
        performanceInfoOptional, epWorldSize, epRankId, moeExpertNum, static_cast<int64_t>(hcclBuffSize), tpWorldSize,
        tpRankId, expertShardType, sharedExpertNum, sharedExpertRankNum, quantMode, globalBs, expertTokenNumsType,
        commAlgBuf, zeroExpertNum, copyExpertNum, constExpertNum, yDtype, expandXOut, dynamicScalesOut,
        assistInfoForCombineOut, expertTokenNumsOut, epRecvCountsOut, tpRecvCountsOut, expandScalesOut, workspaceSize,
        executor);

    if (NnopbaseSetHcclServerType != nullptr) {
        NnopbaseSetHcclServerType(*executor, NNOPBASE_HCCL_SERVER_TYPE_MTE);
    }
    return ret;
}

aclnnStatus aclnnMoeDispatchV4Ext(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                  aclrtStream stream)
{
    OP_LOGD("", "aclnnMoeDispatchV4Ext start");
    return aclnnInnerMoeDispatchV4Ext(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
