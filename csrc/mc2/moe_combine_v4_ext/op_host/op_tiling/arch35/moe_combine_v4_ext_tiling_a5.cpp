/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_distribute_combine_v3_tiling_a5.cpp
 * \brief
 */

#include "moe_combine_v4_ext_tiling_a5.h"
#include "moe_distribute_combine_tiling_arch35.h"
#include "op_host/op_tiling/mc2_tiling_utils.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "mc2_log.h"
#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"
#include "platform/platform_infos_def.h"
#include "mc2_hcom_topo_info.h"
#include "mc2_exception_dump.h"
namespace optiling {
ge::graphStatus MoeCombineV4ExtTilingFuncA5::MoeDistributeCombineV2TilingFuncNew(gert::TilingContext *context,
                                                                                        const CombineV2Config &config)
{
    MoeDistributeCombineV2TilingFuncA5 funcA5;
    return funcA5.MoeDistributeCombineV2TilingFuncNew(context, config);
}

struct MoeCombineV4ExtCompileInfo {};
static ge::graphStatus TilingParseForMoeCombineV4Ext(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeCombineV4ExtTilingFuncImplA5(gert::TilingContext *context)
{
    MoeCombineV4ExtTilingFuncA5 impl;
    return impl.MoeCombineV4ExtTilingFunc(context);
}

IMPL_OP_OPTILING(MoeCombineV4Ext)
    .Tiling(MoeCombineV4ExtTilingFuncImplA5)
    .TilingParse<MoeCombineV4ExtCompileInfo>(TilingParseForMoeCombineV4Ext);
} // namespace optiling
