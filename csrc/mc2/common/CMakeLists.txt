# moe-dispatch-v4-ext: trimmed mc2 common (vendored from ops-transformer mc2/common).
# 只编译 dispatch/combine v4 ext 实际引用的公共模块：tiling 基础、HCCL 拓扑、日志、Mc2Context。
if (BUILD_OPEN_PROJECT)
    file(GLOB MC2_COMMON_TILING_SRCS
        utils/mc2_log.cpp
        utils/mc2_hcom_topo_info.cpp
        op_host/op_tiling/moe_tiling_base.cpp
        op_host/op_tiling/mc2_tiling_utils.cpp
    )
    if (MC2_COMMON_TILING_SRCS)
        add_tiling_modules()
        target_sources(${OPHOST_NAME}_tiling_obj PRIVATE ${MC2_COMMON_TILING_SRCS})
        target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/utils
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host/op_tiling
            ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
            ${CMAKE_CURRENT_SOURCE_DIR}/../3rd
        )
    endif()

    # moe-dispatch-v4-ext: 只需 Mc2Context（dispatch/combine V4 MTE 路径）；
    # mc2_aclnn_util.cpp 依赖 3rd matmul util 全树，ext 路径用不到，不编译。
    file(GLOB MC2_COMMON_OPAPI_SRCS
        op_api/mc2_context.cpp
    )
    if (MC2_COMMON_OPAPI_SRCS)
        add_opapi_modules()
        # 与 ops-transformer 一致：opapi 目标需要 OP_LOG_LIBOPAPI_ONLY 使 mc2_log_compat.h 走 opdev 兼容分支
        target_compile_definitions(${OPHOST_NAME}_opapi_obj PRIVATE OP_LOG_LIBOPAPI_ONLY)
        target_sources(${OPHOST_NAME}_opapi_obj PRIVATE ${MC2_COMMON_OPAPI_SRCS})
        target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/op_api
            ${CMAKE_CURRENT_SOURCE_DIR}/utils
            ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
            ${CMAKE_CURRENT_SOURCE_DIR}/../3rd
        )
    endif()
endif()
