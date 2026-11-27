# moe-combine-v4-ext host build: def + infershape + tiling (v2 tiling incl. K<=32/N<=2048 ext)
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE
        moe_combine_v4_ext_def.cpp
    )
endif()

add_modules_sources(
    OP_API_INDEPENDENT ON
    OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
    OPTYPE moe_combine_v4_ext ACLNNTYPE aclnn_inner)

set(SUB_MC2_COMPILE TRUE PARENT_SCOPE)
set(MC2_OPT ON PARENT_SCOPE)
# combine kernel/tiling 依赖 dispatch ext 的 kernel 头（配对协议结构）与 mc2 公共件
set(moe_combine_v4_ext_depends mc2/common mc2/3rd mc2/moe_dispatch_v4_ext PARENT_SCOPE)

target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/op_tiling
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
    ${OPS_TRANSFORMER_DIR}/mc2/common/utils
    ${OPS_TRANSFORMER_DIR}/mc2/common/op_host
    ${OPS_TRANSFORMER_DIR}/mc2/common/op_host/op_tiling
    ${OPS_TRANSFORMER_DIR}/mc2/common/op_kernel
    ${OPS_TRANSFORMER_DIR}/mc2/3rd
    ${OPS_TRANSFORMER_DIR}/mc2/moe_dispatch_v4_ext/op_host
    ${OPS_TRANSFORMER_DIR}/mc2/moe_dispatch_v4_ext/op_host/op_tiling
)
target_include_directories(${OPHOST_NAME}_infer_obj PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc
    ${OPS_TRANSFORMER_DIR}/mc2/common/utils
    ${OPS_TRANSFORMER_DIR}/mc2/common/op_host
    ${OPS_TRANSFORMER_DIR}/mc2/common/op_host/op_tiling
    ${OPS_TRANSFORMER_DIR}/mc2/common/op_kernel
    ${OPS_TRANSFORMER_DIR}/mc2/3rd
)
target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE
    ${OPS_TRANSFORMER_DIR}/mc2/common/op_api
    ${OPS_TRANSFORMER_DIR}/mc2/common/utils
    ${OPS_TRANSFORMER_DIR}/mc2/common/op_kernel
    ${OPS_TRANSFORMER_DIR}/mc2/3rd
)
