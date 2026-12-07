#include "types.glsl"

#extension GL_EXT_shader_16bit_storage : require

#include "rope_params.glsl"

layout(local_size_x = 1, local_size_y_id = 0, local_size_z = 1) in;

// false: one invocation per pair, grid x = flattened row, grid y = pairs.
// true:  one workgroup per (i1, i2, i3) row from the 3D grid, invocations loop over the
//        row's pairs, workgroups loop over rows past the grid limits; no index divisions.
layout(constant_id = 1) const bool ROPE_ROW_LOOP = false;

layout (binding = 0) readonly buffer X {A_TYPE rope_data_a[];};
layout (binding = 1) readonly buffer Y {int rope_data_pos[];};
layout (binding = 2) readonly buffer Z {float rope_data_ff[];};
layout (binding = 3) writeonly buffer D {ROPE_D_TYPE rope_data_d[];};
layout (binding = 4) readonly buffer I {uvec2 rope_data_i[];}; // indices for set_rows


layout (push_constant) uniform parameter {
    rope_params pc;
};


#define ROPE_MAIN(ROPE_FN)                                                                              \
void main() {                                                                                           \
    if (ROPE_ROW_LOOP) {                                                                                \
        const uint rows_per_i3 = pc.ne01 * pc.ne02;                                                     \
        for (uint i3 = gl_WorkGroupID.z; i3 * rows_per_i3 < pc.nrows; i3 += gl_NumWorkGroups.z) {       \
            for (uint i2 = gl_WorkGroupID.y; i2 < pc.ne02; i2 += gl_NumWorkGroups.y) {                  \
                for (uint i1 = gl_WorkGroupID.x; i1 < pc.ne01; i1 += gl_NumWorkGroups.x) {              \
                    for (uint i0 = 2*gl_LocalInvocationID.y; i0 < pc.ne00; i0 += 2*gl_WorkGroupSize.y) { \
                        ROPE_FN(i0, i1, i2, i3, pc);                                                    \
                    }                                                                                   \
                }                                                                                       \
            }                                                                                           \
        }                                                                                               \
        return;                                                                                         \
    }                                                                                                   \
    const uint i0 = 2*gl_GlobalInvocationID.y;                                                          \
    const uint row = gl_GlobalInvocationID.x + 32768 * gl_GlobalInvocationID.z;                         \
    if (row >= pc.nrows) {                                                                              \
        return;                                                                                         \
    }                                                                                                   \
    const uint i3 = row / (pc.ne01*pc.ne02);                                                            \
    const uint i2 = (row - i3 * pc.ne01*pc.ne02) / pc.ne01;                                             \
    const uint i1 = (row - i3 * pc.ne01*pc.ne02 - i2 * pc.ne01);                                        \
    ROPE_FN(i0, i1, i2, i3, pc);                                                                        \
}
