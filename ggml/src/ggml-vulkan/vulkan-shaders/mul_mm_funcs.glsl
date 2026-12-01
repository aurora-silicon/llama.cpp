// k_pair is the K coordinate measured in FLOAT_TYPEV2 elements.
uint a_shmem_index(uint m, uint k_pair) {
    if (APPLY_SLM_A_RESHAPE) {
        const uint tile_width = TK / 2;
        return (k_pair / tile_width) * BM * tile_width
             + m * tile_width
             + k_pair % tile_width;
    }
    return m * SHMEM_STRIDE + k_pair;
}

uint a_shmem_stride() {
    return APPLY_SLM_A_RESHAPE ? TK / 2 : SHMEM_STRIDE;
}

void store_a(uint m, uint k_pair, FLOAT_TYPEV2 value) {
    buf_a[a_shmem_index(m, k_pair)] = value;
}

void load_a_to_shmem(const uint pos_a, const uint row, const uint col, const uint idx_m, const uint block, const uint end_k) {
#if defined(DATA_A_F32) || defined(DATA_A_F16)
#if LOAD_VEC_A == 8
    if (ALIGNED != 0) {
        const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
        const uint k_pair = row * LOAD_VEC_A / 2;
        FLOAT_TYPEV8 aa = FLOAT_TYPEV8(data_a[idx]);
        store_a(col, k_pair,     aa[0].xy);
        store_a(col, k_pair + 1, aa[0].zw);
        store_a(col, k_pair + 2, aa[1].xy);
        store_a(col, k_pair + 3, aa[1].zw);
        return;
    }
#elif LOAD_VEC_A == 4
    if (ALIGNED != 0) {
        const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
        const uint k_pair = row * LOAD_VEC_A / 2;
        FLOAT_TYPEV4 aa = FLOAT_TYPEV4(data_a[idx]);
        store_a(col, k_pair,     aa.xy);
        store_a(col, k_pair + 1, aa.zw);
        return;
    }
#endif
    const uint idx = pos_a + col * p.stride_a + row * 2;
    if (idx_m < p.M && block + row * 2 + 1 < end_k) {
        store_a(col, row, FLOAT_TYPEV2(data_a_scalar[idx],
                                       data_a_scalar[idx + 1]));
    } else if (idx_m < p.M && block + row * 2 < end_k) {
        store_a(col, row, FLOAT_TYPEV2(data_a_scalar[idx], 0.0f));
    } else {
        store_a(col, row, FLOAT_TYPEV2(0.0f));
    }
#elif defined(DATA_A_BF16)
#if LOAD_VEC_A == 4
    if (ALIGNED != 0) {
        const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
        const uint k_pair = row * LOAD_VEC_A / 2;
        FLOAT_TYPEV4 aa = FLOAT_TYPEV4(TO_FLOAT_TYPE(data_a[idx]));
        store_a(col, k_pair,     aa.xy);
        store_a(col, k_pair + 1, aa.zw);
        return;
    }
#endif
    const uint idx = pos_a + col * p.stride_a + row * 2;
    if (idx_m < p.M && block + row * 2 + 1 < end_k) {
        store_a(col, row, FLOAT_TYPEV2(TO_FLOAT_TYPE(data_a_scalar[idx]),
                                       TO_FLOAT_TYPE(data_a_scalar[idx + 1])));
    } else if (idx_m < p.M && block + row * 2 < end_k) {
        store_a(col, row, FLOAT_TYPEV2(TO_FLOAT_TYPE(data_a_scalar[idx]), 0.0f));
    } else {
        store_a(col, row, FLOAT_TYPEV2(0.0f));
    }
#elif defined(DATA_A_IQ1_S)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib32 = (idx % 32) / 4;
    const uint ib8 = idx % 32;

    const float d = float(data_a[ib].d);
    const uint qh = data_a[ib].qh[ib32];
    const uint qs = data_a[ib].qs[ib8];
    const float dl = d * (2 * bitfieldExtract(qh, 12, 3) + 1);
    const float delta = ((qh & 0x8000) != 0) ? -IQ1S_DELTA : IQ1S_DELTA;
    const int16_t grid = int16_t(iq1s_grid[qs | (bitfieldExtract(qh, 3 * int(ib8 & 3), 3) << 8)]);

    [[unroll]] for (int k = 0; k < 4; ++k) {
        store_a(col, k_pair + k, FLOAT_TYPEV2(dl * (bitfieldExtract(grid, 4 * k    , 2) + delta),
                                            dl * (bitfieldExtract(grid, 4 * k + 2, 2) + delta)));

    }
#elif defined(DATA_A_IQ1_M)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib8 = idx % 32;
    const uint ib16 = ib8 / 2;

    const uint16_t[4] scales = data_a[ib].scales;
    const u16vec4 s = u16vec4(scales[0], scales[1], scales[2], scales[3]) >> 12;
    const float d = float(unpackHalf2x16(s.x | (s.y << 4) | (s.z << 8) | (s.w << 12)).x);
    const uint sc = scales[ib8 / 8];
    const uint qs = data_a[ib].qs[ib8];
    const uint qh = data_a[ib].qh[ib16] >> (4 * (ib8 & 1));
    const float dl = d * (2 * bitfieldExtract(sc, 3 * int(ib16 & 3), 3) + 1);
    const float delta = ((qh & 8) != 0) ? -IQ1M_DELTA : IQ1M_DELTA;
    const int16_t grid = int16_t(iq1s_grid[qs | ((qh & 7) << 8)]);

    [[unroll]] for (int k = 0; k < 4; ++k) {
        store_a(col, k_pair + k, FLOAT_TYPEV2(dl * (bitfieldExtract(grid, 4 * k    , 2) + delta),
                                            dl * (bitfieldExtract(grid, 4 * k + 2, 2) + delta)));

    }
#elif defined(DATA_A_IQ2_XXS)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib32 = (idx % 32) / 4;
    const uint ib8 = idx % 4;

    const float d = float(data_a[ib].d);
    const uint qs = data_a[ib].qs[8 * ib32 + ib8];
    const uint signs = pack32(u8vec4(
        data_a[ib].qs[8*ib32 + 4],
        data_a[ib].qs[8*ib32 + 5],
        data_a[ib].qs[8*ib32 + 6],
        data_a[ib].qs[8*ib32 + 7]
    ));
    const FLOAT_TYPE db = FLOAT_TYPE(d * 0.25 * (0.5 + (signs >> 28)));
    const uint32_t sign7 = bitfieldExtract(signs, 7 * int(ib8), 7);
    const uint sign = sign7 | (bitCount(sign7) << 7);
    const uvec2 grid = iq2xxs_grid[qs];
    const vec4 grid0 = vec4(unpack8(grid.x));
    const vec4 grid1 = vec4(unpack8(grid.y));

    store_a(col, k_pair, db * FLOAT_TYPEV2((sign &   1) != 0 ? -grid0.x : grid0.x,
                                            (sign &   2) != 0 ? -grid0.y : grid0.y));

    store_a(col, k_pair + 1, db * FLOAT_TYPEV2((sign &   4) != 0 ? -grid0.z : grid0.z,
                                            (sign &   8) != 0 ? -grid0.w : grid0.w));

    store_a(col, k_pair + 2, db * FLOAT_TYPEV2((sign &  16) != 0 ? -grid1.x : grid1.x,
                                            (sign &  32) != 0 ? -grid1.y : grid1.y));

    store_a(col, k_pair + 3, db * FLOAT_TYPEV2((sign &  64) != 0 ? -grid1.z : grid1.z,
                                            (sign & 128) != 0 ? -grid1.w : grid1.w));

#elif defined(DATA_A_IQ2_XS)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib32 = (idx % 32) / 4;
    const uint ib8 = idx % 4;

    const float d = float(data_a[ib].d);
    const uint scale = (data_a[ib].scales[ib32] >> (2 * (ib8 & 2))) & 0xf;
    const FLOAT_TYPE db = FLOAT_TYPE(d * 0.25 * (0.5 + scale));
    const uint qs = data_a[ib].qs[4 * ib32 + ib8];
    const uint sign7 = qs >> 9;
    const uint sign = sign7 | (bitCount(sign7) << 7);
    const uvec2 grid = iq2xs_grid[qs & 511];
    const vec4 grid0 = vec4(unpack8(grid.x));
    const vec4 grid1 = vec4(unpack8(grid.y));

    store_a(col, k_pair, db * FLOAT_TYPEV2((sign &   1) != 0 ? -grid0.x : grid0.x,
                                            (sign &   2) != 0 ? -grid0.y : grid0.y));

    store_a(col, k_pair + 1, db * FLOAT_TYPEV2((sign &   4) != 0 ? -grid0.z : grid0.z,
                                            (sign &   8) != 0 ? -grid0.w : grid0.w));

    store_a(col, k_pair + 2, db * FLOAT_TYPEV2((sign &  16) != 0 ? -grid1.x : grid1.x,
                                            (sign &  32) != 0 ? -grid1.y : grid1.y));

    store_a(col, k_pair + 3, db * FLOAT_TYPEV2((sign &  64) != 0 ? -grid1.z : grid1.z,
                                            (sign & 128) != 0 ? -grid1.w : grid1.w));

#elif defined(DATA_A_IQ2_S)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib8 = idx % 32;
    const uint ib32 = ib8 / 4;

    const uint scale = (data_a[ib].scales[ib32] >> (2 * (ib8 & 2))) & 0xf;
    const uint qs = data_a[ib].qs[ib8];
    const uint qh = data_a[ib].qh[ib32];
    const uint qhshift = 2 * (ib8 % 4);
    const uint sign = data_a[ib].qs[QUANT_K_IQ2_S / 8 + ib8];

    const float d = float(data_a[ib].d);
    const FLOAT_TYPE db = FLOAT_TYPE(d * 0.25 * (0.5 + scale));
    const uvec2 grid = iq2s_grid[qs | ((qh << (8 - qhshift)) & 0x300)];
    const vec4 grid0 = vec4(unpack8(grid.x));
    const vec4 grid1 = vec4(unpack8(grid.y));

    store_a(col, k_pair, db * FLOAT_TYPEV2((sign &   1) != 0 ? -grid0.x : grid0.x,
                                            (sign &   2) != 0 ? -grid0.y : grid0.y));

    store_a(col, k_pair + 1, db * FLOAT_TYPEV2((sign &   4) != 0 ? -grid0.z : grid0.z,
                                            (sign &   8) != 0 ? -grid0.w : grid0.w));

    store_a(col, k_pair + 2, db * FLOAT_TYPEV2((sign &  16) != 0 ? -grid1.x : grid1.x,
                                            (sign &  32) != 0 ? -grid1.y : grid1.y));

    store_a(col, k_pair + 3, db * FLOAT_TYPEV2((sign &  64) != 0 ? -grid1.z : grid1.z,
                                            (sign & 128) != 0 ? -grid1.w : grid1.w));

#elif defined(DATA_A_IQ3_XXS)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 64;
    const uint iqs = idx % 64;
    const uint is = QUANT_K_IQ3_XXS / 4 + 4 * (iqs / 8);

    const float d = float(data_a[ib].d);
    const uint qs = data_a[ib].qs[iqs];
    const uint signs = pack32(u16vec2(
        data_a_packed16[ib].qs[is/2],
        data_a_packed16[ib].qs[is/2+1]
    ));
    const float db = d * 0.5 * (0.5 + (signs >> 28));
    const uint32_t sign7 = bitfieldExtract(signs, 7 * (int(iqs / 2) % 4), 7);
    const uint sign = (sign7 | (bitCount(sign7) << 7)) >> (4 * (idx % 2));
    const uint grid = iq3xxs_grid[qs];
    const vec4 v = db * vec4(unpack8(grid));

    store_a(col, k_pair, FLOAT_TYPEV2((sign &   1) != 0 ? -v.x : v.x,
                                        (sign &   2) != 0 ? -v.y : v.y));

    store_a(col, k_pair + 1, FLOAT_TYPEV2((sign &   4) != 0 ? -v.z : v.z,
                                        (sign &   8) != 0 ? -v.w : v.w));

#elif defined(DATA_A_IQ3_S)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 64;
    const uint iqs = idx % 64;
    const uint iqh = iqs / 8;

    const float d = float(data_a[ib].d);
    const uint qs = data_a[ib].qs[iqs];
    const uint qh = data_a[ib].qh[iqh];
    const int8_t sign = int8_t(data_a[ib].signs[iqs / 2] >> (4 * (idx % 2)));
    const uint scale = data_a[ib].scales[iqs / 16];
    const i8vec2 sign01 = i8vec2(1 - (2 & i8vec2(sign << 1, sign)));
    const float db = d * (1 + 2 * ((scale >> (4 * (iqh & 1))) & 0xf));
    const uint32_t grid = iq3s_grid[qs | ((qh << (8 - (iqs % 8))) & 256)];
    const vec4 v = db * vec4(unpack8(grid));

    store_a(col, k_pair, FLOAT_TYPEV2((sign &   1) != 0 ? -v.x : v.x,
                                        (sign &   2) != 0 ? -v.y : v.y));

    store_a(col, k_pair + 1, FLOAT_TYPEV2((sign &   4) != 0 ? -v.z : v.z,
                                        (sign &   8) != 0 ? -v.w : v.w));

#elif defined(DATA_A_IQ4_XS)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 4;

    const uint ib = idx / 32;
    const uint ib32 = (idx % 32) / 4;
    const uint iq = 4 * ib32 + (idx % 4);

    const uint sl = (data_a[ib].scales_l[ib32/2] >> (4 * (ib32 & 1))) & 0xF;
    const uint sh = ((data_a[ib].scales_h) >> (2 * ib32)) & 3;
    const float d = float(data_a[ib].d);
    const float dl = d * float(int(sl | (sh << 4)) - 32);
    const uint vui = uint(data_a_packed32[ib].qs[iq]);

    const u8vec4 qs0 = unpack8( vui       & 0x0F0F0F0F);
    const u8vec4 qs1 = unpack8((vui >> 4) & 0x0F0F0F0F);
    const vec4 v0 = dl * vec4(kvalues_iq4nl[qs0.x], kvalues_iq4nl[qs0.y], kvalues_iq4nl[qs0.z], kvalues_iq4nl[qs0.w]);
    const vec4 v1 = dl * vec4(kvalues_iq4nl[qs1.x], kvalues_iq4nl[qs1.y], kvalues_iq4nl[qs1.z], kvalues_iq4nl[qs1.w]);

    store_a(col, k_pair,     FLOAT_TYPEV2(v0.xy));
    store_a(col, k_pair + 1, FLOAT_TYPEV2(v0.zw));
    store_a(col, k_pair + 8, FLOAT_TYPEV2(v1.xy));
    store_a(col, k_pair + 9, FLOAT_TYPEV2(v1.zw));

#elif defined(DATA_A_IQ4_NL)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 4;

    const uint ib = idx / 8;
    const uint iqs = idx & 0x07;

    const FLOAT_TYPE d = FLOAT_TYPE(data_a_packed16[ib].d);
    const uint vui = uint(data_a_packed16[ib].qs[iqs]);

    store_a(col, k_pair, d * FLOAT_TYPEV2(kvalues_iq4nl[vui & 0xF],
                                            kvalues_iq4nl[bitfieldExtract(vui, 8, 4)]));

    store_a(col, k_pair + 8, d * FLOAT_TYPEV2(kvalues_iq4nl[bitfieldExtract(vui, 4, 4)],
                                            kvalues_iq4nl[vui >> 12]));

#elif defined(DATA_A_MXFP4)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 4;

    const uint ib = idx / 8;
    const uint iqs = (idx & 0x07) * 2;

    const uint vui = uint(data_a[ib].qs[iqs]);
    const uint vui2 = uint(data_a[ib].qs[iqs+1]);

#ifdef USE_OCP_FP4
    const float d = e8m0_to_fp32(data_a[ib].e);
    const u8vec2 packed = u8vec2(vui, vui2);
    store_a(col, k_pair, FLOAT_TYPEV2(bitcastExtractfe2m1EXT(packed, 0u)) * FLOAT_TYPE(d));
    store_a(col, k_pair + 8, FLOAT_TYPEV2(bitcastExtractfe2m1EXT(packed, 4u)) * FLOAT_TYPE(d));
#else
    const float d = e8m0_to_fp32(data_a[ib].e) * 0.5;
    store_a(col, k_pair, FLOAT_TYPEV2(kvalues_mxfp4[vui  & 0xF] * d,
                                        kvalues_mxfp4[vui2 & 0xF] * d));

    store_a(col, k_pair + 8, FLOAT_TYPEV2(kvalues_mxfp4[vui  >>  4] * d,
                                        kvalues_mxfp4[vui2 >>  4] * d));

#endif
#elif defined(DATA_A_NVFP4)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint eff_row = (row & 3) + (row & ~3) * 2;

    const uint ib = idx / 16u;
    const uint sub = (idx & 0xC) >> 2;
    const uint iqs = (idx & 0xF) * 2;
    const uint vui = uint(data_a[ib].qs[iqs]);
    const uint vui2 = uint(data_a[ib].qs[iqs+1]);

#ifdef USE_OCP_FP4
    const FLOAT_TYPE d = FLOAT_TYPE(ue4m3_from_bits(data_a[ib].d[sub]));
    const u8vec2 packed = u8vec2(vui, vui2);
    store_a(col, eff_row,     FLOAT_TYPEV2(bitcastExtractfe2m1EXT(packed, 0u)) * d);
    store_a(col, eff_row + 4, FLOAT_TYPEV2(bitcastExtractfe2m1EXT(packed, 4u)) * d);
#else
    const float d = ue4m3_to_fp32(data_a[ib].d[sub]) * 0.5;
    store_a(col, eff_row,     FLOAT_TYPEV2(kvalues_mxfp4[vui  & 0xF] * d,
                                            kvalues_mxfp4[vui2 & 0xF] * d));
    store_a(col, eff_row + 4, FLOAT_TYPEV2(kvalues_mxfp4[vui  >>  4] * d,
                                            kvalues_mxfp4[vui2 >>  4] * d));
#endif
#elif defined(DATA_A_F8_E4M3)
#if LOAD_VEC_A == 4
            if (ALIGNED != 0) {
                const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
                const uint k_pair = row * LOAD_VEC_A / 2;
                FLOAT_TYPEV4 aa = FLOAT_TYPEV4(e4m3_to_fp32(data_a[idx]));
                store_a(col, k_pair,     aa.xy);
                store_a(col, k_pair + 1, aa.zw);
                return;
            }
#endif
            const uint idx = pos_a + col * p.stride_a + row * 2;
            if (idx_m < p.M && block + row * 2 + 1 < end_k) {
                store_a(col, row, FLOAT_TYPEV2(e4m3_to_fp32(data_a_scalar[idx]),
                                               e4m3_to_fp32(data_a_scalar[idx + 1])));
            } else if (idx_m < p.M && block + row * 2 < end_k) {
                store_a(col, row, FLOAT_TYPEV2(e4m3_to_fp32(data_a_scalar[idx]), 0.0f));
            } else {
                store_a(col, row, FLOAT_TYPEV2(0.0f));
            }
#else
    if (MmTypeA == GGML_TYPE_Q4_0) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 4;

        if (mm_load_vec_a() == 16u) {
            const uint ib = idx / 2;
            const uint iqs = idx & 1u;
            const float d = float(a_q4_0_p16.data[ib].d);
            const uint vui0 = uint(a_q4_0_p16.data[ib].qs[4*iqs    ]) | (uint(a_q4_0_p16.data[ib].qs[4*iqs + 1]) << 16);
            const uint vui1 = uint(a_q4_0_p16.data[ib].qs[4*iqs + 2]) | (uint(a_q4_0_p16.data[ib].qs[4*iqs + 3]) << 16);
            const vec4 v00 = (vec4(unpack8( vui0       & 0x0F0F0F0Fu)) - 8.0f) * d;
            const vec4 v01 = (vec4(unpack8((vui0 >> 4) & 0x0F0F0F0Fu)) - 8.0f) * d;
            const vec4 v10 = (vec4(unpack8( vui1       & 0x0F0F0F0Fu)) - 8.0f) * d;
            const vec4 v11 = (vec4(unpack8((vui1 >> 4) & 0x0F0F0F0Fu)) - 8.0f) * d;

            store_a(col, k_pair    , FLOAT_TYPEV2(v00.xy));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(v00.zw));
            store_a(col, k_pair + 2, FLOAT_TYPEV2(v10.xy));
            store_a(col, k_pair + 3, FLOAT_TYPEV2(v10.zw));
            store_a(col, k_pair + 8, FLOAT_TYPEV2(v01.xy));
            store_a(col, k_pair + 9, FLOAT_TYPEV2(v01.zw));
            store_a(col, k_pair + 10, FLOAT_TYPEV2(v11.xy));
            store_a(col, k_pair + 11, FLOAT_TYPEV2(v11.zw));
        } else {
            const uint ib = idx / 4;
            const uint iqs = idx & 0x03;

            const float d = float(a_q4_0_p16.data[ib].d);
            const uint vui = uint(a_q4_0_p16.data[ib].qs[2*iqs]) | (uint(a_q4_0_p16.data[ib].qs[2*iqs + 1]) << 16);
            const vec4 v0 = (vec4(unpack8(vui & 0x0F0F0F0F)) - 8.0f) * d;
            const vec4 v1 = (vec4(unpack8((vui >> 4) & 0x0F0F0F0F)) - 8.0f) * d;

            store_a(col, k_pair, FLOAT_TYPEV2(v0.xy));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(v0.zw));
            store_a(col, k_pair + 8, FLOAT_TYPEV2(v1.xy));
            store_a(col, k_pair + 9, FLOAT_TYPEV2(v1.zw));
        }
    } else if (MmTypeA == GGML_TYPE_Q4_1) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 4;

        if (mm_load_vec_a() == 16u) {
            const uint ib = idx / 2;
            const uint iqs = (idx & 1u) * 2u;
            const vec2 dm = vec2(a_q4_1_p32.data[ib].dm);
            const uint vui0 = a_q4_1_p32.data[ib].qs[iqs    ];
            const uint vui1 = a_q4_1_p32.data[ib].qs[iqs + 1];
            const vec4 v00 = fma(vec4(unpack8( vui0       & 0x0F0F0F0Fu)), vec4(dm.x), vec4(dm.y));
            const vec4 v01 = fma(vec4(unpack8((vui0 >> 4) & 0x0F0F0F0Fu)), vec4(dm.x), vec4(dm.y));
            const vec4 v10 = fma(vec4(unpack8( vui1       & 0x0F0F0F0Fu)), vec4(dm.x), vec4(dm.y));
            const vec4 v11 = fma(vec4(unpack8((vui1 >> 4) & 0x0F0F0F0Fu)), vec4(dm.x), vec4(dm.y));
            store_a(col, k_pair    , FLOAT_TYPEV2(v00.xy));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(v00.zw));
            store_a(col, k_pair + 2, FLOAT_TYPEV2(v10.xy));
            store_a(col, k_pair + 3, FLOAT_TYPEV2(v10.zw));
            store_a(col, k_pair + 8, FLOAT_TYPEV2(v01.xy));
            store_a(col, k_pair + 9, FLOAT_TYPEV2(v01.zw));
            store_a(col, k_pair + 10, FLOAT_TYPEV2(v11.xy));
            store_a(col, k_pair + 11, FLOAT_TYPEV2(v11.zw));
        } else {
            const uint ib = idx / 4;
            const uint iqs = idx & 0x03;
            const vec2 dm = vec2(a_q4_1_p32.data[ib].dm);
            const uint vui = a_q4_1_p32.data[ib].qs[iqs];
            const vec4 v0 = vec4(unpack8(vui & 0x0F0F0F0F)) * dm.x + dm.y;
            const vec4 v1 = vec4(unpack8((vui >> 4) & 0x0F0F0F0F)) * dm.x + dm.y;
            store_a(col, k_pair, FLOAT_TYPEV2(v0.xy));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(v0.zw));
            store_a(col, k_pair + 8, FLOAT_TYPEV2(v1.xy));
            store_a(col, k_pair + 9, FLOAT_TYPEV2(v1.zw));
        }
    } else if (MmTypeA == GGML_TYPE_Q5_0) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 4;

        const uint ib = idx / 8;
        const uint iqs = idx & 0x07;

        const float d = float(a_q5_0_p16.data[ib].d);
        const uint uint_qh = uint(a_q5_0_p16.data[ib].qh[1]) << 16 | uint(a_q5_0_p16.data[ib].qh[0]);
        const ivec2 qh0 = ivec2(((uint_qh >> 2*iqs) << 4) & 0x10, (uint_qh >> (2*iqs + 12)) & 0x10);
        const ivec2 qh1 = ivec2(((uint_qh >> (2*iqs + 1)) << 4) & 0x10, (uint_qh >> (2*iqs + 13)) & 0x10);

        const uint vui = uint(a_q5_0_p16.data[ib].qs[iqs]);
        const vec4 v = (vec4((vui & 0xF) | qh0.x, ((vui >> 4) & 0xF) | qh0.y, ((vui >> 8) & 0xF) | qh1.x, (vui >> 12) | qh1.y) - 16.0f) * d;

        store_a(col, k_pair, FLOAT_TYPEV2(v.xz));
        store_a(col, k_pair + 8, FLOAT_TYPEV2(v.yw));
    } else if (MmTypeA == GGML_TYPE_Q5_1) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 4;

        if (mm_load_vec_a() == 16u) {
            const uint ib = idx / 2;
            const uint iqs0 = (idx & 1u) * 2u;
            const vec2 dm = vec2(a_q5_1_p32.data[ib].dm);
            const uint uint_qh = a_q5_1_p32.data[ib].qh;
            [[unroll]] for (uint j = 0; j < 2; ++j) {
                const uint iqs = iqs0 + j;
                const uvec2 qh0 = uvec2(((uint_qh >> 4*iqs) << 4) & 0x10, (uint_qh >> (4*iqs + 12)) & 0x10);
                const uvec2 qh1 = uvec2(((uint_qh >> (4*iqs + 1)) << 4) & 0x10, (uint_qh >> (4*iqs + 13)) & 0x10);
                const uvec2 qh2 = uvec2(((uint_qh >> (4*iqs + 2)) << 4) & 0x10, (uint_qh >> (4*iqs + 14)) & 0x10);
                const uvec2 qh3 = uvec2(((uint_qh >> (4*iqs + 3)) << 4) & 0x10, (uint_qh >> (4*iqs + 15)) & 0x10);
                const uint vui = a_q5_1_p32.data[ib].qs[iqs];
                const vec4 v0 = vec4((vui & 0xF) | qh0.x, ((vui >> 4) & 0xF) | qh0.y, ((vui >> 8) & 0xF) | qh1.x, ((vui >> 12) & 0xF) | qh1.y) * dm.x + dm.y;
                const vec4 v1 = vec4(((vui >> 16) & 0xF) | qh2.x, ((vui >> 20) & 0xF) | qh2.y, ((vui >> 24) & 0xF) | qh3.x, ((vui >> 28) & 0xF) | qh3.y) * dm.x + dm.y;
                store_a(col, k_pair + 2*j    , FLOAT_TYPEV2(v0.xz));
                store_a(col, k_pair + 2*j + 1, FLOAT_TYPEV2(v1.xz));
                store_a(col, k_pair + 2*j + 8, FLOAT_TYPEV2(v0.yw));
                store_a(col, k_pair + 2*j + 9, FLOAT_TYPEV2(v1.yw));
            }
        } else {
            const uint ib = idx / 4;
            const uint iqs = idx & 0x03;
            const vec2 dm = vec2(a_q5_1_p32.data[ib].dm);
            const uint uint_qh = a_q5_1_p32.data[ib].qh;
            const uvec2 qh0 = uvec2(((uint_qh >> 4*iqs) << 4) & 0x10, (uint_qh >> (4*iqs + 12)) & 0x10);
            const uvec2 qh1 = uvec2(((uint_qh >> (4*iqs + 1)) << 4) & 0x10, (uint_qh >> (4*iqs + 13)) & 0x10);
            const uvec2 qh2 = uvec2(((uint_qh >> (4*iqs + 2)) << 4) & 0x10, (uint_qh >> (4*iqs + 14)) & 0x10);
            const uvec2 qh3 = uvec2(((uint_qh >> (4*iqs + 3)) << 4) & 0x10, (uint_qh >> (4*iqs + 15)) & 0x10);
            const uint vui = a_q5_1_p32.data[ib].qs[iqs];
            const vec4 v0 = vec4((vui & 0xF) | qh0.x, ((vui >> 4) & 0xF) | qh0.y, ((vui >> 8) & 0xF) | qh1.x, ((vui >> 12) & 0xF) | qh1.y) * dm.x + dm.y;
            const vec4 v1 = vec4(((vui >> 16) & 0xF) | qh2.x, ((vui >> 20) & 0xF) | qh2.y, ((vui >> 24) & 0xF) | qh3.x, ((vui >> 28) & 0xF) | qh3.y) * dm.x + dm.y;
            store_a(col, k_pair, FLOAT_TYPEV2(v0.xz));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(v1.xz));
            store_a(col, k_pair + 8, FLOAT_TYPEV2(v0.yw));
            store_a(col, k_pair + 9, FLOAT_TYPEV2(v1.yw));
        }
    } else if (MmTypeA == GGML_TYPE_Q8_0) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib = idx / 8;
        const uint iqs = idx & 0x07;

        const float d = float(a_q8_0_p16.data[ib].d);
        const i8vec2 v0 = unpack8(int32_t(a_q8_0_p16.data[ib].qs[2*iqs])).xy; // vec4 used due to #12147
        const i8vec2 v1 = unpack8(int32_t(a_q8_0_p16.data[ib].qs[2*iqs + 1])).xy;
        const vec4 v = vec4(v0.x, v0.y, v1.x, v1.y) * d;

        store_a(col, k_pair, FLOAT_TYPEV2(v.xy));
        store_a(col, k_pair + 1, FLOAT_TYPEV2(v.zw));
    } else if (MmTypeA == GGML_TYPE_Q1_0) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib = idx / 16;
        const uint iqs = idx & 0xfu;

        const float d = float(a_q1_0.data[ib].d);
        const uint bits = uint(a_q1_0.data[ib].qs[iqs]);

        store_a(col, k_pair, FLOAT_TYPEV2((bits & 0x01u) != 0u ? d : -d, (bits & 0x02u) != 0u ? d : -d));
        store_a(col, k_pair + 1, FLOAT_TYPEV2((bits & 0x04u) != 0u ? d : -d, (bits & 0x08u) != 0u ? d : -d));
        store_a(col, k_pair + 2, FLOAT_TYPEV2((bits & 0x10u) != 0u ? d : -d, (bits & 0x20u) != 0u ? d : -d));
        store_a(col, k_pair + 3, FLOAT_TYPEV2((bits & 0x40u) != 0u ? d : -d, (bits & 0x80u) != 0u ? d : -d));
    } else if (MmTypeA == GGML_TYPE_Q2_0) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib = idx / 16;
        const uint iqs = idx & 0xfu;

        const FLOAT_TYPE d = FLOAT_TYPE(a_q2_0.data[ib].d);
        const uint bits = uint(a_q2_0.data[ib].qs[iqs]);

        store_a(col, k_pair, d * (FLOAT_TYPEV2(bits & 3u, (bits >> 2u) & 3u) - FLOAT_TYPEV2(1.0f)));
        store_a(col, k_pair + 1, d * (FLOAT_TYPEV2((bits >> 4u) & 3u, bits >> 6u) - FLOAT_TYPEV2(1.0f)));
    } else if (MmTypeA == GGML_TYPE_Q2_K) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        if (mm_load_vec_a() == 16u) {
            const uint ib = idx / 16;
            const uint iqs = idx % 16;
            const uint qsi_w = (iqs / 8) * 8 + (iqs & 1) * 4;
            const uint qsshift = ((iqs % 8) / 2) * 2;

            const uint scales = a_q2_k.data[ib].scales[iqs];
            const vec2 dm = vec2(a_q2_k.data[ib].dm);
            const float d = dm.x * float(scales & 0xF);
            const float m = -dm.y * float(scales >> 4);

            [[unroll]] for (uint j = 0; j < 4; ++j) {
                const vec4 qs = vec4(unpack8((a_q2_k_p32.data[ib].qs[qsi_w + j] >> qsshift) & 0x03030303u));
                store_a(col, k_pair + 2*j    , FLOAT_TYPEV2(fma(d, qs.x, m), fma(d, qs.y, m)));
                store_a(col, k_pair + 2*j + 1, FLOAT_TYPEV2(fma(d, qs.z, m), fma(d, qs.w, m)));
            }
        } else {
            const uint ib = idx / 32;
            const uint iqs = idx % 32;
            const uint qsi_w = (iqs / 16) * 8 + (iqs & 3) * 2;
            const uint scalesi = iqs / 2;
            const uint qsshift = ((iqs % 16) / 4) * 2;

            const uint scales = a_q2_k.data[ib].scales[scalesi];
            const vec2 dm = vec2(a_q2_k.data[ib].dm);
            const float d = dm.x * float(scales & 0xF);
            const float m = -dm.y * float(scales >> 4);

            const vec4 qs0 = vec4(unpack8((a_q2_k_p32.data[ib].qs[qsi_w    ] >> qsshift) & 0x03030303u));
            const vec4 qs1 = vec4(unpack8((a_q2_k_p32.data[ib].qs[qsi_w + 1] >> qsshift) & 0x03030303u));

            store_a(col, k_pair    , FLOAT_TYPEV2(fma(d, qs0.x, m), fma(d, qs0.y, m)));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(fma(d, qs0.z, m), fma(d, qs0.w, m)));
            store_a(col, k_pair + 2, FLOAT_TYPEV2(fma(d, qs1.x, m), fma(d, qs1.y, m)));
            store_a(col, k_pair + 3, FLOAT_TYPEV2(fma(d, qs1.z, m), fma(d, qs1.w, m)));
        }
    } else if (MmTypeA == GGML_TYPE_Q3_K) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        if (mm_load_vec_a() == 16u) {
            const uint ib = idx / 16;
            const uint iqs = idx % 16;
            const uint n = iqs / 8;
            const uint qsi = n * 16 + (iqs & 1) * 8;
            const uint hmi =          (iqs & 1) * 8;
            const uint is = iqs;
            const uint halfsplit = (iqs % 8) / 2;
            const uint qsshift = halfsplit * 2;
            const uint hmshift = 4 * n + halfsplit;

            const int8_t us = int8_t(((a_q3_k.data[ib].scales[is % 8] >> (4 * int(is / 8))) & 0xF)
                                    | (((a_q3_k.data[ib].scales[8 + (is % 4)] >> (2 * int(is / 4))) & 3) << 4));
            const float dl = float(a_q3_k.data[ib].d) * float(us - 32);

            [[unroll]] for (uint j = 0; j < 4; ++j) {
                const uint qsw = uint(a_q3_k_p16.data[ib].qs[qsi + 2*j]) | (uint(a_q3_k_p16.data[ib].qs[qsi + 2*j + 1]) << 16);
                const uint hmw = uint(a_q3_k_p16.data[ib].hmask[hmi + 2*j]) | (uint(a_q3_k_p16.data[ib].hmask[hmi + 2*j + 1]) << 16);
                const vec4 qs = vec4(unpack8((qsw >> qsshift) & 0x03030303u));
                const vec4 hm = vec4(unpack8((((hmw >> hmshift) & 0x01010101u) ^ 0x01010101u) << 2));
                const vec4 v = dl * (qs - hm);
                store_a(col, k_pair + 2*j    , FLOAT_TYPEV2(v.xy));
                store_a(col, k_pair + 2*j + 1, FLOAT_TYPEV2(v.zw));
            }
        } else {
            const uint ib = idx / 32;
            const uint iqs = idx % 32;
            const uint n = iqs / 16;
            const uint qsi = n * 16 + (iqs & 3) * 4;
            const uint hmi =          (iqs & 3) * 4;
            const uint is = iqs / 2;
            const uint halfsplit = (iqs % 16) / 4;
            const uint qsshift = halfsplit * 2;
            const uint hmshift = 4 * n + halfsplit;

            const int8_t us = int8_t(((a_q3_k.data[ib].scales[is % 8] >> (4 * int(is / 8))) & 0xF)
                                    | (((a_q3_k.data[ib].scales[8 + (is % 4)] >> (2 * int(is / 4))) & 3) << 4));
            const float dl = float(a_q3_k.data[ib].d) * float(us - 32);

            const uint qsw0 = uint(a_q3_k_p16.data[ib].qs[qsi    ]) | (uint(a_q3_k_p16.data[ib].qs[qsi + 1]) << 16);
            const uint qsw1 = uint(a_q3_k_p16.data[ib].qs[qsi + 2]) | (uint(a_q3_k_p16.data[ib].qs[qsi + 3]) << 16);
            const uint hmw0 = uint(a_q3_k_p16.data[ib].hmask[hmi    ]) | (uint(a_q3_k_p16.data[ib].hmask[hmi + 1]) << 16);
            const uint hmw1 = uint(a_q3_k_p16.data[ib].hmask[hmi + 2]) | (uint(a_q3_k_p16.data[ib].hmask[hmi + 3]) << 16);

            const vec4 qs0 = vec4(unpack8((qsw0 >> qsshift) & 0x03030303u));
            const vec4 hm0 = vec4(unpack8((((hmw0 >> hmshift) & 0x01010101u) ^ 0x01010101u) << 2));
            const vec4 qs1 = vec4(unpack8((qsw1 >> qsshift) & 0x03030303u));
            const vec4 hm1 = vec4(unpack8((((hmw1 >> hmshift) & 0x01010101u) ^ 0x01010101u) << 2));

            const vec4 v0 = dl * (qs0 - hm0);
            const vec4 v1 = dl * (qs1 - hm1);

            store_a(col, k_pair    , FLOAT_TYPEV2(v0.xy));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(v0.zw));
            store_a(col, k_pair + 2, FLOAT_TYPEV2(v1.xy));
            store_a(col, k_pair + 3, FLOAT_TYPEV2(v1.zw));
        }

    } else if (MmTypeA == GGML_TYPE_Q4_K) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        if (mm_load_vec_a() == 16u) {
            const uint ib = idx / 16;
            const uint iqs = idx % 16;
            const uint n = iqs / 4;
            const uint b = (iqs / 2) & 1;
            const uint is = iqs / 2;
            const uint qsi_w = n * 8 + (iqs & 1) * 4;

            const vec2 loadd = vec2(a_q4_k.data[ib].dm);
            const uint s0 = a_q4_k_p32.data[ib].scales[0];
            const uint s1 = a_q4_k_p32.data[ib].scales[1];
            const uint s2 = a_q4_k_p32.data[ib].scales[2];
            const uint scalesoffs = (is & 3) * 8;

            const uint s_sc = (is < 4) ? s0 : s2;
            const uint s_mb = (is < 4) ? s1 : s2;
            const uint scidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;
            const uint mbidxshift0 = (is < 4) ? scalesoffs : scalesoffs + 4;

            const uint8_t sc    = uint8_t(((s_sc >> scalesoffs)  & 0xF) | ((s0 >> scidxshift1) & 0x30));
            const uint8_t mbyte = uint8_t(((s_mb >> mbidxshift0) & 0xF) | ((s1 >> scidxshift1) & 0x30));

            const float d = loadd.x * sc;
            const float m = -loadd.y * mbyte;

            const uint sh = b * 4;
            [[unroll]] for (uint j = 0; j < 4; ++j) {
                const vec4 q = vec4(unpack8((a_q4_k_p32.data[ib].qs[qsi_w + j] >> sh) & 0x0F0F0F0Fu));
                store_a(col, k_pair + 2*j    , FLOAT_TYPEV2(fma(d, q.x, m), fma(d, q.y, m)));
                store_a(col, k_pair + 2*j + 1, FLOAT_TYPEV2(fma(d, q.z, m), fma(d, q.w, m)));
            }
        } else {
            const uint ib = idx / 32;
            const uint iqs = idx % 32;
            const uint n = iqs / 8;
            const uint b = (iqs / 4) & 1;
            const uint is = iqs / 4;
            const uint qsi_w = n * 8 + (iqs & 3) * 2;

            const vec2 loadd = vec2(a_q4_k.data[ib].dm);
            const uint s0 = a_q4_k_p32.data[ib].scales[0];
            const uint s1 = a_q4_k_p32.data[ib].scales[1];
            const uint s2 = a_q4_k_p32.data[ib].scales[2];
            const uint scalesoffs = (is & 3) * 8;

            const uint s_sc = (is < 4) ? s0 : s2;
            const uint s_mb = (is < 4) ? s1 : s2;
            const uint scidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;
            const uint mbidxshift0 = (is < 4) ? scalesoffs : scalesoffs + 4;

            const uint8_t sc    = uint8_t(((s_sc >> scalesoffs)  & 0xF) | ((s0 >> scidxshift1) & 0x30));
            const uint8_t mbyte = uint8_t(((s_mb >> mbidxshift0) & 0xF) | ((s1 >> scidxshift1) & 0x30));

            const float d = loadd.x * sc;
            const float m = -loadd.y * mbyte;

            const uint sh = b * 4;
            const vec4 q0 = vec4(unpack8((a_q4_k_p32.data[ib].qs[qsi_w    ] >> sh) & 0x0F0F0F0Fu));
            const vec4 q1 = vec4(unpack8((a_q4_k_p32.data[ib].qs[qsi_w + 1] >> sh) & 0x0F0F0F0Fu));

            store_a(col, k_pair    , FLOAT_TYPEV2(fma(d, q0.x, m), fma(d, q0.y, m)));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(fma(d, q0.z, m), fma(d, q0.w, m)));
            store_a(col, k_pair + 2, FLOAT_TYPEV2(fma(d, q1.x, m), fma(d, q1.y, m)));
            store_a(col, k_pair + 3, FLOAT_TYPEV2(fma(d, q1.z, m), fma(d, q1.w, m)));
        }
    } else if (MmTypeA == GGML_TYPE_Q5_K) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        if (mm_load_vec_a() == 16u) {
            const uint ib = idx / 16;
            const uint iqs = idx % 16;
            const uint n = iqs / 4;
            const uint b = (iqs / 2) & 1;
            const uint is = iqs / 2;
            const uint qsi_w = n * 8 + (iqs & 1) * 4;
            const uint qhi_w = (iqs & 1) * 4;

            const vec2 loadd = vec2(a_q5_k.data[ib].dm);
            const uint s0 = a_q5_k_p32.data[ib].scales[0];
            const uint s1 = a_q5_k_p32.data[ib].scales[1];
            const uint s2 = a_q5_k_p32.data[ib].scales[2];
            const uint scalesoffs = (is & 3) * 8;

            const uint s_sc = (is < 4) ? s0 : s2;
            const uint s_mb = (is < 4) ? s1 : s2;
            const uint scidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;
            const uint mbidxshift0 = (is < 4) ? scalesoffs : scalesoffs + 4;

            const uint8_t sc    = uint8_t(((s_sc >> scalesoffs)  & 0xF) | ((s0 >> scidxshift1) & 0x30));
            const uint8_t mbyte = uint8_t(((s_mb >> mbidxshift0) & 0xF) | ((s1 >> scidxshift1) & 0x30));

            const float d = loadd.x * sc;
            const float m = -loadd.y * mbyte;

            const uint sh = b * 4;
            [[unroll]] for (uint j = 0; j < 4; ++j) {
                const uint qs = (a_q5_k_p32.data[ib].qs[qsi_w + j] >> sh) & 0x0F0F0F0Fu;
                const uint qh = ((a_q5_k_p32.data[ib].qh[qhi_w + j] >> is) & 0x01010101u) << 4;
                const vec4 q = vec4(unpack8(qs | qh));
                store_a(col, k_pair + 2*j    , FLOAT_TYPEV2(fma(d, q.x, m), fma(d, q.y, m)));
                store_a(col, k_pair + 2*j + 1, FLOAT_TYPEV2(fma(d, q.z, m), fma(d, q.w, m)));
            }
        } else {
            const uint ib = idx / 32;
            const uint iqs = idx % 32;
            const uint n = iqs / 8;
            const uint b = (iqs / 4) & 1;
            const uint is = iqs / 4;
            const uint qsi_w = n * 8 + (iqs & 3) * 2;
            const uint qhi_w = (iqs & 3) * 2;

            const vec2 loadd = vec2(a_q5_k.data[ib].dm);
            const uint s0 = a_q5_k_p32.data[ib].scales[0];
            const uint s1 = a_q5_k_p32.data[ib].scales[1];
            const uint s2 = a_q5_k_p32.data[ib].scales[2];
            const uint scalesoffs = (is & 3) * 8;

            const uint s_sc = (is < 4) ? s0 : s2;
            const uint s_mb = (is < 4) ? s1 : s2;
            const uint scidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;
            const uint mbidxshift0 = (is < 4) ? scalesoffs : scalesoffs + 4;

            const uint8_t sc    = uint8_t(((s_sc >> scalesoffs)  & 0xF) | ((s0 >> scidxshift1) & 0x30));
            const uint8_t mbyte = uint8_t(((s_mb >> mbidxshift0) & 0xF) | ((s1 >> scidxshift1) & 0x30));

            const float d = loadd.x * sc;
            const float m = -loadd.y * mbyte;

            const uint sh = b * 4;
            const uint qs0 = (a_q5_k_p32.data[ib].qs[qsi_w    ] >> sh) & 0x0F0F0F0Fu;
            const uint qh0 = ((a_q5_k_p32.data[ib].qh[qhi_w    ] >> is) & 0x01010101u) << 4;
            const uint qs1 = (a_q5_k_p32.data[ib].qs[qsi_w + 1] >> sh) & 0x0F0F0F0Fu;
            const uint qh1 = ((a_q5_k_p32.data[ib].qh[qhi_w + 1] >> is) & 0x01010101u) << 4;
            const vec4 q0 = vec4(unpack8(qs0 | qh0));
            const vec4 q1 = vec4(unpack8(qs1 | qh1));

            store_a(col, k_pair    , FLOAT_TYPEV2(fma(d, q0.x, m), fma(d, q0.y, m)));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(fma(d, q0.z, m), fma(d, q0.w, m)));
            store_a(col, k_pair + 2, FLOAT_TYPEV2(fma(d, q1.x, m), fma(d, q1.y, m)));
            store_a(col, k_pair + 3, FLOAT_TYPEV2(fma(d, q1.z, m), fma(d, q1.w, m)));
        }
    } else if (MmTypeA == GGML_TYPE_Q6_K) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib = idx / 32;                   // 8 values per idx
        const uint iqs = idx % 32;                  // 0..31

        const uint n = iqs / 16;                    // 0,1
        const uint b = ((iqs % 16) / 8) * 4;        // 0,4
        const uint qhshift = ((iqs % 16) / 4) * 2;  // 0,2,4,6
        const uint is = iqs / 2;                    // 0..15
        const uint qsi = n * 32 + (iqs % 8) * 4;    // 0,4..60
        const uint qhi = n * 16 + (iqs % 4) * 4;    // 0,4..28

        const float dscale = float(a_q6_k.data[ib].d) * float(a_q6_k.data[ib].scales[is]);

        const uint qlw0 = uint(a_q6_k_p16.data[ib].ql[qsi    ]) | (uint(a_q6_k_p16.data[ib].ql[qsi + 1]) << 16);
        const uint qlw1 = uint(a_q6_k_p16.data[ib].ql[qsi + 2]) | (uint(a_q6_k_p16.data[ib].ql[qsi + 3]) << 16);
        const uint qhw0 = uint(a_q6_k_p16.data[ib].qh[qhi    ]) | (uint(a_q6_k_p16.data[ib].qh[qhi + 1]) << 16);
        const uint qhw1 = uint(a_q6_k_p16.data[ib].qh[qhi + 2]) | (uint(a_q6_k_p16.data[ib].qh[qhi + 3]) << 16);
        const vec4 q0 = (vec4(unpack8(((qlw0 >> b) & 0x0F0F0F0Fu) | (((qhw0 >> qhshift) & 0x03030303u) << 4))) - 32.0f) * dscale;
        const vec4 q1 = (vec4(unpack8(((qlw1 >> b) & 0x0F0F0F0Fu) | (((qhw1 >> qhshift) & 0x03030303u) << 4))) - 32.0f) * dscale;

        store_a(col, k_pair    , FLOAT_TYPEV2(q0.xy));
        store_a(col, k_pair + 1, FLOAT_TYPEV2(q0.zw));
        store_a(col, k_pair + 2, FLOAT_TYPEV2(q1.xy));
        store_a(col, k_pair + 3, FLOAT_TYPEV2(q1.zw));
    } else if (MmTypeA == GGML_TYPE_TQ1_0) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;

        const uint ib  = idx / 128;                        // 2 values per idx
        const uint iqs = (idx % 128) * 2;                  // elem 0,2,4..254

        const float d = float(a_tq1_0.data[ib].d);
        vec2 v;
        for (uint kk = 0u; kk < 2u; ++kk) {
            const uint e = iqs + kk;
            const uint bidx = tq1_0_byte_of(e);
            const uint qbyte = uint(bidx < 48u ? a_tq1_0.data[ib].qs[bidx]
                                               : a_tq1_0.data[ib].qh[bidx - 48u]);
            v[kk] = d * (float(tq1_0_trit(qbyte, tq1_0_digit_of(e))) - 1.0);
        }

        const uint k_pair = row * mm_load_vec_a() / 2;
        store_a(col, k_pair, FLOAT_TYPEV2(v.xy));
    } else if (MmTypeA == GGML_TYPE_TQ2_0) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;

        const uint ib = idx / 128;                         // 2 values per idx
        const uint iqs = (idx % 128) * 2;                  // elem 0,2,4..254

        const uint qsi   = (iqs / 128) * 32 + (iqs % 32);  // byte pair start
        const uint shift = 2 * ((iqs % 128) / 32);         // 0,2,4,6

        const uvec2 qs = uvec2(a_tq2_0.data[ib].qs[qsi], a_tq2_0.data[ib].qs[qsi + 1]);
        const float d = float(a_tq2_0.data[ib].d);

        const vec2 v = d * (vec2((qs >> shift) & 3) - 1.0);

        const uint k_pair = row * mm_load_vec_a() / 2;
        store_a(col, k_pair, FLOAT_TYPEV2(v.xy));
    }
#endif
}

#if !defined(MUL_MAT_ID)
void load_b_to_shmem(const uint pos_b, const uint row, const uint col, const uint idx_n, const uint block, const uint end_k) {
#if LOAD_VEC_B == 8
    if (ALIGNED != 0) {
        // Not supported for b_type bf16 because bf16mat2x4 does not exist
        const uint idx = pos_b + col * p.stride_b / LOAD_VEC_B + row;
        const uint buf_idx = col * SHMEM_STRIDE + row * LOAD_VEC_B / 2;
        FLOAT_TYPEV8 bb = FLOAT_TYPEV8(data_b[idx]);
        buf_b[buf_idx + 0] = bb[0].xy;
        buf_b[buf_idx + 1] = bb[0].zw;
        buf_b[buf_idx + 2] = bb[1].xy;
        buf_b[buf_idx + 3] = bb[1].zw;
        return;
    }
#elif LOAD_VEC_B == 4
    if (ALIGNED != 0) {
        const uint idx = pos_b + col * p.stride_b / LOAD_VEC_B + row;
        const uint buf_idx = col * SHMEM_STRIDE + row * LOAD_VEC_B / 2;
#if defined(DATA_B_BF16)
        FLOAT_TYPEV4 bb = FLOAT_TYPEV4(TO_FLOAT_TYPE(data_b[idx]));
#else
        FLOAT_TYPEV4 bb = FLOAT_TYPEV4(data_b[idx]);
#endif
        buf_b[buf_idx + 0] = bb.xy;
        buf_b[buf_idx + 1] = bb.zw;
        return;
    }
#endif
    const uint idx = pos_b + col * p.stride_b + row * 2;
    const uint buf_idx = col * SHMEM_STRIDE + row;
    if (idx_n < p.N && block + row * 2 + 1 < end_k) {
        buf_b[buf_idx] = FLOAT_TYPEV2(TO_FLOAT_TYPE(data_b_scalar[idx]),
                                        TO_FLOAT_TYPE(data_b_scalar[idx + 1]));
    } else if (idx_n < p.N && block + row * 2 < end_k) {
        buf_b[buf_idx] = FLOAT_TYPEV2(TO_FLOAT_TYPE(data_b_scalar[idx]), 0.0f);
    } else {
        buf_b[buf_idx] = FLOAT_TYPEV2(0.0f);
    }
}
#else
void load_b_to_shmem(const uint pos_b, const uint row, const uint col, const uint ic, const uint _ne1, const uint block, const uint end_k) {
#if LOAD_VEC_B == 8
    if (ALIGNED != 0) {
        // Not supported for b_type bf16 because bf16mat2x4 does not exist
        const u16vec2 row_idx = row_ids[col];
        const uint idx = pos_b + row_idx.y * p.batch_stride_b / LOAD_VEC_B + (row_idx.x % p.ne11) * p.stride_b / LOAD_VEC_B + row;
        const uint buf_idx = col * SHMEM_STRIDE + row * LOAD_VEC_B / 2;
        FLOAT_TYPEV8 bb = FLOAT_TYPEV8(data_b[idx]);
        buf_b[buf_idx + 0] = bb[0].xy;
        buf_b[buf_idx + 1] = bb[0].zw;
        buf_b[buf_idx + 2] = bb[1].xy;
        buf_b[buf_idx + 3] = bb[1].zw;
        return;
    }
#elif LOAD_VEC_B == 4
    if (ALIGNED != 0) {
        const u16vec2 row_idx = row_ids[col];
        const uint idx = pos_b + row_idx.y * p.batch_stride_b / LOAD_VEC_B + (row_idx.x % p.ne11) * p.stride_b / LOAD_VEC_B + row;
        const uint buf_idx = col * SHMEM_STRIDE + row * LOAD_VEC_B / 2;
#if defined(DATA_B_BF16)
        FLOAT_TYPEV4 bb = FLOAT_TYPEV4(TO_FLOAT_TYPE(data_b[idx]));
#else
        FLOAT_TYPEV4 bb = FLOAT_TYPEV4(data_b[idx]);
#endif
        buf_b[buf_idx + 0] = bb.xy;
        buf_b[buf_idx + 1] = bb.zw;
        return;
    }
#endif
    const uint row_i = ic * BN + col;
    const uint buf_idx = col * SHMEM_STRIDE + row;
    if (row_i < _ne1 && block + row * 2 + 1 < end_k) {
        const u16vec2 row_idx = row_ids[col];
        const uint idx = pos_b + row_idx.y * p.batch_stride_b + (row_idx.x % p.ne11) * p.stride_b + row * 2;
        buf_b[buf_idx] = FLOAT_TYPEV2(TO_FLOAT_TYPE(data_b_scalar[idx]),
                                        TO_FLOAT_TYPE(data_b_scalar[idx + 1]));
    } else if (row_i < _ne1 && block + row * 2 < end_k) {
        const u16vec2 row_idx = row_ids[col];
        const uint idx = pos_b + row_idx.y * p.batch_stride_b + (row_idx.x % p.ne11) * p.stride_b + row * 2;
        buf_b[buf_idx] = FLOAT_TYPEV2(TO_FLOAT_TYPE(data_b_scalar[idx]), 0.0f);
    } else {
        buf_b[buf_idx] = FLOAT_TYPEV2(0.0f);
    }
}
#endif
