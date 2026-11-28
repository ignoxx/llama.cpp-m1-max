#include "models.h"
#include "../llama-memory-hybrid-iswa.h"

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(false);

    // the convolution state keeps K, V, the attention output and the FFN output of the widest layer
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }

    if (n_channels_max * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels = n_channels_max;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab_padded}, 0);
    prec_policy.set_acc(output, GGML_PREC_F32);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, 0);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);
        const int64_t n_extent    = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;

        // attention
        layer.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "weight", i), {n_embd, n_embd_head*n_head}, 0);
        layer.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wv        = create_tensor(tn(LLM_TENSOR_ATTN_V,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_head*n_head, n_embd}, 0);
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head*n_head}, 0);

        layer.attn_q_clip    = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", i), {n_embd_head, n_head}, 0);
        layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, 0);

        // relative-position bias
        layer.attn_rel      = create_tensor(tn(LLM_TENSOR_ATTN_REL,      "weight", i), {n_embd, n_rel*n_head}, 0);
        layer.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {n_rel, n_extent}, 0);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (hparams.is_swa(i)) {
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            // full-attention layers: separate Q, K and V input norms, and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, 0);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, 0);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

void llama_model_inkling2::post_load_data() {
    for (int il = 0; il < n_layer_phys(); ++il) {
        const auto & layer = layers[il];
        if (!hparams.is_swa(il)) {
            attn_qkv_inp_norm[il] = concat_weights(
                    { layer.attn_q_inp_norm, layer.attn_k_inp_norm, layer.attn_v_inp_norm },
                    { hparams.n_embd, 3, 1 },
                    format("blk.%d.attn_qkv_inp_norm", il).c_str());
        }
        if (!getenv("LLAMA_QGRS_DISABLE") &&
                layer.wq->type == layer.wqkv_gate->type &&
                layer.wq->type == layer.attn_rel->type &&
                layer.wq->type == layer.attn_sink_proj->type &&
                layer.wq->ne[0] == layer.wqkv_gate->ne[0] &&
                layer.wq->ne[0] == layer.attn_rel->ne[0] &&
                layer.wq->ne[0] == layer.attn_sink_proj->ne[0] &&
                !get_w_scale(layer.wq) && !get_w_scale(layer.wqkv_gate) &&
                !get_w_scale(layer.attn_rel) && !get_w_scale(layer.attn_sink_proj)) {
            const bool stack_kv = hparams.is_swa(il) &&
                    layer.wq->type == layer.wk->type && layer.wq->type == layer.wv->type &&
                    layer.wq->ne[0] == layer.wk->ne[0] && layer.wq->ne[0] == layer.wv->ne[0] &&
                    !get_w_scale(layer.wk) && !get_w_scale(layer.wv);
            if (stack_kv) {
                const int64_t n_all = layer.wq->ne[1] + layer.wqkv_gate->ne[1] + layer.attn_rel->ne[1] +
                        layer.attn_sink_proj->ne[1] + layer.wk->ne[1] + layer.wv->ne[1];
                attn_qgrs[il] = concat_weights(
                        { layer.wq, layer.wqkv_gate, layer.attn_rel, layer.attn_sink_proj, layer.wk, layer.wv },
                        { layer.wq->ne[0], n_all, 1 },
                        format("blk.%d.attn_qgrs", il).c_str());
            } else {
                const int64_t n_qgrs = layer.wq->ne[1] + layer.wqkv_gate->ne[1] + layer.attn_rel->ne[1] + layer.attn_sink_proj->ne[1];
                attn_qgrs[il] = concat_weights(
                        { layer.wq, layer.wqkv_gate, layer.attn_rel, layer.attn_sink_proj },
                        { layer.wq->ne[0], n_qgrs, 1 },
                        format("blk.%d.attn_qgrs", il).c_str());
            }
            if (hdmd.rot.count(layer.wq)) {
                hdmd.rot.emplace(attn_qgrs[il], hdmd.rot.at(layer.wq));
            }
        }
        if (!getenv("LLAMA_INKLING_ROUTER_F32") && layer.ffn_gate_inp && layer.ffn_gate_inp->type == GGML_TYPE_F32) {
            router_f16[layer.ffn_gate_inp] = concat_weights({ layer.ffn_gate_inp },
                    { layer.ffn_gate_inp->ne[0], layer.ffn_gate_inp->ne[1], 1 },
                    format("blk.%d.ffn_gate_inp.f16", il).c_str(), nullptr, GGML_TYPE_F16);
        }
    }

    if (!getenv("LLAMA_LM_HEAD_SCREEN_DISABLE") && output && output->type == GGML_TYPE_Q8_0) {
        lm_head_sign = build_lm_head_sign_q8_0(output, hparams.n_vocab_unpadded);
    }

    if (getenv("LLAMA_CONV_FOLD_DISABLE")) {
        return;
    }

    const int64_t n_conv = hparams.n_shortconv_l_cache;

    for (int il = 0; il < n_layer_phys(); ++il) {
        const auto & layer = layers[il];

        // the K and V convolutions of the full-attention layers add dynamic taps before the scale
        const bool dynamic = !hparams.is_swa(il);
        const std::pair<ggml_tensor *, bool> convs[] = {
            { layer.attn_k_conv, dynamic }, { layer.attn_v_conv, dynamic }, { layer.attn_post_conv, false }, { layer.ffn_post_conv, false },
        };

        for (const auto & [weight, has_dynamic] : convs) {
            const float scale = has_dynamic ? 1.0f : 1.0f/sqrtf(n_conv + 1);
            conv_folded[weight] = concat_weights({ weight }, { weight->ne[0], weight->ne[1], 1 }, (std::string(weight->name) + ".folded").c_str(),
                    [n_conv, scale](uint8_t * data, size_t nbytes) {
                        float * w = (float *) data;
                        for (size_t i = 0; i < nbytes/sizeof(float); i += n_conv) {
                            w[i + n_conv - 1] += 1.0f;
                            for (int64_t k = 0; k < n_conv; ++k) {
                                w[i + k] *= scale;
                            }
                        }
                    });
        }

        if (dynamic) {
            for (ggml_tensor * proj : { layer.attn_k_conv_proj, layer.attn_v_conv_proj }) {
                const size_t row = proj->nb[1];
                conv_proj_rev[proj] = concat_weights({ proj }, { proj->ne[0], proj->ne[1], 1 }, (std::string(proj->name) + ".rev").c_str(),
                        [n_conv, row](uint8_t * data, size_t nbytes) {
                            std::vector<uint8_t> tmp(n_conv*row);
                            for (size_t h = 0; h < nbytes/(n_conv*row); ++h) {
                                uint8_t * rows = data + h*n_conv*row;
                                memcpy(tmp.data(), rows, n_conv*row);
                                for (int64_t l = 0; l < n_conv; ++l) {
                                    memcpy(rows + l*row, tmp.data() + (n_conv - 1 - l)*row, row);
                                }
                            }
                        });
            }
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }

    // x*min(1, t/|x|) = t*x/max(|x|, t), and l2_norm(x, eps) = x/max(|x|, eps)
    return ggml_scale(ctx0, ggml_l2_norm(ctx0, cur, threshold), threshold);
}

// the normalized states of list, last first: [norm(l_n-1), ..., norm(l_0)]
// the stacks are kept per graph, so each block is normalized and copied once and not again for every later mix
ggml_tensor * llama_model_inkling2::graph::mix_stack(const std::vector<ggml_tensor *> & list) {
    const auto it = mix_stacks.find(list);
    if (it != mix_stacks.end()) {
        return it->second;
    }

    ggml_tensor * res = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, list.back(), n_embd, 1, n_tokens), 1e-6f);
    if (list.size() > 1) {
        res = ggml_concat(ctx0, res, mix_stack(std::vector<ggml_tensor *>(list.begin(), list.end() - 1)), 1);
    }

    return mix_stacks[list] = res;
}

// attention over the depth: mix the earlier block outputs and cur with learned queries
ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query,
        ggml_tensor * norm_w, float norm_eps) {
    if (!getenv("LLAMA_MIX_UNFUSED")) {
        // one op: the norm of cur, the scores, the softmax, the weighted sum, and optional trailing RMSNorm * norm_w
        return ggml_depth_mix_norm(ctx0, ggml_reshape_2d(ctx0, cur, n_embd, n_tokens), ggml_reshape_2d(ctx0, query, n_embd, ggml_nelements(query)/n_embd),
                blocks.empty() ? nullptr : mix_stack(blocks), 1e-6f, norm_w, norm_eps);
    }

    // [norm(b_n-1), ..., norm(b_0), norm(cur)]
    ggml_tensor * states = mix_stack({cur});
    if (!blocks.empty()) {
        states = ggml_concat(ctx0, mix_stack(blocks), states, 1);
    }

    // one token needs no copy of the queries
    ggml_tensor * queries = n_tokens == 1 ? query :
        ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    // [n_embd, n_tokens, n_queries], as ggml_depth_mix
    ggml_tensor * out = ggml_cont(ctx0, ggml_permute(ctx0, ggml_mul_mat(ctx0, scores, ggml_cont(ctx0, ggml_transpose(ctx0, states))), 2, 0, 1, 3));
    if (norm_w) {
        out = ggml_rms_norm(ctx0, out, norm_eps);
        out = ggml_mul(ctx0, out, ggml_reshape_3d(ctx0, norm_w, n_embd, 1, norm_w->ne[1]));
    }
    return out;
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset,
        bool taps_rev,
        ggml_tensor * residual,
        ggml_tensor * moe_w,
        int32_t head_dim,
        int32_t norm_mode,
        float   norm_param) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

    const auto & folded = static_cast<const llama_model_inkling2 &>(model).conv_folded;
    const auto it = folded.find(weight);
    const bool is_folded = it != folded.end();
    const bool has_dynamic = dynamic != nullptr;

    // one token of one sequence, the weights folded: the conv and the next state in one op, then one copy into the cache
    // safe even when cparams.n_rs_seq > 0: for n=1, build_conv_state_store writes only Kw=1 slot (slot 0 = head), which is this exact cell
    if (n_tokens == 1 && n_seqs == 1 && is_folded && (!dynamic || taps_rev) && !getenv("LLAMA_CONV_STEP_DISABLE")) {
        ggml_tensor * w = it->second;

        // the residual in the same kernel (the post convolutions, whose output scale is in the weights), and the next
        // state written straight into its cache cell
        const size_t row_size = state->nb[1];
        ggml_tensor * cell = ggml_view_2d(ctx0, state, (n_conv - 1)*n_channels, 1, row_size,
                inp->mctx->get_head()*row_size + offset*(n_conv - 1)*ggml_element_size(state));
        ggml_tensor * out;
        if (moe_w) {
            out = ggml_ssm_conv_step_moe_to(ctx0, past, cur, moe_w, w, residual, cell);
        } else if (norm_mode != 0) {
            const float out_scale = has_dynamic ? 1.0f/sqrtf(2*n_conv + 1) : 1.0f;
            out = ggml_ssm_conv_step_norm_to(ctx0, past, ggml_reshape_2d(ctx0, cur, n_channels, 1), it->second,
                    has_dynamic ? ggml_reshape_2d(ctx0, dynamic, dynamic->ne[0], 1) : nullptr,
                    cell, head_dim, norm_mode, norm_param, out_scale);
        } else {
            if (dynamic) {
                const int64_t n_heads = dynamic->ne[0]/n_conv;
                w = ggml_add(ctx0, ggml_reshape_3d(ctx0, w, n_conv, n_channels/n_heads, n_heads), ggml_reshape_3d(ctx0, dynamic, n_conv, 1, n_heads));
                w = ggml_reshape_2d(ctx0, w, n_conv, n_channels);
            }
            out = ggml_ssm_conv_step_to(ctx0, past, ggml_reshape_2d(ctx0, cur, n_channels, 1), w, dynamic ? nullptr : residual, cell);
        }
        ggml_build_forward_expand(gf, out);
        if (has_dynamic && norm_mode == 0) {
            out = ggml_scale(ctx0, out, 1.0f/sqrtf(2*n_conv + 1));
            return residual ? ggml_add(ctx0, residual, out) : out;
        }
        return out;
    }

    // a batch of one sequence, the weights folded: the conv reads [past; cur] in place, writes the next state
    // (including Kw rollback slots when cparams.n_rs_seq > 0) straight into its cache cell, and fuses output scale and residual add
    if (n_seqs == 1 && n_tokens >= 2 && is_folded && (!dynamic || taps_rev) &&
            ggml_is_contiguous(cur) && (!dynamic || ggml_is_contiguous(dynamic)) && !getenv("LLAMA_CONV_SPLIT_DISABLE")) {
        ggml_tensor * past2 = ggml_view_2d(ctx0, history, n_conv - 1, n_channels, history->nb[1], offset*history->nb[1]);
        ggml_tensor * cur2  = ggml_reshape_2d(ctx0, cur, n_channels, n_tokens);
        ggml_tensor * taps  = dynamic ? ggml_reshape_3d(ctx0, dynamic, n_conv, dynamic->ne[0]/n_conv, n_tokens) : nullptr;

        const size_t row_size = state->nb[1];
        ggml_tensor * cell = ggml_view_2d(ctx0, state, (n_conv - 1)*n_channels, 1, row_size,
                inp->mctx->get_head()*row_size + offset*(n_conv - 1)*ggml_element_size(state));
        const float out_scale = has_dynamic ? 1.0f/sqrtf(2*n_conv + 1) : 1.0f;
        ggml_tensor * out = ggml_ssm_conv_split_to(ctx0, past2, cur2, it->second, taps, residual, cell, out_scale);
        if (cparams.n_rs_seq > 0) {
            const int32_t kw = (int32_t) std::min<int64_t>(n_tokens, (int64_t) cparams.n_rs_seq + 1);
            const uint64_t nb_sto_slot = (uint64_t) inp->mctx->get_size() * row_size;
            out->op_params[1] = kw;
            memcpy((int32_t *) out->op_params + 2, &nb_sto_slot, sizeof(nb_sto_slot));
        }
        ggml_build_forward_expand(gf, out);
        return out;
    }

    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));
    x = ggml_concat(ctx0, past, x, 0);

    build_conv_state_store(inp, state, x, n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state));

    ggml_tensor * w = is_folded ? it->second : weight;

    if (dynamic && taps_rev && n_tokens == 1) {
        // one token: the taps are per-head offsets of the conv weights, conv(x, w) + sum_k x_k*tap_k = conv(x, w + tap)
        const int64_t n_heads = dynamic->ne[0]/n_conv;
        w = ggml_add(ctx0, ggml_reshape_3d(ctx0, w, n_conv, n_channels/n_heads, n_heads), ggml_reshape_3d(ctx0, dynamic, n_conv, 1, n_heads));
        w = ggml_reshape_2d(ctx0, w, n_conv, n_channels);
        dynamic = nullptr;
    }

    // one sequence with the residual in the weights and the taps in conv order (taps_rev): the conv and the taps in one op
    if (dynamic && taps_rev && is_folded && n_seqs == 1 && ggml_is_contiguous(dynamic) && !getenv("LLAMA_CONV_DYN_DISABLE")) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;
        ggml_tensor * out = ggml_ssm_conv_dyn(ctx0, x, w, ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens));
        out = ggml_scale(ctx0, out, 1.0f/sqrtf(2*n_conv + 1));
        return residual ? ggml_add(ctx0, residual, out) : out;
    }

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, w);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            const int64_t i_tap  = taps_rev ? n_conv - 1 - lag : lag;
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], i_tap*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    if (is_folded) {
        // the residual is in the weights, and the scale too without dynamic taps
        out = has_dynamic ? ggml_scale(ctx0, out, 1.0f/sqrtf(2*n_conv + 1)) : out;
        return residual ? ggml_add(ctx0, residual, out) : out;
    }

    out = ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((has_dynamic ? 2 : 1)*n_conv + 1));
    return residual ? ggml_add(ctx0, residual, out) : out;
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl,
        ggml_tensor * norm_w, float norm_eps) {
    ggml_tensor * cur3 = ggml_reshape_3d(ctx0, cur,     n_embd, n_tokens, 1);
    ggml_tensor * msg3 = ggml_reshape_3d(ctx0, message, n_embd, n_tokens, 1);
    ggml_tensor * gate;
    if (n_tokens == 1 && n_embd % 4 == 0 && n_embd <= 3840 && (!loras || loras->empty()) &&
            loop.ctrl_down[ctrl]->type == GGML_TYPE_F16 && !getenv("LLAMA_GATE_MIX_DISABLE") && !getenv("LLAMA_CTRL_MM_UNFUSED")) {
        gate = ggml_reshape_2d(ctx0, ggml_rms_norm_pair_mm(ctx0, cur3, msg3, loop.ctrl_down[ctrl], 1e-6f), loop.ctrl_down[ctrl]->ne[1], n_tokens);
    } else {
        if (!getenv("LLAMA_GATE_MIX_DISABLE")) {
            gate = ggml_reshape_2d(ctx0, ggml_rms_norm_pair(ctx0, cur3, msg3, 1e-6f), 2*n_embd, n_tokens);
        } else {
            // cur and message as two rows of one rms_norm, then side by side: [norm(cur); norm(message)]
            gate = ggml_concat(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), ggml_reshape_3d(ctx0, message, n_embd, 1, n_tokens), 1);
            gate = ggml_reshape_2d(ctx0, ggml_rms_norm(ctx0, gate, 1e-6f), 2*n_embd, n_tokens);
        }
        gate = build_lora_mm(loop.ctrl_down[ctrl], gate);
    }

    if (ctrl == LOOP_CTRL_FFN && loop.ffn_gain_forget && !getenv("LLAMA_GATE_MIX_DISABLE")) {
        // the gain and forget projections in one mat-mul, the tanh, mix and optional trailing norm in one op
        ggml_tensor * gf = build_lora_mm(loop.ffn_gain_forget, gate);
        ggml_tensor * gain   = ggml_view_3d(ctx0, gf, n_embd, n_tokens, 1, gf->nb[1], gf->nb[1]*n_tokens, 0);
        ggml_tensor * forget = ggml_view_3d(ctx0, gf, n_embd, n_tokens, 1, gf->nb[1], gf->nb[1]*n_tokens, n_embd*ggml_element_size(gf));
        return ggml_reshape_2d(ctx0, ggml_gate_mix_norm(ctx0, cur3, msg3, gain, forget, norm_w, norm_eps), n_embd, n_tokens);
    }

    ggml_tensor * gain   = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_gain[ctrl],   gate));
    ggml_tensor * forget = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_forget[ctrl], gate));

    ggml_tensor * out = ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
    if (norm_w) {
        out = build_norm(out, norm_w, nullptr, LLM_NORM_RMS, -1);
    }
    return out;
}

// control() for the Q, K and V inputs in one batched pass over the stacked controller weights: [n_embd, n_tokens, 3]
// cur has shape [n_embd, n_tokens, 1] (SWA, broadcast) or [n_embd, n_tokens, 3] (full-attention)
ggml_tensor * llama_model_inkling2::graph::control_qkv(ggml_tensor * cur, ggml_tensor * messages, const loop_layer & loop,
        ggml_tensor * norm_w, float norm_eps) {
    ggml_tensor * message = ggml_view_3d(ctx0, messages, n_embd, n_tokens, 3, messages->nb[1], messages->nb[2], LOOP_CTRL_Q*messages->nb[2]);

    ggml_tensor * gate;
    if (n_tokens == 1 && n_embd % 4 == 0 && n_embd <= 3840 &&
            loop.qkv_down->type == GGML_TYPE_F16 && !getenv("LLAMA_GATE_MIX_DISABLE") && !getenv("LLAMA_CTRL_MM_UNFUSED")) {
        gate = ggml_rms_norm_pair_mm(ctx0, cur, message, loop.qkv_down, 1e-6f);
    } else {
        if (!getenv("LLAMA_GATE_MIX_DISABLE")) {
            gate = ggml_rms_norm_pair(ctx0, cur, message, 1e-6f);
        } else {
            ggml_tensor * cur3 = cur->ne[2] == 3 ? cur :
                ggml_repeat(ctx0, cur, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, n_tokens, 3));
            gate = ggml_concat(ctx0, ggml_reshape_4d(ctx0, cur3, n_embd, 1, n_tokens, 3), ggml_reshape_4d(ctx0, message, n_embd, 1, n_tokens, 3), 1);
            gate = ggml_reshape_3d(ctx0, ggml_rms_norm(ctx0, gate, 1e-6f), 2*n_embd, n_tokens, 3);
        }
        gate = ggml_mul_mat(ctx0, loop.qkv_down, gate);
    }

    // [gain; forget] per controller and token: [2*n_embd, n_tokens, 3]
    ggml_tensor * gf = ggml_mul_mat(ctx0, loop.qkv_gain_forget, gate);
    if (!getenv("LLAMA_GATE_MIX_DISABLE")) {
        ggml_tensor * gain   = ggml_view_3d(ctx0, gf, n_embd, n_tokens, 3, gf->nb[1], gf->nb[2], 0);
        ggml_tensor * forget = ggml_view_3d(ctx0, gf, n_embd, n_tokens, 3, gf->nb[1], gf->nb[2], n_embd*ggml_element_size(gf));
        return ggml_gate_mix_norm(ctx0, cur, message, gain, forget, norm_w, norm_eps);
    }
    ggml_tensor * cur3 = cur->ne[2] == 3 ? cur :
        ggml_repeat(ctx0, cur, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, n_tokens, 3));
    gf = ggml_tanh(ctx0, gf);
    ggml_tensor * gain   = ggml_view_3d(ctx0, gf, n_embd, n_tokens, 3, gf->nb[1], gf->nb[2], 0);
    ggml_tensor * forget = ggml_view_3d(ctx0, gf, n_embd, n_tokens, 3, gf->nb[1], gf->nb[2], n_embd*ggml_element_size(gf));

    ggml_tensor * out = ggml_add(ctx0, ggml_sub(ctx0, cur3, ggml_mul(ctx0, forget, cur3)), ggml_mul(ctx0, gain, message));
    if (norm_w) {
        out = ggml_rms_norm(ctx0, out, norm_eps);
        out = ggml_mul(ctx0, out, ggml_reshape_3d(ctx0, norm_w, n_embd, 1, norm_w->ne[1]));
    }
    return out;
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    inp  = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa);
    recr = inp->get_recr();

    ggml_tensor * inp_pos = build_inp_pos();
    inp_out_ids = build_inp_out_ids();

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the full-attention layers
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    return cur;
}

void llama_model_inkling2::graph::ane_proj(ggml_tensor * const * x, int n_x, ggml_tensor * const * w, const int * w_in, int n_w, ggml_tensor ** out) {
    static const int n_ane = getenv("LLAMA_ANE_TOKENS") ? atoi(getenv("LLAMA_ANE_TOKENS")) : 0;

    // the ANE takes plain weights only, and needs a GPU share worth overlapping
    bool use_ane = n_ane > 0 && n_tokens >= n_ane + 64 && (!loras || loras->empty()) && n_w <= GGML_ANE_MAX_W;
    for (int j = 0; use_ane && j < n_w; ++j) {
        use_ane = !model.get_w_scale(w[j]) && build_hadamard_input(w[j], x[w_in[j]]) == x[w_in[j]] && w[j]->ne[1] % 4 == 0;
    }
    if (!use_ane) {
        for (int j = 0; j < n_w; ++j) {
            out[j] = build_lora_mm(w[j], x[w_in[j]]);
        }
        return;
    }

    // the inputs as given, also when they are the same tensor (SWA layers without messages): one program per layer for
    // all loop passes keeps the program count low - the ANE evicts and reloads programs past ~50 loaded (M1 Max)
    ggml_tensor * a = ggml_ane_mm(ctx0, const_cast<ggml_tensor **>(x), n_x, const_cast<ggml_tensor **>(w), w_in, n_w, n_ane);
    ggml_build_forward_expand(gf, a);

    ggml_tensor * g[GGML_ANE_MAX_W];
    for (int j = 0; j < n_w; ++j) {
        ggml_tensor * xj = x[w_in[j]];
        g[j] = ggml_mul_mat(ctx0, w[j], ggml_view_2d(ctx0, xj, xj->ne[0], n_tokens - n_ane, xj->nb[1], n_ane*xj->nb[1]));
        ggml_build_forward_expand(gf, g[j]);
    }

    ggml_tensor * aw = ggml_ane_wait(ctx0, a);
    int64_t off = 0;
    for (int j = 0; j < n_w; ++j) {
        ggml_tensor * av = ggml_view_2d(ctx0, aw, w[j]->ne[1], n_ane, aw->nb[1], off*ggml_element_size(aw));
        out[j] = ggml_concat(ctx0, av, g[j], 1);
        off += w[j]->ne[1];
    }
}

void llama_model_inkling2::graph::prebuild_histories() {
    const int n_layers = (int) hparams.n_layer();
    const int32_t state_size = hparams.n_embd_r();
    const int32_t n_seqs     = ubatch.n_seqs;
    const auto * kv_state    = recr->mctx;
    const uint32_t n_rs      = kv_state->get_n_rs();
    const uint32_t rs_head   = kv_state->get_head();
    const int32_t  rs_zero   = kv_state->get_rs_z();

    // Expand all zero-fills first (one concurrent wave), then all state gathers (one concurrent wave),
    // instead of interleaving fill + get_rows per layer (which inserts a barrier after every layer).
    std::vector<ggml_tensor *> states_vec(n_layers);
    for (int il = 0; il < n_layers; ++il) {
        ggml_tensor * s = kv_state->get_r_l(il);
        ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);
        states_vec[il] = states;

        if (rs_zero >= 0) {
            ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size, rs_zero*states->nb[1]);
            ggml_build_forward_expand(gf, ggml_fill_inplace(ctx0, state_zero, 0.0f));
        }
    }

    const int64_t i0 = n_rs - recr->s_copy->ne[0];
    const bool zero_copy_hist = n_tokens == 1 && n_seqs == 1 && n_rs == 1 && rs_zero < 0 &&
            cparams.n_rs_seq == 0 && kv_state->s_copy(0) == (int32_t) rs_head && !getenv("LLAMA_HIST_COPY_FORCE");
    std::vector<ggml_tensor *> extras;
    extras.reserve(n_layers);
    for (int il = 0; il < n_layers; ++il) {
        ggml_tensor * s = kv_state->get_r_l(il);
        if (zero_copy_hist && (int64_t) rs_head < s->ne[1]) {
            // In-place recurrent state view at rs_head (works for both -np 1 and multi-slot -np N when s_copy(0)==rs_head):
            // all 1-tok conv kernels read channel r's past into registers before writing channel r's next state in the same thread.
            ggml_tensor * h = ggml_view_3d(ctx0, states_vec[il],
                    hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, 1,
                    (hparams.n_shortconv_l_cache - 1)*ggml_element_size(states_vec[il]),
                    states_vec[il]->nb[1], (size_t) rs_head * states_vec[il]->nb[1]);
            histories[il] = h;
            continue;
        }
        ggml_tensor * states_all = ggml_get_rows(ctx0, states_vec[il], recr->s_copy);
        ggml_tensor * h = ggml_view_2d(ctx0, states_all, state_size, n_seqs, states_all->nb[1], 0);
        h = ggml_reshape_3d(ctx0, h, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, n_seqs);
        ggml_build_forward_expand(gf, h);
        histories[il] = h;

        if (n_rs > (uint32_t) n_seqs) {
            ggml_tensor * states_extra = ggml_view_2d(ctx0, states_all, state_size, n_rs - n_seqs, states_all->nb[1], (n_seqs - i0)*states_all->nb[1]);
            extras.push_back(ggml_cpy(ctx0, states_extra,
                    ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));
        }
    }
    for (ggml_tensor * cpy : extras) {
        ggml_build_forward_expand(gf, cpy);
    }
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop) {
    GGML_ASSERT(!messages == !loop);

    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    // the message of controller ctrl, [n_embd, n_tokens]
    auto message = [&](int ctrl) {
        return ggml_view_2d(ctx0, messages, n_embd, n_tokens, messages->nb[1], ctrl*messages->nb[2]);
    };

    ggml_tensor * state   = recr->mctx->get_r_l(il);
    ggml_tensor * history = histories.count(il) ? histories.at(il) : nullptr;
    if (!history) {
        history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
        history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);
    }

    ggml_tensor * inpSA = cur;

    const auto & qkv_norms = static_cast<const llama_model_inkling2 &>(model).attn_qkv_inp_norm;
    ggml_tensor * attn_norm_w = is_swa ? layer.attn_norm : (qkv_norms.count(ip) ? qkv_norms.at(ip) : nullptr);

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    bool attn_normed = false;
    if (!messages) {
        if (layer.attn_res_query) {
            ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query, attn_norm_w, hparams.f_norm_rms_eps);
            attn_normed = attn_norm_w != nullptr;
            if (is_swa) {
                inputs[0] = inputs[1] = inputs[2] = ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[1], 0);
            } else {
                for (int j = 0; j < 3; ++j) {
                    inputs[j] = ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[1], j*mixed->nb[2]);
                }
            }
        }
    } else if (loop->qkv_down && !getenv("LLAMA_QKV_CTRL_SERIAL")) {
        ggml_tensor * mixed = layer.attn_res_query ? mix(blocks, cur, layer.attn_res_query)
                                                   : ggml_reshape_3d(ctx0, cur, n_embd, n_tokens, 1);
        ggml_tensor * out = control_qkv(mixed, messages, *loop, attn_norm_w, hparams.f_norm_rms_eps);
        attn_normed = attn_norm_w != nullptr;
        for (int j = 0; j < 3; ++j) {
            inputs[j] = ggml_view_2d(ctx0, out, n_embd, n_tokens, out->nb[1], j*out->nb[2]);
        }
    } else {
        if (layer.attn_res_query) {
            ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query);
            if (is_swa) {
                inputs[0] = inputs[1] = inputs[2] = ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[1], 0);
            } else {
                for (int j = 0; j < 3; ++j) {
                    inputs[j] = ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[1], j*mixed->nb[2]);
                }
            }
        }
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], message(LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j);
        }
    }

    if (!attn_normed) {
        if (is_swa && messages) {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
            }
        } else if (is_swa) {
            inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
            inputs[1] = inputs[2] = inputs[0];
        } else {
            inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
            inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
            inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
        }
        // the input norms next to each other in the graph (one concurrent phase), then the projections (another)
        for (int j = 0; j < 3; ++j) {
            ggml_build_forward_expand(gf, inputs[j]);
        }
    }

    // self-attention
    {
        // the dynamic taps in reverse lag order when post_load_data made the reversed projections
        const auto & rev = static_cast<const llama_model_inkling2 &>(model).conv_proj_rev;
        auto conv_proj = [&](ggml_tensor * proj) {
            const auto it = rev.find(proj);
            return it == rev.end() ? proj : it->second;
        };
        const bool taps_rev = !is_swa && rev.count(layer.attn_k_conv_proj) && rev.count(layer.attn_v_conv_proj);

        const auto & qgrs_map = static_cast<const llama_model_inkling2 &>(model).attn_qgrs;
        static const int n_ane = getenv("LLAMA_ANE_TOKENS") ? atoi(getenv("LLAMA_ANE_TOKENS")) : 0;
        const bool ane_active = n_ane > 0 && n_tokens >= n_ane + 64;
        const bool use_qgrs = !ane_active && (!loras || loras->empty()) && qgrs_map.count(ip) && !getenv("LLAMA_QGRS_DISABLE");

        ggml_tensor * proj[5];
        ggml_tensor * k_taps = is_swa ? nullptr : build_lora_mm(conv_proj(layer.attn_k_conv_proj), inputs[1]);
        ggml_tensor * v_taps = is_swa ? nullptr : build_lora_mm(conv_proj(layer.attn_v_conv_proj), inputs[2]);
        ggml_tensor * sinks  = nullptr;
        ggml_tensor * Qcur   = nullptr;
        ggml_tensor * Rcur   = nullptr;

        if (use_qgrs) {
            const int64_t nq = layer.wq->ne[1];
            const int64_t ng = layer.wqkv_gate->ne[1];
            const int64_t nr = layer.attn_rel->ne[1];
            const int64_t ns = layer.attn_sink_proj->ne[1];
            const int64_t nk = layer.wk->ne[1];
            const int64_t nv = layer.wv->ne[1];
            const int64_t n_qgrs_only = nq + ng + nr + ns;

            ggml_tensor * w_qgrs = qgrs_map.at(ip);
            const bool has_stacked_kv = w_qgrs->ne[1] == n_qgrs_only + nk + nv;

            if (has_stacked_kv && !messages && n_tokens == 1) {
                // SWA pass-0/prelude/postlude: inputs[0] == inputs[1] == inputs[2], compute all 6 projections in one matmul
                ggml_tensor * qgrs = build_lora_mm(w_qgrs, inputs[0]);
                ggml_build_forward_expand(gf, qgrs);
                const size_t es = ggml_element_size(qgrs);
                Qcur    = ggml_view_3d(ctx0, qgrs, n_embd_head,        n_head, n_tokens, n_embd_head*es,        qgrs->nb[1], 0);
                proj[1] = ggml_view_2d(ctx0, qgrs, ng,                         n_tokens,                        qgrs->nb[1], nq*es);
                Rcur    = ggml_view_3d(ctx0, qgrs, hparams.n_relative, n_head, n_tokens, hparams.n_relative*es, qgrs->nb[1], (nq + ng)*es);
                sinks   = ggml_view_2d(ctx0, qgrs, ns,                         n_tokens,                        qgrs->nb[1], (nq + ng + nr)*es);
                proj[3] = ggml_view_2d(ctx0, qgrs, nk,                         n_tokens,                        qgrs->nb[1], n_qgrs_only*es);
                proj[4] = ggml_view_2d(ctx0, qgrs, nv,                         n_tokens,                        qgrs->nb[1], (n_qgrs_only + nk)*es);
            } else {
                ggml_tensor * w_q = has_stacked_kv
                    ? ggml_view_2d(ctx0, w_qgrs, w_qgrs->ne[0], n_qgrs_only, w_qgrs->nb[1], 0)
                    : w_qgrs;
                ggml_tensor * inp0_q = has_stacked_kv ? build_hadamard_input(w_qgrs, inputs[0]) : inputs[0];
                ggml_tensor * qgrs = build_lora_mm(w_q, inp0_q);
                proj[3] = build_lora_mm(layer.wk, inputs[1]);
                proj[4] = build_lora_mm(layer.wv, inputs[2]);

                for (ggml_tensor * t : { qgrs, proj[3], proj[4], k_taps, v_taps }) {
                    if (t) {
                        ggml_build_forward_expand(gf, t);
                    }
                }

                const size_t es = ggml_element_size(qgrs);
                Qcur    = ggml_view_3d(ctx0, qgrs, n_embd_head,        n_head, n_tokens, n_embd_head*es,        qgrs->nb[1], 0);
                proj[1] = ggml_view_2d(ctx0, qgrs, ng,                         n_tokens,                        qgrs->nb[1], nq*es);
                Rcur    = ggml_view_3d(ctx0, qgrs, hparams.n_relative, n_head, n_tokens, hparams.n_relative*es, qgrs->nb[1], (nq + ng)*es);
                sinks   = ggml_view_2d(ctx0, qgrs, ns,                         n_tokens,                        qgrs->nb[1], (nq + ng + nr)*es);
            }
        } else {
            // the dense input projections, split between the ANE and the GPU when enabled
            {
                ggml_tensor * const pw[5] = { layer.wq, layer.wqkv_gate, layer.attn_rel, layer.wk, layer.wv };
                const int pin[5] = { 0, 0, 0, 1, 2 };
                ane_proj(inputs, 3, pw, pin, 5, proj);
            }
            sinks = build_lora_mm(layer.attn_sink_proj, inputs[0]);

            // all projections of the layer inputs next to each other in the graph: they are independent, so the GPU runs them
            // in one concurrent phase instead of one per consumer chain (fewer barriers, decode)
            for (ggml_tensor * t : { proj[0], proj[1], proj[2], proj[3], proj[4], k_taps, v_taps, sinks }) {
                if (t) {
                    ggml_build_forward_expand(gf, t);
                }
            }
            Qcur  = ggml_reshape_3d(ctx0, proj[0], n_embd_head,        n_head, n_tokens);
            Rcur  = ggml_reshape_3d(ctx0, proj[2], hparams.n_relative, n_head, n_tokens);
            sinks = ggml_reshape_2d(ctx0, sinks,   n_head,                     n_tokens);
        }

        const auto & folded_map = static_cast<const llama_model_inkling2 &>(model).conv_folded;
        const bool fuse_kv_norm = (is_swa || taps_rev) && n_tokens == 1 && ubatch.n_seqs == 1 &&
                folded_map.count(layer.attn_k_conv) && folded_map.count(layer.attn_v_conv) && !getenv("LLAMA_CONV_STEP_DISABLE");

        const auto * inp_attn = inp->get_attn();
        const auto * mctx_kv  = is_swa ? inp_attn->mctx->get_swa() : inp_attn->mctx->get_base();
        auto * k_rot = is_swa ? inp_attn->self_k_rot_swa[il] : inp_attn->self_k_rot[il];
        auto * v_rot = is_swa ? inp_attn->self_v_rot_swa[il] : inp_attn->self_v_rot[il];
        ggml_tensor * k_raw = (fuse_kv_norm && !cparams.training && !k_rot && !mctx_kv->get_k_scale(il) && !getenv("LLAMA_KV_FUSE_DISABLE"))
                ? mctx_kv->get_k_raw_f16(il) : nullptr;
        ggml_tensor * v_raw = (fuse_kv_norm && !cparams.training && !v_rot && !mctx_kv->get_v_scale(il) && !getenv("LLAMA_KV_FUSE_DISABLE"))
                ? mctx_kv->get_v_raw_f16(il) : nullptr;
        const bool fuse_kv_store = k_raw && v_raw && k_raw->ne[0] == n_embd_k_gqa && v_raw->ne[0] == n_embd_v_gqa;

        ggml_tensor * Kcur = nullptr;
        ggml_tensor * Vcur = nullptr;
        if (fuse_kv_store) {
            const int64_t n_conv = hparams.n_shortconv_l_cache;
            const size_t row_size = state->nb[1];
            const float out_scale = is_swa ? 1.0f : 1.0f/sqrtf(2*n_conv + 1);
            ggml_tensor * k_past = ggml_view_3d(ctx0, history, n_conv - 1, n_embd_k_gqa, 1, history->nb[1], history->nb[2], 0);
            ggml_tensor * v_past = ggml_view_3d(ctx0, history, n_conv - 1, n_embd_v_gqa, 1, history->nb[1], history->nb[2], n_embd_k_gqa*history->nb[1]);
            ggml_tensor * k_cell = ggml_view_2d(ctx0, state, (n_conv - 1)*n_embd_k_gqa, 1, row_size, recr->mctx->get_head()*row_size);
            ggml_tensor * v_cell = ggml_view_2d(ctx0, state, (n_conv - 1)*n_embd_v_gqa, 1, row_size,
                    recr->mctx->get_head()*row_size + n_embd_k_gqa*(n_conv - 1)*ggml_element_size(state));
            ggml_tensor * k_idxs = is_swa ? inp_attn->get_k_idxs_swa() : inp_attn->get_k_idxs();
            ggml_tensor * v_idxs = is_swa ? inp_attn->get_v_idxs_swa() : inp_attn->get_v_idxs();
            ggml_tensor * k_store = ggml_ssm_conv_step_norm_kv(ctx0, k_past, ggml_reshape_2d(ctx0, proj[3], n_embd_k_gqa, 1),
                    folded_map.at(layer.attn_k_conv), k_taps ? ggml_reshape_2d(ctx0, k_taps, k_taps->ne[0], 1) : nullptr,
                    k_cell, k_raw, k_idxs, (int32_t) n_embd_head, 1, hparams.f_qk_clip, out_scale);
            ggml_tensor * v_store = ggml_ssm_conv_step_norm_kv(ctx0, v_past, ggml_reshape_2d(ctx0, proj[4], n_embd_v_gqa, 1),
                    folded_map.at(layer.attn_v_conv), v_taps ? ggml_reshape_2d(ctx0, v_taps, v_taps->ne[0], 1) : nullptr,
                    v_cell, v_raw, v_idxs, (int32_t) n_embd_head, 2, hparams.f_norm_rms_eps, out_scale);
            ggml_build_forward_expand(gf, k_store);
            ggml_build_forward_expand(gf, v_store);
        } else {
            Kcur = convolve(proj[3], layer.attn_k_conv, k_taps, state, history, recr, 0, taps_rev, nullptr, nullptr,
                    fuse_kv_norm ? (int32_t) n_embd_head : 0, fuse_kv_norm ? 1 : 0, hparams.f_qk_clip);
            Vcur = convolve(proj[4], layer.attn_v_conv, v_taps, state, history, recr, n_embd_k_gqa, taps_rev, nullptr, nullptr,
                    fuse_kv_norm ? (int32_t) n_embd_head : 0, fuse_kv_norm ? 2 : 0, hparams.f_norm_rms_eps);
            Kcur = fuse_kv_norm ? ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens)
                                : clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr, hparams.f_qk_clip);
            Vcur = fuse_kv_norm ? ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens)
                                : ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        }

        const bool fuse_rel_clip = ggml_is_contiguous(Rcur) && !getenv("LLAMA_REL_TABLE_UNFUSED") &&
                !getenv("LLAMA_REL_CLIP_FUSE_DISABLE") && layer.attn_rel_clip &&
                layer.attn_rel_clip->type == GGML_TYPE_F32 && hparams.f_relative_clip > 0.0f;

        Qcur = clip(Qcur, layer.attn_q_clip, hparams.f_qk_clip);
        if (!fuse_rel_clip) {
            Rcur = clip(Rcur, layer.attn_rel_clip, hparams.f_relative_clip);
        }

        if (is_swa) {
            // expand Qcur and Rcur alongside Kcur and Vcur so all four run in one concurrent wave
            ggml_build_forward_expand(gf, Qcur);
            if (!fuse_rel_clip) {
                ggml_build_forward_expand(gf, Rcur);
            }
        }

        if (!is_swa) {
            Qcur = ggml_mul(ctx0, Qcur, tau);
            if (!fuse_rel_clip) {
                Rcur = ggml_mul(ctx0, Rcur, tau);
            }
        }

        cb(Qcur, "Qcur", il);
        if (Kcur) { cb(Kcur, "Kcur", il); }
        if (Vcur) { cb(Vcur, "Vcur", il); }
        cb(Rcur, "Rcur", il);

        // the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))), with a zero sink
        ggml_tensor * table;
        if (ggml_is_contiguous(Rcur) && !getenv("LLAMA_REL_TABLE_UNFUSED")) {
            // r on the bias table, the zero bin past the extent and the sink in one op
            table = ggml_rel_bias_table(ctx0, layer.attn_rel_bias, Rcur, sinks);
            if (!getenv("LLAMA_REL_TRIM_DISABLE")) {
                const int32_t * ab_ptr = is_swa ? &inp->active_bins_swa : &inp->active_bins;
                static_assert(sizeof(ab_ptr) <= sizeof(table->op_params), "pointer must fit in op_params");
                memcpy(table->op_params, &ab_ptr, sizeof(ab_ptr));
            }
            if (fuse_rel_clip) {
                table->src[3] = layer.attn_rel_clip;
                table->src[4] = is_swa ? nullptr : tau;
                const float rclip = hparams.f_relative_clip;
                memcpy(&table->op_params[2], &rclip, sizeof(rclip));
            }
        } else {
            table = ggml_mul_mat(ctx0, ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0), Rcur);
            table = ggml_sub(ctx0, table, ggml_view_3d(ctx0, sinks, 1, n_head, n_tokens, sinks->nb[0], sinks->nb[1], 0));
        }

        // one zero tensor per head count for the whole graph
        ggml_tensor *& zero = zero_sinks[n_head];
        if (!zero) {
            zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
        }
        sinks = zero;

        cur = build_attn(inp,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, table, sinks, 1.0f/sqrtf(n_embd_head), il);

        // the first layer of each block starts a new residual stream, the other layers add it here
        const bool block_start = ip % hparams.attn_res_block_size == 0;
        const bool fuse_attn_out_conv = n_tokens == 1 && ubatch.n_seqs == 1 &&
                (layer.wo->type == GGML_TYPE_Q8_0 || layer.wo->type == GGML_TYPE_IQ4_NL || layer.wo->type == GGML_TYPE_Q4_0) && layer.wo->ne[0] % 32 == 0 &&
                (!loras || loras->empty()) && folded_map.count(layer.attn_post_conv) &&
                (!hdmd || !hdmd->rot.count(layer.wo)) &&
                !getenv("LLAMA_CONV_STEP_DISABLE") && !getenv("LLAMA_ATTN_OUT_CONV_DISABLE");
        if (fuse_attn_out_conv) {
            const int64_t n_conv = hparams.n_shortconv_l_cache;
            const int64_t offset = 2*n_embd_k_gqa;
            ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_embd, 1, history->nb[1], history->nb[2], offset*history->nb[1]);
            const size_t row_size = state->nb[1];
            ggml_tensor * cell = ggml_view_2d(ctx0, state, (n_conv - 1)*n_embd, 1, row_size,
                    recr->mctx->get_head()*row_size + offset*(n_conv - 1)*ggml_element_size(state));
            cur = ggml_attn_out_conv(ctx0, layer.wo, ggml_reshape_2d(ctx0, cur, layer.wo->ne[0], 1),
                    ggml_reshape_2d(ctx0, proj[1], layer.wo->ne[0], 1),
                    past, folded_map.at(layer.attn_post_conv), cell, block_start ? nullptr : inpSA);
            ggml_build_forward_expand(gf, cur);
        } else {
            cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, proj[1]));
            {
                ggml_tensor * const ow[1] = { layer.wo };
                const int oin[1] = { 0 };
                ggml_tensor * o;
                ane_proj(&cur, 1, ow, oin, 1, &o);
                cur = o;
            }
            cur = convolve(cur, layer.attn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa, false,
                    block_start ? nullptr : inpSA);
        }
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(inpSA);
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // Tier 2A: on the final layer during prompt prefill, only the last n_conv tokens are needed
    // to compute exact logits for token N-1 and exact ffn_post_conv recurrent state (100% lossless).
    const bool needs_final_embd = cparams.embeddings ||
            ((size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer]);
    const auto & ffn_folded = static_cast<const llama_model_inkling2 &>(model).conv_folded;
    const bool trim_last_moe = !messages && il == static_cast<const llama_model_inkling2 &>(model).n_layer_phys() - 1 &&
            n_tokens >= 32 && ubatch.n_seqs == 1 && cparams.n_rs_seq == 0 &&
            ubatch.output != nullptr && n_outputs == 0 &&
            !needs_final_embd && ffn_folded.count(layer.ffn_post_conv) &&
            !getenv("LLAMA_PREFILL_TRIM_DISABLE") && !getenv("LLAMA_CONV_SPLIT_DISABLE") && !getenv("LLAMA_MIX_UNFUSED");

    // Tier 3 (opt-in): LLAMA_INKLING_TURBO=1|2|3 drops weakest experts in late layers (default 0 = lossless)
    // Uses even top_k (6 or 4) so Metal's fused topk_moe kernel stays active.
    static const int turbo_mode = getenv("LLAMA_INKLING_TURBO") ? atoi(getenv("LLAMA_INKLING_TURBO")) : 0;
    int32_t n_exp_used = hparams.n_expert_used(il);
    if (turbo_mode > 0 && n_exp_used >= 8) {
        // inkling2_loop layer indices: prelude 0..5, pass0 6..17, pass1 24..35, pass2 36..47, postlude 18..23
        const bool is_pass1 = il >= 24 && il < 36;
        const bool is_late  = il >= 36 || (il >= 18 && il < 24);
        if (turbo_mode == 1 && is_late) {
            n_exp_used = 6;
        } else if (turbo_mode == 2 && (is_late || is_pass1)) {
            n_exp_used = 6;
        } else if (turbo_mode >= 3) {
            if (is_late)       n_exp_used = 4;
            else if (is_pass1) n_exp_used = 6;
        }
    }

    if (trim_last_moe) {
        const int64_t n_conv = hparams.n_shortconv_l_cache;
        const int64_t n_tail = n_conv; // exact 4-tap conv at N-1 and exact 3-token state store
        const int64_t off_t  = n_tokens - n_tail;

        // slice earlier block outputs and cur to the last n_tail tokens
        ggml_tensor * cur_tail = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, n_embd, n_tail, cur->nb[1], off_t * cur->nb[1]));
        ggml_tensor * states_tail = nullptr;
        if (!blocks.empty()) {
            ggml_tensor * full_stack = mix_stack(blocks); // [n_embd, n_blocks, n_tokens]
            states_tail = ggml_view_3d(ctx0, full_stack, n_embd, full_stack->ne[1], n_tail,
                    full_stack->nb[1], full_stack->nb[2], off_t * full_stack->nb[2]);
        }
        ggml_tensor * ffn_in_tail = ggml_reshape_2d(ctx0,
                ggml_depth_mix_norm(ctx0, cur_tail, ggml_reshape_2d(ctx0, layer.ffn_res_query, n_embd, 1),
                        states_tail, 1e-6f, layer.ffn_norm, hparams.f_norm_rms_eps),
                n_embd, n_tail);

        const auto & rmap = static_cast<const llama_model_inkling2 &>(model).router_f16;
        ggml_tensor * router_w = rmap.count(layer.ffn_gate_inp) ? rmap.at(layer.ffn_gate_inp) : layer.ffn_gate_inp;
        ggml_tensor * moe_out = build_moe_ffn(ffn_in_tail,
                router_w,
                nullptr,
                nullptr,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                hparams.n_expert,
                n_exp_used,
                LLM_FFN_SITU, true,
                hparams.expert_weights_scale,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
                il,
                nullptr,
                layer.ffn_gate_up_exps,
                nullptr,
                nullptr,
                1e-5f,
                nullptr);

        const int64_t offset = 2*n_embd_k_gqa + n_embd;
        ggml_tensor * past2 = ggml_view_2d(ctx0, history, n_conv - 1, n_embd, history->nb[1], offset*history->nb[1]);
        const size_t row_size = state->nb[1];
        ggml_tensor * cell = ggml_view_2d(ctx0, state, (n_conv - 1)*n_embd, 1, row_size,
                recr->mctx->get_head()*row_size + offset*(n_conv - 1)*ggml_element_size(state));
        cur = ggml_ssm_conv_split_to(ctx0, past2, moe_out, ffn_folded.at(layer.ffn_post_conv), nullptr, cur_tail, cell, 1.0f);
        ggml_build_forward_expand(gf, cur);
        cb(cur, "l_out", il);
        return cur;
    }

    // MoE
    if (messages) {
        cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);
        cur = control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN, layer.ffn_norm, hparams.f_norm_rms_eps);
    } else {
        cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query, layer.ffn_norm, hparams.f_norm_rms_eps), n_embd, n_tokens);
    }

    const bool fuse_moe_conv = n_tokens == 1 && ubatch.n_seqs == 1 &&
            ffn_folded.count(layer.ffn_post_conv) && !getenv("LLAMA_CONV_STEP_DISABLE");
    ggml_tensor * moe_w = nullptr;

    const auto & rmap = static_cast<const llama_model_inkling2 &>(model).router_f16;
    ggml_tensor * router_w = rmap.count(layer.ffn_gate_inp) ? rmap.at(layer.ffn_gate_inp) : layer.ffn_gate_inp;

    cur = build_moe_ffn(cur,
            router_w,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            n_exp_used,
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps,
            nullptr,
            nullptr,
            1e-5f,
            fuse_moe_conv ? &moe_w : nullptr);

    cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd, false, ffn_inp, moe_w);
    cb(cur, "l_out", il);

    return cur;
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    if (cur->ne[1] < n_tokens) {
        // trimmed final-layer prefill tail: cur has only the last n_tail tokens
        const int64_t n_tail = cur->ne[1];
        const int64_t off_t  = n_tokens - n_tail;
        ggml_tensor * states_tail = nullptr;
        if (!blocks.empty()) {
            ggml_tensor * full_stack = mix_stack(blocks);
            states_tail = ggml_view_3d(ctx0, full_stack, n_embd, full_stack->ne[1], n_tail,
                    full_stack->nb[1], full_stack->nb[2], off_t * full_stack->nb[2]);
        }
        cur = ggml_reshape_2d(ctx0,
                ggml_depth_mix_norm(ctx0, cur, ggml_reshape_2d(ctx0, model.output_res_query, n_embd, 1),
                        states_tail, 1e-6f, model.output_norm, hparams.f_norm_rms_eps),
                n_embd, n_tail);
        if (n_outputs == 1) {
            cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, n_embd, 1, cur->nb[1], (n_tail - 1) * cur->nb[1]));
        } else if (inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }
    } else {
        cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query, model.output_norm, hparams.f_norm_rms_eps), n_embd, n_tokens);
        res->t_layer_inp[n_layer] = cur;

        if (inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    const auto & m_ink = static_cast<const llama_model_inkling2 &>(model);
    const bool use_screen = m_ink.lm_head_sign && cur->ne[1] >= 1 && cur->ne[1] <= 8 &&
            !cparams.embeddings && (!loras || loras->empty()) &&
            (cparams.lm_head_argmax_only || getenv("LLAMA_LM_HEAD_SCREEN_FORCE")) &&
            !getenv("LLAMA_LM_HEAD_SCREEN_DISABLE");
    if (use_screen) {
        cur = ggml_lm_head_screen(ctx0, model.output, cur, m_ink.lm_head_sign, hparams.n_vocab_unpadded);
    } else {
        cur = build_lora_mm(model.output, cur);
    }

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;

        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    // drop the padded vocabulary (already unpadded when use_screen is true)
    if (!use_screen) {
        cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_inkling2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inputs();
    prebuild_histories();

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}
