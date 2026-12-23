"""Tiny random models that reproduce the cache geometry of real ones."""
import torch

GEMMA4_LAYER_CADENCE = ["sliding_attention"] * 5 + ["full_attention"]


def tiny_gemma4(layers=12, sliding=8, vocab=512, kv_shared_layers=0):
    """Mixed sliding/global layers and MQA globals with their own head_dim.

    `kv_shared_layers` trailing layers reuse earlier layers' key/values, as in E2B/E4B.
    """
    from transformers import AutoModelForCausalLM
    from transformers.models.gemma4_unified import Gemma4UnifiedTextConfig
    cfg = Gemma4UnifiedTextConfig(
        vocab_size=vocab, hidden_size=128, intermediate_size=256,
        num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, global_head_dim=64, num_global_key_value_heads=1,
        attention_k_eq_v=True, sliding_window=sliding,
        layer_types=(GEMMA4_LAYER_CADENCE * layers)[:layers],
        num_kv_shared_layers=kv_shared_layers,
        max_position_embeddings=512, final_logit_softcapping=30.0,
        tie_word_embeddings=True)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").eval()


def tiny_qwen3_5(layers=8, vocab=512):
    """Hybrid model: three linear-attention layers for each full-attention one."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    cfg = Qwen3_5TextConfig(
        vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=4, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * (layers // 4))
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(cfg).eval()


def tiny_paligemma(vision_layers=8, text_layers=4):
    """Multimodal model whose vision tower is deeper than its text decoder."""
    from transformers import (GemmaConfig, PaliGemmaConfig, PaliGemmaForConditionalGeneration,
                              SiglipVisionConfig)
    vision = SiglipVisionConfig(hidden_size=32, intermediate_size=32, num_attention_heads=2,
                                num_hidden_layers=vision_layers, image_size=28, patch_size=14)
    text = GemmaConfig(vocab_size=128, hidden_size=32, intermediate_size=32, head_dim=16,
                       num_hidden_layers=text_layers, num_attention_heads=2, num_key_value_heads=1)
    return PaliGemmaForConditionalGeneration(PaliGemmaConfig(
        vision_config=vision.to_dict(), text_config=text.to_dict(), projection_dim=32))


def random_ids(seed, length=12, batch=1):
    return torch.randint(10, 500, (batch, length), generator=torch.Generator().manual_seed(seed))
