"""Tiny randomly initialised HuggingFace causal LMs for offline tests (no downloads)."""

import torch
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    GemmaConfig,
    GemmaForCausalLM,
    GPT2Config,
    GPT2LMHeadModel,
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    OPTConfig,
    OPTForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

VOCAB = 64
HIDDEN = 32
HEADS = 4
LAYERS = 4

_LLAMA_LIKE = dict(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=64,
                   num_hidden_layers=LAYERS, num_attention_heads=HEADS,
                   num_key_value_heads=2, max_position_embeddings=64)


def _builders():
    return {
        "gpt2": lambda: GPT2LMHeadModel(GPT2Config(vocab_size=VOCAB, n_embd=HIDDEN, n_layer=LAYERS,
                                                   n_head=HEADS, n_positions=64)),
        "gpt_neox": lambda: GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=VOCAB, hidden_size=HIDDEN,
                                                             num_hidden_layers=LAYERS, num_attention_heads=HEADS,
                                                             intermediate_size=64, max_position_embeddings=64)),
        "llama": lambda: LlamaForCausalLM(LlamaConfig(**_LLAMA_LIKE)),
        "qwen2": lambda: Qwen2ForCausalLM(Qwen2Config(**_LLAMA_LIKE)),
        "mistral": lambda: MistralForCausalLM(MistralConfig(**_LLAMA_LIKE)),
        "gemma": lambda: GemmaForCausalLM(GemmaConfig(**_LLAMA_LIKE, head_dim=HIDDEN // HEADS)),
        "gemma2": lambda: Gemma2ForCausalLM(Gemma2Config(**_LLAMA_LIKE, head_dim=HIDDEN // HEADS)),
        "opt": lambda: OPTForCausalLM(OPTConfig(vocab_size=VOCAB, hidden_size=HIDDEN, num_hidden_layers=LAYERS,
                                                ffn_dim=64, num_attention_heads=HEADS,
                                                max_position_embeddings=64, word_embed_proj_dim=HIDDEN)),
    }


FAMILIES = tuple(_builders().keys())


def build_tiny_model(family: str, seed: int = 0):
    torch.manual_seed(seed)
    model = _builders()[family]()
    model.eval()
    return model


def tiny_inputs(seq_len: int = 10, seed: int = 1) -> dict:
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB, (1, seq_len), generator=gen)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class CharTokenizer:
    """Character tokenizer for the tiny models (vocab 64); returns a BatchEncoding like HF tokenizers."""

    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, return_tensors=None):
        from transformers import BatchEncoding
        ids = torch.tensor([[1 + (ord(c) % 63) for c in text]])
        return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})
