# VERY heavily inspired by https://github.com/karpathy/nanochat

import os
import pickle
import sys
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# MODEL ARCHITECTURE (from nanochat.gpt)
# ============================================================================


@dataclass
class GPTConfig:
    sequence_len: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768


def norm(x):
    """Purely functional rmsnorm with no learnable params"""
    return F.rms_norm(x, (x.size(-1),))


def apply_rotary_emb(x, cos, sin):
    """Apply rotary embeddings to queries/keys"""
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    out = torch.cat([y1, y2], 3)
    return out.to(x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)

    def forward(self, x, cos_sin):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # Handle GQA: repeat k,v heads if needed
        if self.n_head != self.n_kv_head:
            k = k.repeat_interleave(self.n_head // self.n_kv_head, dim=1)
            v = v.repeat_interleave(self.n_head // self.n_kv_head, dim=1)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, cos_sin):
        x = x + self.attn(norm(x), cos_sin)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            {
                "wte": nn.Embedding(config.vocab_size, config.n_embd),
                "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
            }
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.rotary_seq_len = config.sequence_len * 10
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        if device is None:
            device = self.transformer.wte.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.to(torch.bfloat16), sin.to(torch.bfloat16)
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
        return cos, sin

    def init_rotary_embeddings(self):
        """Initialize rotary embeddings after loading to device"""
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin

    def forward(self, idx):
        B, T = idx.size()
        assert T <= self.cos.size(1), f"Sequence too long: {T} > {self.cos.size(1)}"
        cos_sin = self.cos[:, :T], self.sin[:, :T]
        x = self.transformer.wte(idx)
        x = norm(x)
        for block in self.transformer.h:
            x = block(x, cos_sin)
        x = norm(x)
        logits = self.lm_head(x)
        softcap = 15
        logits = softcap * torch.tanh(logits / softcap)
        return logits

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        """Simple autoregressive generation"""
        assert isinstance(tokens, list)
        device = self.transformer.wte.weight.device
        rng = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        for _ in range(max_tokens):
            logits = self.forward(ids)
            logits = logits[:, -1, :]
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            ids = torch.cat((ids, next_ids), dim=1)
            token = next_ids.item()
            yield token


# ============================================================================
# TOKENIZER (minimal wrapper around tiktoken)
# ============================================================================


class SimpleTokenizer:
    """Minimal tokenizer wrapper"""

    def __init__(self, enc):
        self.enc = enc
        self.bos_token_id = self.encode_special("<|bos|>")

    @lru_cache(maxsize=32)
    def encode_special(self, text):
        return self.enc.encode_single_token(text)

    def get_bos_token_id(self):
        return self.bos_token_id

    def encode(self, text):
        return self.enc.encode_ordinary(text)

    def decode(self, ids):
        return self.enc.decode(ids)


def load_tokenizer(tokenizer_path="model/tokenizer.pkl"):
    """Load the tokenizer from a pickle file"""
    if not os.path.exists(tokenizer_path):
        print(f"Error: Tokenizer not found at {tokenizer_path}")
        sys.exit(1)

    with open(tokenizer_path, "rb") as f:
        enc = pickle.load(f)

    print(f"Loaded tokenizer from {tokenizer_path}")
    return SimpleTokenizer(enc)


# ============================================================================
# MODEL LOADING
# ============================================================================


def load_model(model_path, device="cpu"):
    """Load the model from a checkpoint file"""
    print(f"Loading model from {model_path}...")

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    # Convert bfloat16 to float32 and remove torch compile prefix
    checkpoint = {
        k.removeprefix("_orig_mod."): v.float() if hasattr(v, "dtype") and v.dtype == torch.bfloat16 else v
        for k, v in checkpoint.items()
    }

    # Infer config from checkpoint shapes
    n_layer = sum(
        1
        for k in checkpoint.keys()
        if k.startswith("transformer.h.") and k.endswith(".attn.c_q.weight")
    )
    n_embd = checkpoint["transformer.wte.weight"].shape[1]
    vocab_size = checkpoint["transformer.wte.weight"].shape[0]

    # Calculate heads: nanochat uses head_dim=128
    # q/k weight shape is (n_head * head_dim, n_embd)
    head_dim = 128
    q_weight_out = checkpoint["transformer.h.0.attn.c_q.weight"].shape[0]
    k_weight_out = checkpoint["transformer.h.0.attn.c_k.weight"].shape[0]
    n_head = q_weight_out // head_dim
    n_kv_head = k_weight_out // head_dim

    config = GPTConfig(
        sequence_len=1024,
        vocab_size=vocab_size,
        n_layer=n_layer,
        n_head=n_head,
        n_kv_head=n_kv_head,
        n_embd=n_embd,
    )

    print(
        f"Model config: {n_layer} layers, {n_embd} dim, {n_head} heads, {vocab_size} vocab"
    )

    # Create and load model
    model = GPT(config)
    model.load_state_dict(checkpoint, strict=True)
    model.eval()
    model.to(device)
    model.init_rotary_embeddings()

    print(f"Model loaded successfully on {device}")
    return model


# ============================================================================
# CHAT INTERFACE
# ============================================================================


def chat(
    model_path="model/wubus-1.pt",
    tokenizer_path="model/tokenizer.pkl",
    device="cpu",
    temperature=0.6,
    top_k=50,
    max_tokens=256,
):
    """Main chat interface"""

    # Check if files exist
    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        sys.exit(1)

    if not os.path.exists(tokenizer_path):
        print(f"Error: Tokenizer file not found: {tokenizer_path}")
        sys.exit(1)

    # Load model and tokenizer
    model = load_model(model_path, device)
    tokenizer = load_tokenizer(tokenizer_path)

    # Chat special tokens
    bos = tokenizer.get_bos_token_id()
    user_start = tokenizer.encode_special("<|user_start|>")
    user_end = tokenizer.encode_special("<|user_end|>")
    assistant_start = tokenizer.encode_special("<|assistant_start|>")
    assistant_end = tokenizer.encode_special("<|assistant_end|>")

    print("\n" + "=" * 60)
    print("Wubus-1 - Chat Interface")
    print("=" * 60)
    print(f"Device: {device} | Temperature: {temperature} | Top-K: {top_k}")
    print("=" * 60)
    print("Commands: 'quit' to exit, 'clear' to reset conversation")
    print("=" * 60 + "\n")

    conversation_tokens = [bos]

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in ["quit", "exit"]:
            print("Goodbye!")
            break

        if user_input.lower() == "clear":
            conversation_tokens = [bos]
            print("Conversation cleared.\n")
            continue

        if not user_input:
            continue

        # Add user message
        conversation_tokens.append(user_start)
        conversation_tokens.extend(tokenizer.encode(user_input))
        conversation_tokens.append(user_end)
        conversation_tokens.append(assistant_start)

        # Generate response
        print("Assistant: ", end="", flush=True)
        response_tokens = []

        for token in model.generate(
            conversation_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
        ):
            response_tokens.append(token)
            if token == assistant_end:
                break
            token_text = tokenizer.decode([token])
            print(token_text, end="", flush=True)

        print()

        # Ensure end token
        if not response_tokens or response_tokens[-1] != assistant_end:
            response_tokens.append(assistant_end)

        conversation_tokens.extend(response_tokens)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Chat with the wubus-1 model")
    parser.add_argument(
        "--temperature", type=float, default=0.6, help="Sampling temperature"
    )
    parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling")
    parser.add_argument(
        "--max-tokens", type=int, default=256, help="Max tokens to generate"
    )

    args = parser.parse_args()

    chat(
        model_path="model/wubus-1.pt",
        tokenizer_path="model/tokenizer.pkl",
        device="cpu",
        temperature=args.temperature,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
    )
