"""Shared model code: prompt rendering, answer-span labelling, and model loading.

The prompt is rendered here as explicit ChatML, not through the tokenizer's chat
template. Training and scoring then use byte-identical prefixes, and no thinking
block is ever emitted: the first token after the assistant header is the answer.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

IM_START, IM_END = "<|im_start|>", "<|im_end|>"


def render_chatml(messages: list[dict]) -> tuple[str, list[tuple[int, int]]]:
    """Returns the full text and the character span of each assistant answer, including its end marker."""
    text, spans = "", []
    for m in messages:
        text += f"{IM_START}{m['role']}\n"
        if m["role"] == "assistant":
            start = len(text)
            text += m["content"] + IM_END
            spans.append((start, len(text)))
            text += "\n"
        else:
            text += m["content"] + IM_END + "\n"
    return text, spans


def encode(tokenizer, messages: list[dict], max_len: int, context_weight: float = 0.0) -> dict | None:
    """Token ids, per-token loss weights (1 on answer tokens), and the first token index of each answer.

    Returns None if the example exceeds max_len: an over-long prompt is dropped, never truncated,
    because truncation could cut the question or the state line.
    """
    text, spans = render_chatml(messages)
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    if len(ids) > max_len:
        return None
    weights, starts = [context_weight] * len(ids), []
    for (a, b) in spans:
        first = None
        for i, (s, e) in enumerate(offsets):
            if s >= a and e <= b and e > s:
                weights[i] = 1.0
                first = i if first is None else first
        starts.append(first)
    return dict(input_ids=ids, weights=weights, answer_starts=starts)


def first_token_ids(tokenizer, candidates: list[str]) -> list[int]:
    """The token that starts each candidate answer. They must be distinct for logit scoring to be valid."""
    ids = [tokenizer(c, add_special_tokens=False)["input_ids"][0] for c in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError(f"candidate answers share a first token: {candidates}")
    return ids


class SparseHead:
    """Compute vocabulary logits only at the positions that are needed.

    With a 248K-token vocabulary and prompts of several thousand tokens, full logits cost
    gigabytes per example, yet the loss and the scorer only ever read the few positions where
    an answer starts or continues. This swaps the output layer for an identity so the model
    returns final hidden states, then applies the real output layer to selected rows.
    Call `restore()` before saving the model.
    """

    def __init__(self, model):
        self.model, self.head = model, model.get_output_embeddings()
        if self.head is None:
            raise ValueError("model has no output embedding layer to detach")
        model.set_output_embeddings(torch.nn.Identity())

    def hidden(self, input_ids, attention_mask=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits     # hidden states now

    def __call__(self, rows):
        return self.head(rows)

    def restore(self):
        self.model.set_output_embeddings(self.head)


# ---- model loading ---------------------------------------------------------------------
def train_smoke_tokenizer(texts: list[str], out_dir: Path, vocab: int = 4000):
    """A small BPE tokenizer trained on the examples themselves. Smoke mode only."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=vocab, special_tokens=["<unk>", "<pad>", IM_START, IM_END],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>",
                                   additional_special_tokens=[IM_START, IM_END])
    fast.save_pretrained(out_dir)
    return fast


def load(cfg: dict, train_texts: list[str] | None = None, checkpoint: str | None = None):
    """Returns (model, tokenizer). cfg['model']['name'] == 'smoke' builds a tiny random-weight model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = cfg["model"]
    out = Path(cfg["out_dir"])
    if m["name"] == "smoke":
        from transformers import GPT2Config, GPT2LMHeadModel
        if checkpoint:
            return GPT2LMHeadModel.from_pretrained(checkpoint), AutoTokenizer.from_pretrained(checkpoint)
        tok = train_smoke_tokenizer(train_texts, out / "tokenizer", m.get("vocab", 4000))
        conf = GPT2Config(vocab_size=len(tok), n_positions=cfg["max_len"], n_embd=m.get("dim", 192),
                          n_layer=m.get("layers", 4), n_head=m.get("heads", 4), pad_token_id=tok.pad_token_id,
                          bos_token_id=None, eos_token_id=None)
        return GPT2LMHeadModel(conf), tok
    tok = AutoTokenizer.from_pretrained(m["name"])
    for marker in (IM_START, IM_END):
        if len(tok(marker, add_special_tokens=False)["input_ids"]) != 1:
            raise ValueError(f"{marker} is not a single token in {m['name']}; the ChatML rendering here would be wrong")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(torch_dtype=getattr(torch, m.get("dtype", "bfloat16")), device_map=m.get("device_map", "auto"))
    try:
        model = AutoModelForCausalLM.from_pretrained(m["name"], **kw)
    except (ValueError, KeyError):
        # Qwen3.5 is published as an image-text-to-text model; fall back to that class and use it text-only.
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(m["name"], **kw)
    lora = cfg.get("lora")
    if checkpoint and lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, checkpoint)
    elif checkpoint:
        model = type(model).from_pretrained(checkpoint, **kw)
    elif lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora.get("dropout", 0.05),
                                                 target_modules=lora.get("target_modules", "all-linear"),
                                                 task_type="CAUSAL_LM"))
        model.print_trainable_parameters()
    return model, tok


def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict]:
    rows = []
    for line in open(path):
        rows.append(json.loads(line))
        if limit and len(rows) >= limit:
            break
    return rows
