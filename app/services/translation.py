"""Offline Hindi/English translation; original source snippets remain verbatim."""
from functools import lru_cache
from threading import RLock

MODEL_NAME = "facebook/m2m100_418M"
MODEL_REVISION = "55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636"
_lock = RLock()


@lru_cache(maxsize=1)
def load_translator():
    from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

    tokenizer = M2M100Tokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    # This pinned MIT-licensed snapshot ships a PyTorch checkpoint (no safetensors).
    # Explicit format also prevents a separate automatic conversion download.
    model = M2M100ForConditionalGeneration.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, use_safetensors=False,
    )
    return tokenizer, model.eval()


def translate_quote(text: str, source: str, target: str) -> str:
    if source == target:
        return text
    if {source, target} != {"en", "hi"}:
        raise ValueError("Only Hindi and English translation are supported")
    import torch

    with _lock, torch.inference_mode():
        tokenizer, model = load_translator()
        tokenizer.src_lang = source
        tokens = tokenizer(text, return_tensors="pt", truncation=False)
        if tokens["input_ids"].shape[-1] > model.config.max_position_embeddings:
            raise ValueError("Evidence excerpt exceeds translation model input length")
        budget = min(512, max(32, int(tokens["input_ids"].shape[-1]) * 2 + 8))
        generated = model.generate(**tokens, forced_bos_token_id=tokenizer.get_lang_id(target),
                                   max_new_tokens=budget, num_beams=3, do_sample=False)
        if int(generated[0, -1]) != model.config.eos_token_id:
            return ""
        return tokenizer.decode(generated[0], skip_special_tokens=True).strip()
