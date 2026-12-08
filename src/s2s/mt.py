import torch
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

_model = None
_tok = None


def _load(model_name="facebook/m2m100_418M"):
    global _model, _tok
    if _model is None:
        _tok = M2M100Tokenizer.from_pretrained(model_name)
        _model = M2M100ForConditionalGeneration.from_pretrained(model_name)
        _model.eval()
    return _model, _tok


def translate(texts, src_lang="hi", tgt_lang="en", model_name="facebook/m2m100_418M"):
    """Texts ki list ko tgt_lang mein badalta hai. Khali text khali hi rehta hai.

    Placeholder: M2M-100 ko Khasi/Garo nahi aati, isliye skeleton mein
    nazdeeki language (src_lang) use hoti hai. Fine-tuning ke baad badlega.
    """
    model, tok = _load(model_name)
    tok.src_lang = src_lang
    results = [""] * len(texts)
    idx = [i for i, t in enumerate(texts) if t.strip()]
    if not idx:
        return results
    batch = tok([texts[i] for i in idx], return_tensors="pt", padding=True)
    with torch.no_grad():
        out = model.generate(
            **batch,
            forced_bos_token_id=tok.get_lang_id(tgt_lang),
            max_new_tokens=128,
            num_beams=4,
        )
    decoded = tok.batch_decode(out, skip_special_tokens=True)
    for i, d in zip(idx, decoded):
        results[i] = d.strip()
    return results
