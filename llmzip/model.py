"""A local language model, used for one thing: predicting the next token."""

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B"


class LanguageModel:
    """Qwen as a next-token predictor.

    Decompression only works if the decoder sees exactly the probabilities the
    encoder saw, down to the last bit. So there is a single code path for
    both: tokens are fed one at a time, on the CPU, in float32.
    """

    def __init__(self, name: str = DEFAULT_MODEL, max_context: int = 2048):
        self.name = name
        self.max_context = max_context
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.tokenizer.backend_tokenizer.normalizer = None  # keep text byte-exact
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        self.model.eval()
        # Qwen has no begin-of-text token. <|endoftext|> separates documents in
        # its training data, so it serves as both our start and our stop.
        self.end_of_text: int = self.tokenizer.eos_token_id
        self.reset()

    def reset(self) -> None:
        """Forget everything fed so far."""
        self._memory, self._seen = None, 0

    @torch.inference_mode()
    def predict_next(self, token: int) -> np.ndarray:
        """Feed one token; return P(next token | all tokens fed since reset)."""
        if self._seen == self.max_context:
            self.reset()  # context is full: start over from this token
        out = self.model(torch.tensor([[token]]), cache=self._memory, use_cache=True)
        self._memory, self._seen = out.cache, self._seen + 1
        return torch.softmax(out.logits[0, -1].double(), dim=-1).numpy()

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens, clean_up_tokenization_spaces=False)

    def split(self, text: str) -> list[str]:
        """Cut `text` into one piece per token, such that the pieces join back."""
        spans = self.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )["offset_mapping"]
        ends = [end for _, end in spans]
        if ends:
            ends[-1] = len(text)
        # A character spread over several tokens is credited to the first one.
        return [text[start:end] for start, end in zip([0, *ends], ends)]
