"""Inference-only T2M vector quantization and MG captioning."""

import hashlib

import numpy as np

VQ_DIGEST = "501d9806992c9e8f0e1fcb798166d6bbb6a5121c815dc97f16684e60401d5178"


def encoder(path, device):
    import torch

    state = torch.load(path, weights_only=True, map_location="cpu")["net"]
    keys = sorted(
        k
        for k in state
        if k.startswith("vqvae.encoder.") or k == "vqvae.quantizer.codebook"
    )
    h = hashlib.sha256()
    for k in keys:
        h.update(state[k].numpy().tobytes())
    if h.hexdigest() != VQ_DIGEST:
        raise ValueError(f"incompatible MG encoder/codebook: {h.hexdigest()}")
    return {k: state[k].to(device) for k in keys}


def encode(x, state):
    import torch
    import torch.nn.functional as F

    def conv(y, key, stride=1, dilation=1):
        k = "vqvae.encoder.model." + key
        w = state[k + ".weight"]
        return F.conv1d(
            y,
            w,
            state[k + ".bias"],
            stride=stride,
            padding=dilation * ((w.shape[2] - 1) // 2),
            dilation=dilation,
        )

    y = conv(x.T.unsqueeze(0), "0").relu()
    for stage in ("2", "3"):
        y = conv(y, stage + ".0", stride=2)
        for block, d in enumerate((9, 3, 1)):
            key = f"{stage}.1.model.{block}."
            hidden = conv(y.relu(), key + "conv1", dilation=d)
            y = y + conv(hidden.relu(), key + "conv2")
    z = conv(y, "4")[0].T.contiguous()
    table = state["vqvae.quantizer.codebook"]
    distance = (
        z.square().sum(1, keepdim=True) - 2 * (z @ table.T) + table.square().sum(1)
    )
    return torch.argmin(distance, dim=1).tolist()


def prompt(tokens, detailed):
    task = "Generate the motion script" if detailed else "Generate text"
    codes = "".join(f"<{i}>" for i in tokens)
    return f"{task}: <Motion Tokens>{codes}</Motion Tokens>"


def clean(text, detailed):
    if detailed:
        text = (
            text.partition("### Motion Script ###")[2]
            if "### Motion Script ###" in text
            else text
        )
        text = "\n".join(s.strip() for s in text.split("<SEP>") if s.strip())
    text = text.strip().strip('"').strip()
    if not text:
        raise ValueError("model produced an empty caption")
    return text


def segments(features):
    # Balance long inputs to avoid a very short last window.
    n = len(features)
    count = (n + 195) // 196
    for i in range(count):
        start, end = i * n // count, (i + 1) * n // count
        x = features[start:end]
        yield start, end, np.pad(x, ((0, (-len(x)) % 4), (0, 0)), mode="edge")


class Captioner:
    def __init__(self, directory, detailed=False, device="auto", tokens_only=False):
        import torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.device, self.detailed, self.tokens_only = device, detailed, tokens_only
        self.state = encoder(directory / "pretrained_vqvae/t2m.pth", device)
        self.mean, self.std = [
            np.load(directory / f"{k}.npy", allow_pickle=False) for k in ("mean", "std")
        ]
        if any(
            a.shape != (263,) or not np.isfinite(a).all() for a in (self.mean, self.std)
        ) or np.any(self.std <= 0):
            raise ValueError("invalid normalization statistics")
        if not tokens_only:
            from transformers import T5ForConditionalGeneration, T5Tokenizer

            folder = directory / ("m2dt" if detailed else "m2t")
            self.tokenizer = T5Tokenizer.from_pretrained(
                str(folder), local_files_only=True, legacy=True
            )
            self.model = (
                T5ForConditionalGeneration.from_pretrained(
                    str(folder), local_files_only=True, weights_only=True
                )
                .to(device)
                .eval()
            )

    def run(self, features):
        import torch

        results = []
        with torch.inference_mode():
            for start, end, x in segments(features):
                norm = torch.as_tensor(
                    (x - self.mean) / self.std, dtype=torch.float32, device=self.device
                )
                codes = encode(norm, self.state)
                row = {"start": start / 20, "end": end / 20, "tokens": codes}
                if not self.tokens_only:
                    inputs = self.tokenizer(
                        prompt(codes, self.detailed), return_tensors="pt"
                    )
                    out = self.model.generate(
                        **inputs.to(self.device),
                        max_length=1536 if self.detailed else 40,
                        do_sample=False,
                        num_beams=1,
                    )
                    raw = self.tokenizer.decode(out[0], skip_special_tokens=True)
                    row["text"] = clean(raw, self.detailed)
                    row["truncated"] = out[0, -1].item() != self.tokenizer.eos_token_id
                results.append(row)
        return results
