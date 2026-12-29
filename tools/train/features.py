"""w2v-BERT's log-mel features on the GPU, equal to SeamlessM4TFeatureExtractor's, and loading the model."""
import numpy as np, torch
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertForCTC
from transformers.models.wav2vec2_bert import modeling_wav2vec2_bert


def _position_scores(module, query, key):
    """The same as Transformers' version, which builds an embedding for every pair of frames. Offsets are clipped, so
    there are only 73 to score."""
    at = torch.arange(query.shape[2], device=query.device)
    offsets = (at[None] - at[:, None]).clamp(-module.left_max_position_embeddings, module.right_max_position_embeddings) + module.left_max_position_embeddings
    scores = query @ module.distance_embedding.weight.to(query.dtype).T * module.scaling
    return query, scores.gather(3, offsets.expand(*query.shape[:2], -1, -1))


modeling_wav2vec2_bert._apply_relative_key_position_encoding = _position_scores


def load(path: str) -> Wav2Vec2BertForCTC:
    return Wav2Vec2BertForCTC.from_pretrained(path, dtype=torch.float32).cuda()


class Features:
    def __init__(self):
        reference = SeamlessM4TFeatureExtractor(feature_size=80, num_mel_bins=80, sampling_rate=16000, stride=2)
        self.mel = torch.tensor(np.asarray(reference.mel_filters), dtype=torch.float32).cuda()
        self.window = torch.tensor(np.asarray(reference.window), dtype=torch.float32).cuda()

    def one(self, sound: torch.Tensor) -> torch.Tensor:
        frames = (sound.float() * 32768).unfold(0, 400, 160)
        frames = frames - frames.mean(1, keepdim=True)
        frames = torch.cat([frames[:, :1] * (1 - 0.97), frames[:, 1:] - 0.97 * frames[:, :-1]], 1) * self.window
        power = torch.fft.rfft(frames, 512).abs().square()
        mel = (power @ self.mel).clamp(min=1.192092955078125e-07).log()
        mel = (mel - mel.mean(0)) / (mel.var(0, unbiased=True) + 1e-7).sqrt()
        return mel[: len(mel) // 2 * 2].reshape(-1, 160)

    def __call__(self, sounds: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [self.one(s) for s in sounds]
        mask = torch.zeros(len(rows), max(map(len, rows)), dtype=torch.long, device="cuda")
        for m, r in zip(mask, rows):
            m[: len(r)] = 1
        return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True), mask
