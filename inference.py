import sys
import inspect
import torch
import torch.nn.functional as F
import numpy as np
import soundfile as sf

from pathlib import Path
from huggingface_hub import hf_hub_download
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from nemo.collections.asr.models import (
    EncDecHybridRNNTCTCBPEModel
)


class ArmenianNoiseRobustASR(torch.nn.Module):

    def __init__(self, device=None):
        super().__init__()

        root = Path(__file__).resolve().parent
        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available()
                else "cpu"
            )
        )

        p = pipeline(
            Tasks.acoustic_noise_suppression,
            model="iic/speech_frcrn_ans_cirm_16k",
            device="cpu"
        )

        self.frcrn = p.model.model

        checkpoint = torch.load(
            hf_hub_download(
                repo_id="Davit22419/armenian-noise-robust-asr",
                filename="frcrn_step270.pt",
            ),
            map_location="cpu",
            weights_only=False
        )

        assert checkpoint["step"] == 270

        self.frcrn.load_state_dict(checkpoint["model"])
        self.frcrn.to(self.device).eval()
        del checkpoint

        self.asr = EncDecHybridRNNTCTCBPEModel.restore_from(
            hf_hub_download(
                repo_id="nvidia/stt_hy_fastconformer_hybrid_large_pc",
                filename="stt_hy_fastconformer_hybrid_large_pc.nemo",
                revision="353b40909f02cf5b74a577294822d8c73fbb1ca1",
            ),
            map_location="cpu"
        ).eval()

        self.asr.encoder.to(self.device)
        self.asr.ctc_decoder.to(self.device)

        self.feat = self.asr.preprocessor.featurizer.cpu()
        self.feat.use_grads = True

        self.raw_forward = inspect.unwrap(
            type(self.feat).forward
        )

        self.audio_norm = (
            type(p).preprocess.__globals__["audio_norm"]
        )

        self.requires_grad_(False)
        self.eval()

    @torch.inference_mode()
    def forward(self, audio):

        length = len(audio)

        audio = self.audio_norm(
            np.asarray(audio, dtype=np.float64).copy()
        ).astype(np.float32)

        window = 16000
        stride = 12000

        if length < window:
            padding = window - length
        elif length < window + stride:
            padding = window + stride - length
        elif (length - window) % stride != 0:
            padding = (
                length
                - (length - window) // stride * stride
            )
        else:
            padding = 0

        x = torch.from_numpy(
            np.ascontiguousarray(audio)
        ).unsqueeze(0)

        x = F.pad(x, (0, padding)).to(self.device)

        y = self.frcrn(x)[4]

        length = min(length, y.shape[-1])
        y = y[:, :length]

        lengths = torch.tensor([length])

        mel, ml = self.raw_forward(
            self.feat, y.cpu(), lengths
        )

        enc, el = self.asr.encoder(
            audio_signal=mel.to(self.device),
            length=ml.to(self.device)
        )

        lp = self.asr.ctc_decoder(
            encoder_output=enc
        )

        ids = lp[0, :int(el[0].item())].argmax(-1)
        ids = ids.cpu().tolist()

        blank = lp.shape[-1] - 1
        out = []
        prev = None

        for i in ids:
            if i != prev and i != blank:
                out.append(i)
            prev = i

        return self.asr.tokenizer.ids_to_text(out)

    def transcribe(self, path):

        audio, sr = sf.read(path, dtype="float32")

        if sr != 16000:
            raise ValueError("Audio must be 16 kHz")

        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        return self(audio)


if __name__ == "__main__":
    model = ArmenianNoiseRobustASR()
    print(model.transcribe(sys.argv[1]))
