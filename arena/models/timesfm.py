from functools import cache

import numpy as np

NAME, KIND = "TimesFM 2.5", "pretrained AI"
ABOUT = "Google's open forecasting model (231M parameters). It has never been trained on this market here: it only reads the last 8 weeks."
REVISION = "5a9806b9b291fad9233b5249d88263f1846304d3"


@cache
def _model():
    from transformers import TimesFm2_5ModelForPrediction

    return TimesFm2_5ModelForPrediction.from_pretrained("google/timesfm-2.5-200m-transformers", revision=REVISION).eval()


def forecast(history, slots):
    import torch

    context = torch.tensor(history.to_numpy(dtype=np.float32)[-56 * 96 :])
    with torch.no_grad():
        out = _model()(past_values=[context], forecast_context_len=len(context))
    return out.mean_predictions[0, : len(slots)].float().numpy()
