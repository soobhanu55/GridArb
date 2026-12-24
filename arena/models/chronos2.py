from functools import cache

import numpy as np

NAME, KIND = "Chronos-2", "pretrained AI"
ABOUT = "Amazon's open forecasting model (120M parameters). It has never been trained on this market here: it only reads the last 8 weeks."
REVISION = "915ec4364a8c2ad819c5cbfaf17fb092943969b0"


@cache
def _pipeline():
    from chronos import Chronos2Pipeline

    return Chronos2Pipeline.from_pretrained("amazon/chronos-2", revision=REVISION, device_map="cpu")


def forecast(history, slots):
    context = history.to_numpy(dtype=np.float32)[-56 * 96 :]
    q, _ = _pipeline().predict_quantiles([context], prediction_length=len(slots), quantile_levels=[0.5])
    return np.asarray(q[0]).reshape(-1)[: len(slots)]
