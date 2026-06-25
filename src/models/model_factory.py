from __future__ import annotations

from .photon_cnn_lstm import PhotonCNNLSTM


def build_model(config: dict):
    model_cfg = config["model"]
    model_type = model_cfg.get("type", "photon_cnn_lstm")
    if model_type != "photon_cnn_lstm":
        raise ValueError(f"Unsupported model type: {model_type}")
    return PhotonCNNLSTM(
        input_dim=model_cfg.get("input_dim", 3),
        cnn_channels=model_cfg.get("cnn_channels", [64, 128, 128]),
        cnn_kernel_sizes=model_cfg.get("cnn_kernel_sizes", [7, 5, 3]),
        use_batch_norm=model_cfg.get("use_batch_norm", True),
        pool_every=model_cfg.get("pool_every", [False, False, False]),
        lstm_hidden_size=model_cfg.get("lstm_hidden_size", 128),
        lstm_num_layers=model_cfg.get("lstm_num_layers", 2),
        lstm_dropout=model_cfg.get("lstm_dropout", 0.1),
        bidirectional=model_cfg.get("bidirectional", True),
        fc_hidden_size=model_cfg.get("fc_hidden_size", 64),
        dropout=model_cfg.get("dropout", 0.1),
    )
