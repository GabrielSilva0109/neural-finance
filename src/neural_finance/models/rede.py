"""Fase 2: redes em PyTorch para ordenar os ativos da carteira.

Mesma tarefa do LightGBM da carteira (`scripts/cripto/carteira.py`): prever o percentil do
retorno futuro (menos o funding) de cada ativo entre os elegíveis da hora, a partir dos
percentis das features. Entram no mesmo walk-forward, com o mesmo custo e o mesmo critério.

Dois tamanhos de entrada, para saber o que a sequência acrescenta:
- `mlp`: só o último passo (as mesmas 14 features do LightGBM).
- `cnn`: os últimos `seq_len` passos de 8 h, com uma convolução 1D no tempo.

Tudo em CPU e com semente fixa: o conjunto é pequeno (dezenas de milhares de amostras) e o
resultado precisa ser reproduzível.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KINDS = ("mlp", "cnn")


def build_sequences(
    ranks: np.ndarray, r_idx: np.ndarray, s_idx: np.ndarray, seq_len: int
) -> np.ndarray:
    """Janelas de `seq_len` passos terminando em cada (linha, ativo).

    `ranks`: (linhas, ativos, features), percentis em [0, 1] ou NaN. A janela de (r, s) usa
    só as linhas r-seq_len+1 .. r, ou seja, nada depois da decisão (regra 1). Percentil
    ausente (ativo fora do universo naquele passo, ou antes do começo) vira 0 e o canal extra
    de validade fica 0. Saída: (n, seq_len, features + 1), percentis centrados em 0.
    """
    n_r = ranks.shape[0]
    steps = r_idx[:, None] - np.arange(seq_len - 1, -1, -1)[None, :]  # (n, seq_len)
    inside = steps >= 0
    window = ranks[np.clip(steps, 0, n_r - 1), s_idx[:, None]]  # (n, seq_len, features)
    valid = inside[..., None] & np.isfinite(window)
    centered = np.where(valid, window - 0.5, 0.0)
    return np.concatenate([centered, valid.any(-1, keepdims=True)], axis=-1).astype(np.float32)


@dataclass(frozen=True)
class RedeParams:
    kind: str = "mlp"
    hidden: int = 32
    dropout: float = 0.2
    lr: float = 2e-3
    weight_decay: float = 1e-3
    batch: int = 512
    max_epochs: int = 40
    patience: int = 5
    val_frac: float = 0.15
    seeds: int = 3


def _module(p: RedeParams, n_feat: int, seq_len: int):
    import torch
    from torch import nn

    class Mlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_feat, p.hidden), nn.GELU(), nn.Dropout(p.dropout),
                nn.Linear(p.hidden, p.hidden // 2), nn.GELU(), nn.Linear(p.hidden // 2, 1),
            )  # fmt: skip

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x[:, -1]).squeeze(-1)

    class Cnn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(n_feat, p.hidden, kernel_size=3, padding=1), nn.GELU(),
                nn.Conv1d(p.hidden, p.hidden, kernel_size=3, padding=1), nn.GELU(),
            )  # fmt: skip
            self.head = nn.Sequential(
                nn.Dropout(p.dropout), nn.Linear(2 * p.hidden, p.hidden // 2), nn.GELU(),
                nn.Linear(p.hidden // 2, 1),
            )  # fmt: skip

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv(x.transpose(1, 2))  # (n, hidden, seq_len)
            # o último passo (o mais recente) e a média da janela
            return self.head(torch.cat([h[..., -1], h.mean(-1)], dim=1)).squeeze(-1)

    return {"mlp": Mlp, "cnn": Cnn}[p.kind]()


class Rede:
    """Regressão do percentil do alvo; média de `seeds` redes treinadas com sementes diferentes."""

    def __init__(self, params: RedeParams | None = None) -> None:
        self.p = params or RedeParams()
        if self.p.kind not in KINDS:
            raise ValueError(f"kind deve ser um de {KINDS}")
        self.models: list = []
        self.trace: list[dict] = []  # por semente: épocas, melhor época e erro de validação

    def fit(self, x: np.ndarray, y: np.ndarray, ts: np.ndarray, exit_ts: np.ndarray) -> Rede:
        """`x`: (n, seq_len, canais). `ts` e `exit_ts`: instante da amostra e da saída dela.

        A validação (parada antecipada) são as últimas `val_frac` horas do treino, com purga:
        sai do treino quem tem saída depois do início da validação.
        """
        import torch

        cut = np.quantile(ts.astype("int64"), 1 - self.p.val_frac)
        is_val = ts.astype("int64") >= cut
        is_train = ~is_val & (exit_ts.astype("int64") <= cut)
        if is_train.sum() < 100 or is_val.sum() < 50:
            raise ValueError("amostras insuficientes para treinar e validar")
        xt, yt = torch.from_numpy(x[is_train]), torch.from_numpy(y[is_train].astype(np.float32))
        xv, yv = torch.from_numpy(x[is_val]), torch.from_numpy(y[is_val].astype(np.float32))
        self.models, self.trace = [], []
        const = float(torch.mean(yv**2))  # erro de quem prevê sempre 0 (o percentil do meio)
        for seed in range(self.p.seeds):
            torch.manual_seed(seed)
            net = _module(self.p, x.shape[-1], x.shape[1])
            opt = torch.optim.AdamW(net.parameters(), self.p.lr, weight_decay=self.p.weight_decay)
            gen = torch.Generator().manual_seed(seed)
            best, best_state, bad, best_epoch, epoch = np.inf, None, 0, 0, 0
            for epoch in range(1, self.p.max_epochs + 1):
                net.train()
                order = torch.randperm(len(xt), generator=gen)
                for i in range(0, len(order), self.p.batch):
                    b = order[i : i + self.p.batch]
                    opt.zero_grad()
                    loss = torch.nn.functional.mse_loss(net(xt[b]), yt[b])
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    val = float(torch.nn.functional.mse_loss(net(xv), yv))
                if val < best - 1e-6:
                    best, bad, best_epoch = val, 0, epoch
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.p.patience:
                        break
            net.load_state_dict(best_state)
            net.eval()
            self.models.append(net)
            self.trace.append({"seed": seed, "epochs": epoch, "best_epoch": best_epoch,
                               "val": best, "const": const})  # fmt: skip
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            xt = torch.from_numpy(x)
            return np.mean([m(xt).numpy() for m in self.models], axis=0)
