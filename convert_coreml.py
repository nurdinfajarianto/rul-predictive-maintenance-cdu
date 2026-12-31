#!/usr/bin/env python3
"""
Keras CNN-GRU -> PyTorch (weights copied) -> Core ML (.mlpackage).

Keras 3 models cannot be converted by coremltools directly, so an equivalent PyTorch model
is built, the weights are copied (GRU gate order z,r,h -> r,z,n; Conv1D 'same' padding for an
even kernel pads on the right, as TensorFlow does), and the result is checked against Keras on
the parity vectors and on random windows BEFORE converting.

Core ML itself cannot run on Linux. Run the parity test in the Swift test target on a Mac.

Usage:  python convert_coreml.py --artifacts artifacts
"""
import argparse, json, os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
import torch, torch.nn as nn, torch.nn.functional as F


class UnrolledGRU(nn.Module):
    """GRU written with plain ops (unrolled over the 5 time steps) so that export/conversion works.
    Same maths and parameter layout as torch.nn.GRU (gate order r, z, n; reset applied after)."""
    def __init__(self, n_in, u):
        super().__init__()
        self.u = u
        self.weight_ih_l0 = nn.Parameter(torch.zeros(3 * u, n_in))
        self.weight_hh_l0 = nn.Parameter(torch.zeros(3 * u, u))
        self.bias_ih_l0 = nn.Parameter(torch.zeros(3 * u))
        self.bias_hh_l0 = nn.Parameter(torch.zeros(3 * u))

    def forward(self, x):                        # (B, T, in)
        u = self.u
        h = torch.zeros(x.shape[0], u, dtype=x.dtype)
        outs = []
        for t in range(x.shape[1]):
            gi = F.linear(x[:, t, :], self.weight_ih_l0, self.bias_ih_l0)
            gh = F.linear(h, self.weight_hh_l0, self.bias_hh_l0)
            r = torch.sigmoid(gi[:, :u] + gh[:, :u])
            z = torch.sigmoid(gi[:, u:2 * u] + gh[:, u:2 * u])
            n = torch.tanh(gi[:, 2 * u:] + r * gh[:, 2 * u:])
            h = (1 - z) * n + z * h
            outs.append(h)
        return torch.stack(outs, dim=1), h


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(11, 64, 3); self.b1 = nn.BatchNorm1d(64, eps=1e-3)
        self.c2 = nn.Conv1d(64, 32, 2); self.b2 = nn.BatchNorm1d(32, eps=1e-3)
        self.g1 = UnrolledGRU(32, 64); self.g2 = UnrolledGRU(64, 32)
        self.b3 = nn.BatchNorm1d(32, eps=1e-3)
        self.d1 = nn.Linear(32, 64); self.d2 = nn.Linear(64, 32); self.d3 = nn.Linear(32, 1)

    def forward(self, x):                       # x: (B, 5, 11)
        h = x.transpose(1, 2)                   # (B, 11, 5)
        h = self.b1(F.relu(self.c1(F.pad(h, (1, 1)))))
        h = self.b2(F.relu(self.c2(F.pad(h, (0, 1)))))
        h = h.transpose(1, 2)                   # (B, 5, 32)
        h, _ = self.g1(h)
        h, _ = self.g2(h)
        h = self.b3(h[:, -1, :])
        h = F.relu(self.d1(h)); h = F.relu(self.d2(h))
        return self.d3(h)


def gru_w(layer, u):
    k, rk, b = [w.numpy() for w in layer.weights]       # (in,3u) (u,3u) (2,3u)
    def reorder(a, axis):                                # z,r,h -> r,z,n
        z, r, n = np.split(a, 3, axis=axis); return np.concatenate([r, z, n], axis=axis)
    return (torch.tensor(reorder(k, 1).T.copy()), torch.tensor(reorder(rk, 1).T.copy()),
            torch.tensor(reorder(b[0], 0)), torch.tensor(reorder(b[1], 0)))


def load_weights(net, km):
    L = {l.name: l for l in km.layers}
    convs = [l for l in km.layers if isinstance(l, tf.keras.layers.Conv1D)]
    bns = [l for l in km.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    grus = [l for l in km.layers if isinstance(l, tf.keras.layers.GRU)]
    dens = [l for l in km.layers if isinstance(l, tf.keras.layers.Dense)]
    assert len(convs) == 2 and len(bns) == 3 and len(grus) == 2 and len(dens) == 3
    with torch.no_grad():
        for tl, kl in zip((net.c1, net.c2), convs):
            k, b = [w.numpy() for w in kl.weights]
            tl.weight.copy_(torch.tensor(k.transpose(2, 1, 0).copy())); tl.bias.copy_(torch.tensor(b))
        for tl, kl in zip((net.b1, net.b2, net.b3), bns):
            g, be, mu, var = [w.numpy() for w in kl.weights]
            tl.weight.copy_(torch.tensor(g)); tl.bias.copy_(torch.tensor(be))
            tl.running_mean.copy_(torch.tensor(mu)); tl.running_var.copy_(torch.tensor(var))
        for tl, kl, u in zip((net.g1, net.g2), grus, (64, 32)):
            wi, wh, bi, bh = gru_w(kl, u)
            tl.weight_ih_l0.copy_(wi); tl.weight_hh_l0.copy_(wh)
            tl.bias_ih_l0.copy_(bi); tl.bias_hh_l0.copy_(bh)
        for tl, kl in zip((net.d1, net.d2, net.d3), dens):
            k, b = [w.numpy() for w in kl.weights]
            tl.weight.copy_(torch.tensor(k.T.copy())); tl.bias.copy_(torch.tensor(b))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--artifacts", default="artifacts")
    a = ap.parse_args()
    km = tf.keras.models.load_model(os.path.join(a.artifacts, "cdu_cnn_gru.keras"))
    net = Net().eval(); load_weights(net, km)

    vec = json.load(open(os.path.join(a.artifacts, "parity_vectors.json")))
    X = np.array([v["window"] for v in vec], dtype=np.float32)
    rng = np.random.RandomState(0)
    Xr = np.concatenate([X, rng.rand(200, 5, 11).astype(np.float32)])
    pk = km.predict(Xr, verbose=0).ravel()
    pt = net(torch.tensor(Xr)).detach().numpy().ravel()
    err = float(np.max(np.abs(pk - pt)))
    print(f"max |Keras - PyTorch| over {len(Xr)} windows (scaled units): {err:.2e}")
    assert err < 1e-4, "PyTorch copy does not match Keras"

    import coremltools as ct
    traced = torch.export.export(net, (torch.tensor(X[:1]),)).run_decompositions({})
    ml = ct.convert(traced, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17,
                    inputs=[ct.TensorType(name="window", shape=(1, 5, 11), dtype=np.float32)],
                    outputs=[ct.TensorType(name="rul_scaled", dtype=np.float32)])
    ml.short_description = "CDU RUL CNN-GRU v2 (windows of 5 consecutive days, 11 min-max features)"
    out = os.path.join(a.artifacts, "CDUCnnGru.mlpackage"); ml.save(out)
    json.dump({"max_abs_diff_keras_vs_torch": err, "n_windows": int(len(Xr))},
              open(os.path.join(a.artifacts, "conversion_check.json"), "w"), indent=2)
    print("saved", out)
