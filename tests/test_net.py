import numpy as np

from gomoku_ai.net import PolicyValueNet


def _loss(net, x, p, z, l2=0.0):
    logits, value, _ = net.forward(x)
    logits = logits.astype(np.float64)
    mx = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - mx)
    sm = e / e.sum(axis=1, keepdims=True)
    ls = logits - mx - np.log(e.sum(axis=1, keepdims=True))
    lp = -np.mean(np.sum(p * ls, axis=1))
    lv = np.mean((value - z) ** 2)
    ll2 = float(sum(np.sum(w * w) for w in net.params.values()))
    return lp + lv + l2 * ll2


def test_forward_shapes():
    net = PolicyValueNet(n=15, filters=8, blocks=2)
    x = np.zeros((3, 4, 15, 15), dtype=np.float32)
    logits, value, _ = net.forward(x)
    assert logits.shape == (3, 225)
    assert value.shape == (3, 1)
    assert abs(float(value.min()) - -1.0) < 0.1 or float(value.max()) <= 1.0


def test_policy_value_softmax():
    net = PolicyValueNet(n=15, filters=8, blocks=1)
    x = np.random.default_rng(1).standard_normal((4, 15, 15)).astype(np.float32)
    probs, v = net.policy_value(x)
    assert probs.shape == (225,)
    assert abs(float(probs.sum()) - 1.0) < 1e-4
    assert -1.0 <= v <= 1.0


def _jitter_biases(net, seed: int = 123) -> None:
    """给零初始化偏置加一个小扰动，避开 ReLU 在 0 处的不可导点（数值梯度校验用）。"""
    rng = np.random.default_rng(seed)
    for k in list(net.params):
        if k.endswith("_b"):
            net.params[k] = (
                net.params[k] + rng.normal(0.0, 0.1, net.params[k].shape)
            ).astype(net.dtype)


def test_gradcheck():
    n = 5
    net = PolicyValueNet(n=n, filters=2, blocks=1, dtype=np.float64, seed=0)
    _jitter_biases(net)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 4, n, n)).astype(np.float64)
    p = rng.random((1, n * n)).astype(np.float64)
    p = p / p.sum(axis=1, keepdims=True)
    z = rng.uniform(-1, 1, (1, 1)).astype(np.float64)
    l2 = 1e-3

    _, grads, _ = net.loss_and_grads(x, p, z, l2)

    eps = 1e-5
    for key in ["conv1_w", "conv1_b", "res0_a_w", "res0_b_b", "pol_conv_w", "pol_fc_w", "val_fc1_w", "val_fc2_w"]:
        w = net.params[key]
        g = grads[key]
        flat_w = w.ravel()
        flat_g = g.ravel()
        ncheck = min(flat_w.size, 4)
        for i in range(ncheck):
            orig = flat_w[i]
            flat_w[i] = orig + eps
            lp = _loss(net, x, p, z, l2)
            flat_w[i] = orig - eps
            lm = _loss(net, x, p, z, l2)
            flat_w[i] = orig
            num = (lp - lm) / (2 * eps)
            assert abs(num - flat_g[i]) < 1e-4 * (1.0 + abs(num)), (
                f"{key}[{i}]: numeric={num:.6f} analytic={flat_g[i]:.6f}"
            )


def test_train_step_reduces_loss():
    np.random.seed(0)
    net = PolicyValueNet(n=15, filters=8, blocks=1)
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 4, 15, 15)).astype(np.float32)
    p = rng.random((4, 225)).astype(np.float32)
    p = p / p.sum(axis=1, keepdims=True)
    z = rng.uniform(-1, 1, (4, 1)).astype(np.float32)
    loss0, _ = net.train_step(x, p, z, lr=1e-3, l2=1e-4)
    # 连续几步 loss 应整体下降
    losses = [loss0]
    for _ in range(5):
        l, _ = net.train_step(x, p, z, lr=1e-3, l2=1e-4)
        losses.append(l)
    assert losses[-1] < losses[0]


def test_save_load():
    import os
    net = PolicyValueNet(n=15, filters=4, blocks=1)
    path = os.path.join(os.path.dirname(__file__), "_tmp_m.npz")
    try:
        net.save(path)
        net2 = PolicyValueNet.load(path, n=15, filters=4, blocks=1)
        for k in net.params:
            assert np.allclose(net.params[k], net2.params[k])
    finally:
        if os.path.exists(path):
            os.remove(path)


def _softmax(logits):
    z = logits.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _loss_kl(net, x, p, z, l2, ref_probs, kl_beta):
    logits, value, _ = net.forward(x)
    sm = _softmax(logits)
    logp = np.log(sm + 1e-12)
    lp = -np.mean(np.sum(p * logp, axis=1))
    lv = np.mean((value - z) ** 2)
    ll2 = float(sum(np.sum(w * w) for w in net.params.values()))
    kl = np.mean(np.sum(sm * (logp - np.log(ref_probs + 1e-12)), axis=1))
    return lp + lv + l2 * ll2 + kl_beta * kl


def test_kl_regularization():
    net = PolicyValueNet(n=5, filters=2, blocks=1, dtype=np.float64)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((1, 4, 5, 5)).astype(np.float64)
    p = rng.random((1, 25)); p /= p.sum(axis=1, keepdims=True)
    z = rng.uniform(-1, 1, (1, 1))
    loss0, _, _ = net.loss_and_grads(x, p, z, 0.0)
    ref = np.zeros((1, 25))
    ref[0, 0] = 0.7
    ref[0, 1] = 0.3
    loss1, g1, _ = net.loss_and_grads(x, p, z, 0.0, ref_probs=ref, kl_beta=1.0)
    assert loss1 > loss0
    # 参考分布 = 当前分布时 KL≈0
    probs, _ = net.policy_value(x)
    probs = probs.reshape(1, 25)
    loss2, _, _ = net.loss_and_grads(x, p, z, 0.0, ref_probs=probs, kl_beta=1.0)
    assert abs(loss2 - loss0) < 1e-9


def test_kl_gradcheck():
    net = PolicyValueNet(n=5, filters=2, blocks=1, dtype=np.float64, seed=0)
    _jitter_biases(net, seed=8)
    rng = np.random.default_rng(8)
    x = rng.standard_normal((1, 4, 5, 5)).astype(np.float64)
    p = rng.random((1, 25)); p /= p.sum(axis=1, keepdims=True)
    z = rng.uniform(-1, 1, (1, 1))
    ref = rng.random((1, 25)); ref /= ref.sum(axis=1, keepdims=True)
    l2, kl_beta = 1e-3, 0.7
    _, grads, _ = net.loss_and_grads(x, p, z, l2, ref_probs=ref, kl_beta=kl_beta)
    eps = 1e-5
    w = net.params["pol_fc_w"]
    flat_w = w.ravel()
    flat_g = grads["pol_fc_w"].ravel()
    for i in range(3):
        orig = flat_w[i]
        flat_w[i] = orig + eps
        lp = _loss_kl(net, x, p, z, l2, ref, kl_beta)
        flat_w[i] = orig - eps
        lm = _loss_kl(net, x, p, z, l2, ref, kl_beta)
        flat_w[i] = orig
        num = (lp - lm) / (2 * eps)
        assert abs(num - flat_g[i]) < 1e-4 * (1 + abs(num))
