import numpy as np
import pytest
import picodl
from picodl.tensor import Tensor
from picodl.nn import NeuralNet
from picodl.layers import (Linear, Tanh, ReLU, GELU, Conv2D, Embedding, TiedLinear, LayerNorm,
                           BatchNorm2D, Dropout, MaxPool2D, AvgPool2D, Flatten, GlobalAvgPool)
from picodl.loss import MSE, BinaryCrossEntropy, NLLLoss, CrossEntropyLoss
from picodl.optim import SGD, RMSprop, Adam, AdamW
from picodl.train import train
from picodl.data import BatchIterator

DTYPES = ["float16", "float32", "float64"]


@pytest.fixture(autouse=True)
def _reset():
    yield
    picodl.set_default_dtype("float64")


def test_default_is_float64():
    assert Tensor([1, 2]).dtype == np.float64
    assert Linear(2, 2).params["w"].dtype == np.float64


def test_aliases_and_errors():
    for a, d in [("fp16", np.float16), ("half", np.float16), ("fp32", np.float32),
                 ("single", np.float32), ("double", np.float64), (np.float32, np.float32)]:
        assert picodl.resolve_dtype(a) == d
    with pytest.raises(ValueError):
        picodl.resolve_dtype("int32")
    with pytest.raises(ValueError):
        picodl.resolve_dtype("nonsense")


def test_default_dtype_context():
    with picodl.default_dtype("float32"):
        assert Tensor([1.0]).dtype == np.float32
        assert Linear(2, 2).params["w"].dtype == np.float32
    assert Tensor([1.0]).dtype == np.float64


@pytest.mark.parametrize("dt", DTYPES)
def test_tensor_ops_keep_dtype(dt):
    x = Tensor(np.random.randn(3, 4), True, dtype=dt)
    w = Tensor(np.random.randn(4, 5), True, dtype=dt)
    pos = Tensor(np.random.rand(3, 4) + 0.5, True, dtype=dt)
    outs = [x + 1, x * 2.5, x - 0.5, x / 3, x ** 2, -x, x.matmul(w), x.tanh(), x.relu(), x.gelu(),
            x.sum(), x.mean(axis=1), x.softmax(axis=1), x.log_softmax(axis=1), pos.sqrt(), pos.log(),
            x.clip(-1, 1), x.reshape(4, 3), x.transpose(1, 0), x.flatten(), x.max(axis=1),
            Tensor.cat([x, x], axis=0), Tensor.stack([x, x]), x[0:2], x.topk(2)[0]]
    for o in outs:
        assert o.dtype == np.dtype(dt), o._op
    (x.matmul(w).gelu().sum()).backward()
    assert x.grad.dtype == np.dtype(dt) and w.grad.dtype == np.dtype(dt)


def test_astype_differentiable():
    x = Tensor(np.random.randn(3, 3), True, dtype="float32")
    y = x.astype("float64")
    assert y.dtype == np.float64
    (y * y).sum().backward()
    assert x.grad.dtype == np.float32


def _build(dt):
    return NeuralNet([Conv2D(1, 4, 3, padding=1, dtype=dt), BatchNorm2D(4, dtype=dt), ReLU(),
                      MaxPool2D(2), Conv2D(4, 4, 3, dtype=dt), AvgPool2D(2), GELU(),
                      GlobalAvgPool(), Dropout(0.2), Linear(4, 6, dtype=dt), LayerNorm(6, dtype=dt),
                      Tanh(), Linear(6, 3, dtype=dt)])


@pytest.mark.parametrize("dt", DTYPES)
def test_full_net_forward_backward_dtype(dt):
    net = _build(dt)
    x = Tensor(np.random.randn(4, 1, 12, 12))  # float64 input, net casts it
    out = net.forward(x)
    assert out.dtype == np.dtype(dt)
    CrossEntropyLoss().loss(out, np.array([0, 1, 2, 0])).backward()
    for p in net.params():
        assert p.data.dtype == np.dtype(dt) and p.grad.dtype == np.dtype(dt)
        assert np.all(np.isfinite(p.grad))
    assert net.layers[1].running_mean.dtype == np.dtype(dt)


@pytest.mark.parametrize("dt", DTYPES)
@pytest.mark.parametrize("opt", [SGD, RMSprop, Adam, AdamW])
def test_optimizers_keep_param_dtype_and_learn(dt, opt):
    np.random.seed(0)
    net = NeuralNet([Linear(3, 8, dtype=dt), Tanh(), Linear(8, 1, dtype=dt)])
    X = np.random.randn(64, 3)
    y = (X.sum(axis=1, keepdims=True) > 0).astype(float)
    o = opt(lr=0.05) if opt is not SGD else opt(lr=0.002)
    first = None
    for _ in range(60):
        net.zero_grad()
        l = MSE().loss(net.forward(Tensor(X)), Tensor(y, dtype=dt))
        first = first if first is not None else float(l.data)
        l.backward()
        o.step(net)
    assert float(l.data) < first
    for p in net.params():
        assert p.data.dtype == np.dtype(dt)


def test_optimizer_state_at_least_float32():
    net = NeuralNet([Linear(2, 2, dtype="float16")])
    for p in net.params():
        p.grad = np.ones_like(p.data)
    o = Adam()
    o.step(net)
    assert all(m.dtype == np.float32 for m in o.m.values())


@pytest.mark.parametrize("dt", DTYPES)
def test_bce_finite(dt):
    p = Tensor(np.array([[0.0], [1.0], [0.5]]), True, dtype=dt)
    l = BinaryCrossEntropy().loss(p, Tensor(np.array([[0.0], [1.0], [1.0]]), dtype=dt))
    assert np.isfinite(l.data)


@pytest.mark.parametrize("dt", DTYPES)
def test_embedding_tied(dt):
    emb = Embedding(10, 4, dtype=dt)
    head = TiedLinear(emb, bias=True)
    out = head.forward(emb.forward(np.array([1, 2, 3])))
    assert out.dtype == np.dtype(dt) and head.params["b"].dtype == np.dtype(dt)


def test_net_astype_and_ctor():
    net = NeuralNet([Linear(2, 2), BatchNorm2D(2)], dtype="float32")
    assert net.dtype == np.float32
    assert net.layers[1].running_var.dtype == np.float32
    net.astype("float64")
    assert net.dtype == np.float64


def test_train_dtype_arg_and_save_load(tmp_path):
    np.random.seed(0)
    net = NeuralNet([Linear(3, 4), Tanh(), Linear(4, 1)])
    X, y = np.random.randn(32, 3), np.random.randn(32, 1)
    train(net, X, y, num_epochs=1, iterator=BatchIterator(8), optimizer=Adam(), dtype="float32")
    assert net.dtype == np.float32
    path = str(tmp_path / "m.picodl")
    net.save(path)
    net2 = NeuralNet([Linear(3, 4), Tanh(), Linear(4, 1)], dtype="float16")
    net2.load(path)
    assert net2.dtype == np.float16  # load keeps destination dtype
    np.testing.assert_allclose(net2.layers[0].params["w"].data.astype(np.float32),
                               net.layers[0].params["w"].data, atol=1e-2)


def test_float32_matches_float64():
    np.random.seed(1)
    x = np.random.randn(5, 3)
    np.random.seed(2); a = NeuralNet([Linear(3, 4, dtype="float64"), GELU(), Linear(4, 2, dtype="float64")])
    np.random.seed(2); b = NeuralNet([Linear(3, 4, dtype="float32"), GELU(), Linear(4, 2, dtype="float32")])
    np.testing.assert_allclose(a.forward(Tensor(x)).data, b.forward(Tensor(x)).data, atol=1e-5)


def test_accumulate_broadcasts_small_grad():
    t = Tensor(np.zeros((3, 4)), True)
    t._accumulate(np.ones(4))
    assert t.grad.shape == (3, 4) and t.grad.sum() == 12
    t2 = Tensor(np.zeros((3, 4)), True)
    t2._accumulate(np.array(2.0))
    assert t2.grad.shape == (3, 4)


def test_batchnorm_train_grad_matches_numeric():
    np.random.seed(0)
    W = np.random.randn(3, 2, 2, 2)
    x = np.random.randn(3, 2, 2, 2)

    def f(a, bn):
        return float((bn.forward(Tensor(a.copy())) * Tensor(W)).data.sum())

    bn = BatchNorm2D(2)
    bn.params["gamma"].data = np.array([1.3, 0.7])
    t = Tensor(x.copy(), True)
    (bn.forward(t) * Tensor(W)).sum().backward()
    num = np.zeros_like(x)
    for i in np.ndindex(*x.shape):
        xp, xm = x.copy(), x.copy()
        xp[i] += 1e-6; xm[i] -= 1e-6
        num[i] = (f(xp, BatchNorm2D(2)) if False else _bn_val(xp, W, bn) - _bn_val(xm, W, bn)) / 2e-6
    np.testing.assert_allclose(t.grad, num, atol=1e-5)


def _bn_val(a, W, ref):
    bn = BatchNorm2D(2)
    bn.params["gamma"].data = ref.params["gamma"].data.copy()
    return float((bn.forward(Tensor(a)) * Tensor(W)).data.sum())


def test_train_with_embedding_int_inputs():
    np.random.seed(0)
    e = Embedding(6, 4)
    net = NeuralNet([e, Tanh(), TiedLinear(e)])
    X = np.random.randint(0, 6, 20)
    y = np.random.randint(0, 6, 20)
    train(net, X, y, num_epochs=2, iterator=BatchIterator(5), loss=CrossEntropyLoss(), optimizer=Adam())