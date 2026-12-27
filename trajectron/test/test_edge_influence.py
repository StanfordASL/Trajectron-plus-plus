import json
from pathlib import Path

import pytest
import torch

from environment import Environment, Scene
from model.mgcvae import MultimodalGenerativeCVAE
from model.model_registrar import ModelRegistrar
from model.model_utils import ModeKeys


@pytest.mark.parametrize("method", ["sum", "mean", "max", "attention", "bi-rnn"])
def test_edge_influence_width_and_empty_edges(method):
    root = Path(__file__).resolve().parents[2]
    config = root / 'experiments/pedestrians/models/eth_vel/config.json'
    with config.open() as f:
        h = json.load(f)
    h.update(edge_influence_combine_method=method, enc_rnn_dim_edge=3,
             enc_rnn_dim_edge_influence=5)
    env = Environment(['PEDESTRIAN'], {}, scenes=[Scene(10, dt=0.4)])
    model = MultimodalGenerativeCVAE(env, env.NodeType.PEDESTRIAN, ModelRegistrar(None, 'cpu'),
                                     h, 'cpu', env.get_edge_types())
    history = torch.zeros(2, h['enc_rnn_dim_history'])

    def combine(edges):
        return model.encode_total_edge_influence(ModeKeys.PREDICT, edges, history, 2)

    width = 20 if method == 'bi-rnn' else 3
    assert torch.equal(combine([]), torch.zeros(2, width))
    a = torch.tensor([[1., -4., 3.], [2., 0., -3.]])
    b = torch.tensor([[-1., 3., 2.], [4., -1., -2.]])
    result = combine([a, b])
    assert result.shape == (2, width)
    if method == 'sum':
        assert torch.equal(result, a + b)
    elif method == 'mean':
        assert torch.equal(result, (a + b) / 2)
    elif method == 'max':
        assert torch.equal(result, torch.max(a, b))
    elif method == 'attention':
        assert torch.equal(combine([a]), a)
