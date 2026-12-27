import numpy as np

from environment import Node, NodeTypeEnum, TemporalSceneGraph


def test_scaling_depends_on_presence_not_type_id():
    # Both edges appear in frame 1 and disappear in frame 3.
    adjacency = np.zeros((5, 3, 3), dtype=np.int8)
    adjacency[1:3, 0, 1:] = [1, 2]
    scales = TemporalSceneGraph.calculate_edge_scaling(
        adjacency, [0.25, 0.5, 0.75], [1., 0.5])
    expected = [0., 0.25, 0.875, 0.375, 0.]
    np.testing.assert_allclose(scales[:, 0, 1], expected, atol=1e-7)
    np.testing.assert_allclose(scales[:, 0, 2], expected, atol=1e-7)


def test_single_step_filters_preserve_the_time_axis():
    adjacency = np.array([[[0, 2], [1, 0]], [[0, 0], [0, 0]]])
    scales = TemporalSceneGraph.calculate_edge_scaling(adjacency, [1.], [1.])
    np.testing.assert_array_equal(scales, adjacency > 0)


def test_edge_scaling_follows_the_same_filter_and_order_as_neighbors():
    types = NodeTypeEnum(['A', 'B', 'C'])
    source = Node(types.A, 'source', None)
    first = Node(types.B, 'first', None)
    middle = Node(types.A, 'middle', None)
    last = Node(types.B, 'last', None)
    far = Node(types.B, 'far', None)
    positions = {
        source: np.array([[0., 0.], [0., 0.]]),
        first: np.array([[3., 0.], [0., 1.]]),
        middle: np.array([[0., 1.], [0., 1.]]),
        last: np.array([[1., 0.], [1., 0.]]),
        far: np.array([[4., 0.], [4., 0.]])
    }
    radii = {(a, b): 1.5 for a in types for b in types}
    graph = TemporalSceneGraph.create_from_temp_scene_dict(
        positions, radii, duration=2, edge_addition_filter=[0.25, 0.5],
        edge_removal_filter=[1., 0.]).to_scene_graph(1)

    assert list(graph.get_neighbors(source, types.B)) == [first, last]
    np.testing.assert_allclose(graph.get_edge_scaling(source, types.B), [0.25, 0.75])
    np.testing.assert_allclose(graph.get_edge_scaling(source, types.A), [0.75])
    assert graph.get_edge_scaling(source, types.C).size == 0
    np.testing.assert_allclose(graph.get_edge_scaling(source), [0.25, 0.75, 0.75])
    assert graph.get_edge_scaling().shape == (5, 5)


def test_pooling_empty_and_nonempty_neighbor_types():
    import torch
    from model.mgcvae import MultimodalGenerativeCVAE

    model = MultimodalGenerativeCVAE.__new__(MultimodalGenerativeCVAE)
    model.device = 'cpu'
    states = [torch.tensor([[[1., 4.]], [[2., 3.]]]), torch.zeros(1, 1, 2)]
    masks = [torch.tensor([0.5, 0.75]), torch.empty(0)]
    for method, expected, scale in [('sum', [3., 7.], 1.),
                                    ('mean', [1.5, 3.5], 0.625),
                                    ('max', [2., 4.], 0.75)]:
        model.hyperparams = {'edge_state_combine_method': method, 'dynamic_edges': 'yes'}
        pooled, gates = model.combine_neighbors(states, masks)
        assert torch.equal(pooled, torch.tensor([[expected], [[0., 0.]]]))
        assert torch.equal(gates, torch.tensor([[scale], [0.]]))

        model.hyperparams['dynamic_edges'] = 'no'
        static, gates = model.combine_neighbors(states, None)
        assert torch.equal(static, pooled)
        assert gates is None
