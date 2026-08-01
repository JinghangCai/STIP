from basicts.utils.serialization import *
from basicts.utils.adjacent_matrix_norm import (calculate_scaled_laplacian,
                                                calculate_symmetric_message_passing_adj,
                                                calculate_symmetric_normalized_laplacian,
                                                calculate_transition_matrix)


def my_load_adj(file_path: str, adj_type: str):
    """
    Load and preprocess an adjacency matrix.

    Args:
        file_path (str): Path to the file containing the adjacency matrix.
        adj_type (str): Type of adjacency matrix preprocessing. Options: 'scalap', 'normlap', 'symnadj', 'transition', 'doubletransition', 'identity', 'original'.

    Returns:
        list: List of processed adjacency matrices.
        np.ndarray: Raw adjacency matrix.
    """

    try:
        _, _, adj_mx = load_pkl(file_path)
    except ValueError:
        adj_mx = load_pkl(file_path)

    sigma = np.std(adj_mx)
    adj_mx = np.exp(- (adj_mx ** 2) / (2 * sigma ** 2))
    np.fill_diagonal(adj_mx, 0)

    if adj_type == 'scalap':
        adj = [calculate_scaled_laplacian(adj_mx).astype(np.float32).todense()]
    elif adj_type == 'normlap':
        adj = [calculate_symmetric_normalized_laplacian(adj_mx).astype(np.float32).todense()]
    elif adj_type == 'symnadj':
        adj = [calculate_symmetric_message_passing_adj(adj_mx).astype(np.float32).todense()]
    elif adj_type == 'transition':
        adj = [calculate_transition_matrix(adj_mx).T]
    elif adj_type == 'doubletransition':
        adj = [calculate_transition_matrix(adj_mx).T, calculate_transition_matrix(adj_mx.T).T]
    elif adj_type == 'identity':
        adj = [np.diag(np.ones(adj_mx.shape[0])).astype(np.float32)]
    elif adj_type == 'original':
        adj = [adj_mx]
    else:
        raise ValueError('Undefined adjacency matrix type.')

    return adj, adj_mx
