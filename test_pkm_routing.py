import unittest
from unittest.mock import patch

import torch

from pkm import ProductKeyMemory


class ProductKeyMemoryRoutingTest(unittest.TestCase):
    def make_pkm(self, sparse_offload=False):
        return ProductKeyMemory(4, n_values=16, heads=1, top_k=2, d_query=2,
                                sparse_offload=sparse_offload)

    def test_random_replacement_records_rows_actually_read(self):
        pkm = self.make_pkm()
        pkm.random_replace = True
        replacement = torch.tensor([[[3, 7]]])
        with patch("torch.randint_like", return_value=replacement):
            pkm(torch.randn(1, 4))
        torch.testing.assert_close(pkm.last_indices, replacement)

    def test_default_path_records_rows_actually_read(self):
        pkm = self.make_pkm(sparse_offload=True)
        pkm(torch.randn(1, 4))
        torch.testing.assert_close(pkm.last_indices, pkm.last_selected_indices)


if __name__ == "__main__":
    unittest.main()
