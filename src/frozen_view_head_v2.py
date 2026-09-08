"""Explicit no-count-task API preserving ordinary FrozenViewHead mathematics."""
from src.frozen_view_head import FrozenViewHead


class FrozenViewHeadV2(FrozenViewHead):
    def forward(self, views, geometry, return_count=False):
        if return_count:
            raise ValueError('FrozenViewHeadV2 has no trained count head; return_count=True is unsupported')
        return super().forward(views, geometry, return_count=False)
