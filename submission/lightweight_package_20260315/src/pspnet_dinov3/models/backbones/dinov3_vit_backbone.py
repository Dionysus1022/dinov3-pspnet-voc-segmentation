from __future__ import annotations

from typing import Sequence

from mmengine.model import BaseModule
from mmseg.registry import MODELS

from src.pspnet_dinov3.bootstrap import ensure_project_paths, resolve_project_path

ensure_project_paths()

from dinov3.hub.backbones import dinov3_vitb16, dinov3_vitl16, dinov3_vits16


_MODEL_FACTORIES = {
    "dinov3_vits16": dinov3_vits16,
    "dinov3_vitb16": dinov3_vitb16,
    "dinov3_vitl16": dinov3_vitl16,
}


@MODELS.register_module()
class DINOv3ViTBackbone(BaseModule):
    """Thin mmseg wrapper around a local DINOv3 ViT backbone."""

    def __init__(
        self,
        model_name: str = "dinov3_vits16",
        weights_path: str | None = None,
        out_indices: Sequence[int] = (5, 8, 11),
        freeze: bool = True,
        init_cfg: dict | None = None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        if model_name not in _MODEL_FACTORIES:
            raise ValueError(f"Unsupported DINOv3 model: {model_name}")

        weights_path = resolve_project_path(weights_path)
        factory = _MODEL_FACTORIES[model_name]
        if weights_path:
            self.backbone = factory(weights=weights_path)
        else:
            self.backbone = factory(pretrained=False)

        self.model_name = model_name
        self.out_indices = tuple(out_indices)
        self.freeze = freeze
        self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_size
        self.out_channels = [self.embed_dim for _ in self.out_indices]

        if self.freeze:
            self.backbone.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def init_weights(self) -> None:
        """Keep the loaded DINOv3 weights instead of reinitializing them.

        ``mmengine.BaseModule`` recursively calls ``init_weights`` on child
        modules. The wrapped ``DinoVisionTransformer`` defines its own
        ``init_weights()``, so without this override mmengine would wipe the
        pretrained checkpoint we already loaded in ``__init__``.
        """
        self.is_init = True

    def forward(self, x):
        features = self.backbone.get_intermediate_layers(
            x,
            n=self.out_indices,
            reshape=True,
            norm=True,
        )
        return tuple(feature.float() for feature in features)
