"""Unified multimodal classifier supporting all Table I/II modality subsets."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .protocol import CLASSES, PaperConfig


class ContactClassifier(nn.Module):
    """
    Modalities subset of {ast, clap, vit}.
    - pretrained=True: load HF weights, freeze backbone, train proj+fusion+head
    - pretrained=False: random-init backbone (config architecture only), train all
    """

    def __init__(
        self,
        cfg: PaperConfig,
        modalities: Sequence[str],
        pretrained: bool,
    ):
        super().__init__()
        self.cfg = cfg
        self.modalities = tuple(modalities)
        self.pretrained = pretrained
        self.use_ast = "ast" in self.modalities
        self.use_clap = "clap" in self.modalities
        self.use_vit = "vit" in self.modalities

        d = cfg.d_model
        n_mod = len(self.modalities)
        self.modality_emb = nn.Parameter(torch.randn(n_mod, d) * 0.02)

        if self.use_ast:
            from transformers import ASTConfig, ASTModel

            if pretrained:
                self.ast = ASTModel.from_pretrained(cfg.ast_model_id)
            else:
                self.ast = ASTModel(ASTConfig.from_pretrained(cfg.ast_model_id))
            self.ast_proj = nn.Linear(self.ast.config.hidden_size, d)

        if self.use_clap:
            from transformers import ClapConfig, ClapModel

            if pretrained:
                self.clap = ClapModel.from_pretrained(cfg.clap_model_id)
            else:
                self.clap = ClapModel(ClapConfig.from_pretrained(cfg.clap_model_id))
            clap_dim = getattr(self.clap.config, "projection_dim", 512)
            self.clap_proj = nn.Linear(clap_dim, d)

        if self.use_vit:
            from transformers import ViTConfig, ViTModel

            if pretrained:
                self.vit = ViTModel.from_pretrained(cfg.vit_model_id)
            else:
                self.vit = ViTModel(ViTConfig.from_pretrained(cfg.vit_model_id))
            self.vit_proj = nn.Linear(self.vit.config.hidden_size, d)

        if n_mod == 1:
            # single modality: projection + MLP (no need multi-token fusion)
            self.fusion = None
            self.norm = nn.LayerNorm(d)
        else:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=cfg.nhead,
                dim_feedforward=cfg.dim_feedforward,
                dropout=cfg.fusion_dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.fusion = nn.TransformerEncoder(
                enc_layer, num_layers=cfg.num_fusion_layers
            )
            self.norm = nn.LayerNorm(d)

        self.head = nn.Sequential(
            nn.Linear(d, cfg.mlp_hidden),
            nn.GELU(),
            nn.Dropout(cfg.fusion_dropout),
            nn.Linear(cfg.mlp_hidden, len(CLASSES)),
        )

        if pretrained:
            # freeze backbones only when using pretrained weights (paper)
            for name in ("ast", "clap", "vit"):
                if hasattr(self, name):
                    mod = getattr(self, name)
                    for p in mod.parameters():
                        p.requires_grad = False
                    mod.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.pretrained:
            for name in ("ast", "clap", "vit"):
                if hasattr(self, name):
                    getattr(self, name).eval()
        return self

    @staticmethod
    def _as_embedding(x) -> torch.Tensor:
        """Normalize HF outputs to a 2D embedding tensor.

        transformers v4 ``get_*_features`` returns a Tensor.
        transformers v5 returns ``BaseModelOutputWithPooling`` (projected
        features live in ``pooler_output``). Also accept tuples / audio_embeds.
        """
        if torch.is_tensor(x):
            return x
        for key in ("audio_embeds", "text_embeds", "pooler_output"):
            val = getattr(x, key, None)
            if val is not None and torch.is_tensor(val):
                return val
        lhs = getattr(x, "last_hidden_state", None)
        if lhs is not None and torch.is_tensor(lhs):
            return lhs[:, 0] if lhs.dim() == 3 else lhs
        if isinstance(x, (tuple, list)) and x:
            # Common HF tuple: (last_hidden_state, pooler_output, ...)
            if len(x) > 1 and torch.is_tensor(x[1]):
                return x[1]
            if torch.is_tensor(x[0]):
                t = x[0]
                return t[:, 0] if t.dim() == 3 else t
        raise TypeError(
            f"Cannot extract embedding tensor from {type(x).__name__}; "
            "expected Tensor or ModelOutput with pooler_output/audio_embeds."
        )

    def _enc_ast(self, x: torch.Tensor) -> torch.Tensor:
        out = self.ast(input_values=x)
        return self._as_embedding(out)

    def _enc_clap(self, batch: dict) -> torch.Tensor:
        kwargs = {}
        if "clap_input_features" in batch:
            kwargs["input_features"] = batch["clap_input_features"]
        if "clap_is_longer" in batch:
            is_longer = batch["clap_is_longer"]
            # accept (B,), (B,1), bool
            if torch.is_tensor(is_longer) and is_longer.dim() == 1:
                is_longer = is_longer.unsqueeze(-1)
            kwargs["is_longer"] = is_longer
        try:
            # v4: Tensor (B, projection_dim)
            # v5: BaseModelOutputWithPooling with projected+normalized pooler_output
            emb = self.clap.get_audio_features(**kwargs)
            return self._as_embedding(emb)
        except Exception:
            out = self.clap.audio_model(**kwargs)
            emb = self._as_embedding(out)
            if hasattr(self.clap, "audio_projection"):
                emb = self.clap.audio_projection(emb)
                emb = torch.nn.functional.normalize(emb, dim=-1)
            return emb

    def _enc_vit(self, x: torch.Tensor) -> torch.Tensor:
        out = self.vit(pixel_values=x)
        return self._as_embedding(out)

    def _backbone_encode(self, batch: dict) -> list[torch.Tensor]:
        tokens = []
        # fixed order: ast, clap, vit (subset)
        idx = 0
        if self.use_ast:
            z = self._enc_ast(batch["ast_input_values"])
            tokens.append(self.ast_proj(z.float()) + self.modality_emb[idx])
            idx += 1
        if self.use_clap:
            z = self._enc_clap(batch)
            tokens.append(self.clap_proj(z.float()) + self.modality_emb[idx])
            idx += 1
        if self.use_vit:
            z = self._enc_vit(batch["vit_pixel_values"])
            tokens.append(self.vit_proj(z.float()) + self.modality_emb[idx])
        return tokens

    def forward(self, batch: dict) -> torch.Tensor:
        if self.pretrained:
            with torch.no_grad():
                tokens = self._backbone_encode(batch)
        else:
            tokens = self._backbone_encode(batch)

        if len(tokens) == 1:
            pooled = self.norm(tokens[0])
        else:
            stacked = torch.stack(tokens, dim=1)
            fused = self.fusion(stacked)
            pooled = self.norm(fused.mean(dim=1))
        return self.head(pooled)


def count_params(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}
