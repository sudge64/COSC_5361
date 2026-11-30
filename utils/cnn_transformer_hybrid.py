import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class SimpleCNN(nn.Module):
    """
    A lightweight CNN for 32x32 RGB images (e.g., CIFAR-10 style).
    """
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 12, 5)   # (12, 28, 28)
        self.pool  = nn.MaxPool2d(2, 2)   # (12, 14, 14)
        self.conv2 = nn.Conv2d(12, 24, 5)  # (24, 10, 10) -> pool -> (24, 5, 5)
        self.fc1   = nn.Linear(24 * 5 * 5, 120)
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class SimpleCNNBackbone(nn.Module):
    """
    CNN backbone that returns spatial feature maps for the transformer.
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 12, 5)   
        self.pool  = nn.MaxPool2d(2, 2)   
        self.conv2 = nn.Conv2d(12, 24, 5)  

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # [B, 12, 14, 14]
        x = self.pool(F.relu(self.conv2(x)))  # [B, 24, 5, 5]
        return x


class CNNBackbone(nn.Module):
    """
    Configurable CNN backbone that returns spatial features.
    
    Supports different depths for scaling:
    - 'small': SimpleCNN-style (for <10k images)
    - 'medium': Deeper with BatchNorm (for 10k-50k images)
    - 'large': ResNet18-style (for 50k+ images)
    """
    def __init__(self, depth: str = 'small', pretrained: bool = False):
        super().__init__()
        self.depth = depth
        
        if depth == 'small':
            # SimpleCNN-style: 2 conv layers
            self.conv1 = nn.Conv2d(3, 12, 5)
            self.pool = nn.MaxPool2d(2, 2)
            self.conv2 = nn.Conv2d(12, 24, 5)
            
        elif depth == 'medium':
            # Deeper with BatchNorm: 3 conv layers
            self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
            self.norm1 = nn.BatchNorm2d(32)
            self.pool = nn.MaxPool2d(2, 2)
            self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
            self.norm2 = nn.BatchNorm2d(64)
            self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
            self.norm3 = nn.BatchNorm2d(128)
            
        elif depth == 'large':
            # ResNet18 backbone (pretrained option)
            resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            # Remove final FC layer and avgpool
            self.features = nn.Sequential(
                *list(resnet.children())[:-2]  # Up to before avgpool, output [B, 512, H, W]
            )
            self.pool = nn.Identity()
            
        else:
            raise ValueError(f"Unknown depth: {depth}")

    def forward(self, x):
        if self.depth == 'small':
            x = self.pool(F.relu(self.conv1(x)))  # [B, 12, 14, 14]
            x = self.pool(F.relu(self.conv2(x)))  # [B, 24, 5, 5]
            
        elif self.depth == 'medium':
            x = self.pool(F.relu(self.norm1(self.conv1(x))))  # [B, 32, 16, 16] -> [B, 32, 8, 8]
            x = self.pool(F.relu(self.norm2(self.conv2(x))))  # [B, 64, 8, 8] -> [B, 64, 4, 4]
            x = F.relu(self.norm3(self.conv3(x)))             # [B, 128, 4, 4]
            
        elif self.depth == 'large':
            x = self.features(x)  # [B, 512, H, W]
            
        return x


class ChannelAttention(nn.Module):
    """
    Squeeze-and-Excitation style channel attention.
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SpatialAttention(nn.Module):
    """
    Spatial attention module.
    """
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg_out, max_out], dim=1)
        y = self.conv(y)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (CBAM).
    Combines channel and spatial attention.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.channel_attention = ChannelAttention(channels)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class TransformerBlock(nn.Module):
    """
    Transformer block with configurable depth and attention.
    """
    def __init__(
        self, 
        embed_dim: int = 24, 
        num_heads: int = 4, 
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        use_post_ln: bool = False
    ):
        super().__init__()
        self.use_post_ln = use_post_ln
        
        if use_post_ln:
            self.norm1 = nn.LayerNorm(embed_dim)
            self.norm2 = nn.LayerNorm(embed_dim)
        else:
            self.norm1 = nn.LayerNorm(embed_dim)
            self.norm2 = nn.LayerNorm(embed_dim)
        
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout
        )
        
        mlp_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        if self.use_post_ln:
            x = self.norm1(x + self.attn(x, x, x)[0])
            x = self.norm2(x + self.mlp(x))
        else:
            x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
            x = x + self.mlp(self.norm2(x))
        return x


def get_scalable_config(dataset_size: str = 'small'):
    """
    Returns recommended architecture config based on dataset size.
    
    Args:
        dataset_size: 'small' (<10k), 'medium' (10k-50k), 'large' (50k-100k), 'xlarge' (>100k)
    
    Returns:
        Dictionary with architecture parameters
    """
    configs = {
        'small': {
            'cnn_depth': 'small',
            'embed_dim': 24,
            'num_heads': 4,
            'num_layers': 1,
            'mlp_ratio': 2.0,
            'dropout': 0.1,
            'use_post_ln': False,
        },
        'medium': {
            'cnn_depth': 'medium',
            'embed_dim': 64,
            'num_heads': 4,
            'num_layers': 2,
            'mlp_ratio': 2.0,
            'dropout': 0.15,
            'use_post_ln': False,
        },
        'large': {
            'cnn_depth': 'medium',
            'embed_dim': 128,
            'num_heads': 8,
            'num_layers': 4,
            'mlp_ratio': 4.0,
            'dropout': 0.2,
            'use_post_ln': True,
        },
        'xlarge': {
            'cnn_depth': 'large',
            'embed_dim': 256,
            'num_heads': 8,
            'num_layers': 6,
            'mlp_ratio': 4.0,
            'dropout': 0.2,
            'use_post_ln': True,
        },
    }
    return configs.get(dataset_size, configs['medium'])


class CNNTransformerHybrid(nn.Module):
    """
    Scalable CNN-Transformer Hybrid.
    
    Architecture:
      1. CNN backbone extracts spatial features
      2. CBAM attention refines features  
      3. Transformer models relationships between spatial locations
      4. Classification head
    
    Args:
        num_classes: Number of output classes
        cnn_depth: CNN backbone depth ('small', 'medium', 'large')
        embed_dim: Transformer embedding dimension
        num_heads: Number of attention heads
        num_layers: Number of transformer layers
        mlp_ratio: MLP hidden dimension ratio
        dropout: Dropout rate
        freeze_cnn: Freeze CNN backbone during training
        use_post_ln: Use post-LN (better for deep transformers)
    """
    def __init__(
        self, 
        num_classes: int = 3,
        cnn_depth: str = 'small',
        embed_dim: int = 24,
        num_heads: int = 4,
        num_layers: int = 1,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        freeze_cnn: bool = True,
        use_post_ln: bool = False
    ):
        super().__init__()
        
        # ── CNN Backbone ──
        self.cnn = CNNBackbone(depth=cnn_depth)
        self.freeze_cnn = freeze_cnn
        if freeze_cnn:
            for param in self.cnn.parameters():
                param.requires_grad = False
        
        # Determine feature channels based on CNN depth
        channel_map = {
            'small': 24,
            'medium': 128,
            'large': 512,
        }
        cnn_channels = channel_map.get(cnn_depth, 24)
        
        # ── CBAM Attention (optional for larger models) ──
        self.cbam = CBAM(channels=cnn_channels) if cnn_channels <= 128 else None
        
        # ── Feature Projection ──
        self.proj = nn.Conv2d(cnn_channels, embed_dim, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(embed_dim)
        
        # Calculate number of patches based on feature map size
        if cnn_depth == 'small':
            self.num_patches = 25  # 5x5
        elif cnn_depth == 'medium':
            self.num_patches = 16  # 4x4
        else:  # large
            self.num_patches = 49  # ~7x7 from ResNet18 features
        
        # ── Positional Encoding ──
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        
        # ── CLS Token ──
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # ── Transformer ──
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                use_post_ln=use_post_ln
            )
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
        # ── Classification Head ──
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_classes)
        )
        
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.pos_embed)
        nn.init.xavier_uniform_(self.cls_token)
        
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 1. CNN features
        features = self.cnn(x)
        
        # 2. CBAM attention (if applicable)
        if self.cbam is not None:
            features = self.cbam(features)
        
        # 3. Project to embed_dim
        features = self.proj(features)
        features = self.bn(features)
        features = F.relu(features)
        
        # 4. Create patch sequence
        B, C, H, W = features.shape
        features = features.permute(0, 2, 3, 1)
        features = features.reshape(B, H * W, C)
        
        # 5. Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, features], dim=1)
        
        # 6. Add positional encoding
        x = x + self.pos_embed
        x = self.dropout(x)
        
        # 7. Transformer
        for block in self.transformer_blocks:
            x = block(x)
        x = self.norm(x)
        
        # 8. Classification from CLS token
        cls_output = x[:, 0]
        logits = self.classifier(cls_output)
        
        return logits


class CNNTransformerHybridEnsemble(nn.Module):
    """
    Hybrid that uses BOTH CNN output AND transformer output.
    
    This ensemble approach works well because:
    1. CNN head preserves features the CNN learned
    2. Transformer adds global context modeling
    3. Fusion learns optimal combination
    """
    def __init__(
        self, 
        num_classes: int = 3,
        cnn_depth: str = 'small',
        embed_dim: int = 24,
        num_heads: int = 4,
        num_layers: int = 1,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        freeze_cnn: bool = True,
    ):
        super().__init__()
        
        # ── CNN Backbone ──
        self.cnn_backbone = CNNBackbone(depth=cnn_depth)
        self.freeze_cnn = freeze_cnn
        if freeze_cnn:
            for param in self.cnn_backbone.parameters():
                param.requires_grad = False
        
        # Determine channels
        channel_map = {
            'small': 24,
            'medium': 128,
            'large': 512,
        }
        cnn_channels = channel_map.get(cnn_depth, 24)
        
        # ── CBAM ──
        self.cbam = CBAM(channels=cnn_channels) if cnn_channels <= 128 else None
        
        # ── CNN Head (preserves CNN's learned features) ──
        if cnn_depth == 'small':
            self.cnn_head = nn.Sequential(
                nn.Linear(24 * 5 * 5, 120),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(120, 84),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(84, num_classes)
            )
        else:
            # For larger backbones, use a simpler head
            feat_size = {'medium': 128 * 4 * 4, 'large': 512}.get(cnn_depth, 24 * 5 * 5)
            self.cnn_head = nn.Sequential(
                nn.Linear(feat_size, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes)
            )
        
        # ── Transformer Path ──
        self.proj = nn.Conv2d(cnn_channels, embed_dim, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(embed_dim)
        
        if cnn_depth == 'small':
            self.num_patches = 25
        elif cnn_depth == 'medium':
            self.num_patches = 16
        else:
            self.num_patches = 49
        
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        
        # ── Transformer Head ──
        self.transformer_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_classes)
        )
        
        # ── Fusion ──
        self.fusion_weight = nn.Parameter(torch.tensor(0.5))
        
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.pos_embed)
        nn.init.xavier_uniform_(self.cls_token)
        nn.init.constant_(self.fusion_weight, 0.5)
        
        for m in self.cnn_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        for m in self.transformer_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 1. CNN features
        features = self.cnn_backbone(x)
        
        # 2. CBAM
        if self.cbam is not None:
            features = self.cbam(features)
        
        # ── CNN Path ──
        cnn_flat = torch.flatten(features, 1)
        cnn_logits = self.cnn_head(cnn_flat)
        
        # ── Transformer Path ──
        features_proj = self.proj(features)
        features_proj = self.bn(features_proj)
        features_proj = F.relu(features_proj)
        
        B, C, H, W = features_proj.shape
        features_proj = features_proj.permute(0, 2, 3, 1)
        features_proj = features_proj.reshape(B, H * W, C)
        
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, features_proj], dim=1)
        x = x + self.pos_embed
        
        for block in self.transformer_blocks:
            x = block(x)
        x = self.norm(x)
        
        transformer_logits = self.transformer_head(x[:, 0])
        
        # ── Fusion ──
        w = torch.sigmoid(self.fusion_weight)
        logits = w * cnn_logits + (1 - w) * transformer_logits
        
        return logits


# ── Convenience functions for different dataset sizes ──

def get_small_hybrid(num_classes: int = 3, freeze_cnn: bool = True) -> nn.Module:
    """Hybrid for small datasets (<10k images)."""
    return CNNTransformerHybridEnsemble(
        num_classes=num_classes,
        cnn_depth='small',
        embed_dim=24,
        num_heads=4,
        num_layers=1,
        dropout=0.1,
        freeze_cnn=freeze_cnn,
    )

def get_medium_hybrid(num_classes: int = 3, freeze_cnn: bool = True) -> nn.Module:
    """Hybrid for medium datasets (10k-50k images)."""
    return CNNTransformerHybridEnsemble(
        num_classes=num_classes,
        cnn_depth='medium',
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        dropout=0.15,
        freeze_cnn=freeze_cnn,
    )

def get_large_hybrid(num_classes: int = 3, freeze_cnn: bool = True) -> nn.Module:
    """Hybrid for large datasets (50k-100k images)."""
    return CNNTransformerHybridEnsemble(
        num_classes=num_classes,
        cnn_depth='medium',
        embed_dim=128,
        num_heads=8,
        num_layers=4,
        mlp_ratio=4.0,
        dropout=0.2,
        freeze_cnn=freeze_cnn,
    )

def get_xlarge_hybrid(num_classes: int = 3, freeze_cnn: bool = False) -> nn.Module:
    """Hybrid for very large datasets (>100k images)."""
    return CNNTransformerHybridEnsemble(
        num_classes=num_classes,
        cnn_depth='large',
        embed_dim=256,
        num_heads=8,
        num_layers=6,
        mlp_ratio=4.0,
        dropout=0.2,
        freeze_cnn=freeze_cnn,
    )
