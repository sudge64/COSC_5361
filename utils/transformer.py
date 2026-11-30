import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    """
    Converts spatial CNN feature maps into a sequence of patches.
    
    CNN features have shape [B, C, H, W]. This splits them into patches
    and rearranges to [B, num_patches, patch_dim].
    """
    def __init__(self, in_channels: int = 24, patch_size: int = 5, embed_dim: int = 256):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        
        # Calculate number of patches (for spatial 5x5 features with 5x5 patches, we get 1 patch)
        # For better results, use smaller CNN features or stride conv
        self.proj = nn.Conv2d(
            in_channels, 
            embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        """
        Args:
            x: CNN features [B, C, H, W]
        Returns:
            Patch embeddings [B, num_patches, embed_dim]
        """
        B, C, H, W = x.shape
        x = self.proj(x)  # [B, embed_dim, H/patch, W/patch]
        x = x.flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]
        x = self.norm(x)
        return x


class RelativePositionalEncoding(nn.Module):
    """
    Relative positional encoding that doesn't depend on fixed input size.
    
    Uses learned relative position biases that can generalize to different spatial sizes.
    """
    def __init__(self, embed_dim: int, max_size: int = 10):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_size = max_size
        
        # Learnable relative position bias for attention
        self.relative_bias = nn.Parameter(
            torch.zeros(2 * max_size - 1, embed_dim)
        )
        
        # Absolute positional embedding (learned, not sinusoidal for flexibility)
        self.abs_pos = nn.Parameter(
            torch.zeros(1, max_size * max_size, embed_dim)
        )
        
        self._init_parameters()

    def _init_parameters(self):
        nn.init.xavier_uniform_(self.relative_bias)
        nn.init.xavier_uniform_(self.abs_pos)

    def forward(self, x, h: int, w: int):
        """
        Args:
            x: [B, seq_len, embed_dim]
            h, w: spatial dimensions of the feature maps
        Returns:
            x with positional encoding added [B, seq_len, embed_dim]
        """
        seq_len = x.shape[1]
        # Use absolute positional encoding (truncated to sequence length)
        pos = self.abs_pos[:, :seq_len, :]
        return x + pos


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention with relative positional bias.
    """
    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)
        
        self._init_parameters()

    def _init_parameters(self):
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.constant_(self.qkv.bias, 0)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.constant_(self.proj.bias, 0)

    def forward(self, x):
        """
        Args:
            x: [B, seq_len, embed_dim]
        Returns:
            Attention output [B, seq_len, embed_dim]
        """
        B, seq_len, _ = x.shape
        
        # Linear projection and split into heads
        qkv = self.qkv(x).reshape(B, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, heads, seq_len, head_dim]
        q, k, v = qkv.unbind(0)  # [B, heads, seq_len, head_dim]
        
        # Attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, heads, seq_len, seq_len]
        attn = attn.softmax(dim=-1)
        attn = self.attn_dropout(attn)
        
        # Apply attention to values
        out = (attn @ v).transpose(1, 2).reshape(B, seq_len, self.embed_dim)
        out = self.proj(out)
        out = self.proj_dropout(out)
        
        return out


class TransformerEncoderBlock(nn.Module):
    """
    A single transformer encoder block with pre-norm architecture.
    
    Uses Pre-LN (LayerNorm before attention/FFN) for better training stability.
    """
    def __init__(self, embed_dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, 
                 dropout: float = 0.1):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout)
        )
        
        self._init_parameters()

    def _init_parameters(self):
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Args:
            x: [B, seq_len, embed_dim]
        Returns:
            [B, seq_len, embed_dim]
        """
        # Pre-LN architecture
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    """
    Complete transformer encoder stack.
    """
    def __init__(self, embed_dim: int = 256, num_heads: int = 8, num_layers: int = 4,
                 mlp_ratio: float = 4.0, dropout: float = 0.1, max_seq_len: int = 100):
        super().__init__()
        
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.pos_encoding = RelativePositionalEncoding(embed_dim, max_size=15)

    def forward(self, x, h: int = 5, w: int = 5):
        """
        Args:
            x: Patch embeddings [B, num_patches, embed_dim]
            h, w: Spatial dimensions for positional encoding
        Returns:
            Encoded features [B, num_patches, embed_dim]
        """
        seq_len = x.shape[1]
        
        # Add positional encoding
        x = self.pos_encoding(x, h, w)
        x = self.dropout(x)
        
        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x)
        
        return self.norm(x)


class GlobalAvgPool(nn.Module):
    """
    Global average pooling that works on sequences.
    Returns [B, embed_dim] from [B, seq_len, embed_dim]
    """
    def forward(self, x):
        return x.mean(dim=1)


class CLSToken(nn.Module):
    """
    Adds a learnable CLS token that aggregates information from all patches.
    """
    def __init__(self, embed_dim: int, dropout: float = 0.1):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        
        nn.init.xavier_uniform_(self.cls_token)

    def forward(self, x):
        """
        Args:
            x: [B, seq_len, embed_dim]
        Returns:
            x with CLS token prepended [B, seq_len+1, embed_dim]
        """
        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        return self.dropout(x)
