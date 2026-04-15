import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

'''
PARAMETERS (according to discussion)
1. n -> max number of tokens                -> block_size
2. d -> embedding dimensions                -> n_embed
3. d_k -> dim of key and query vectors      -> 
4. l -> number of layers                    -> n_layer
5. h -> number of heads                     -> n_head
6. d_l -> MLP upscaling dimension           -> n_mlp
7. vocab_size -> #tokens in vocab           -> vocab_size
'''

@dataclass
class GPT2config:
    block_size: int = 1024             # max number of tokens permitted (context window)
    vocab_size: int = 50257            # vocabulary size
    n_layer: int = 12                  # total number of layers
    n_head: int = 12                   # number of heads in a single attention block
    n_embed: int = 768                 # embedding dimension
    n_mlp: int  = 4 * n_embed          # upscaling dimension of MLP

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        # Ensures embedding dimension is divisible by number of heads
        # Each head gets equal size of embedding
        assert config.n_embed % config.n_head == 0

        # Instead of 3 separate layers for Q, K, V, we concatenate it in a single linear layer

        # key, value, query projections for all the heads of an attention block, but in a batch
        self.c_attn = nn.Linear(config.n_embed, 3 * config.n_embed)                   # params: in_features, out_features, bias = True
        # output projection
        self.c_proj = nn.Linear(config.n_embed, config.n_embed)

        self.n_head = config.n_head
        self.n_embed = config.n_embed

        # register_buffer used to store non-trainable parameters
        # lower triangular matrix mask of dim block_size
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                            .view(1, 1, config.block_size, config.block_size))
        
    def forward(self, x):
        B, T, C = x.size()              # batch size, sequence length, embedding dimension (should be equal to n_embed)

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embed, dim = 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)         # (batch size, num_heads, sequence_length, head_size)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)         # (batch size, num_heads, sequence_length, head_size)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)         # (batch size, num_heads, sequence_length, head_size)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim = -1)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.c_proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embed, config.n_mlp)                 # fully connected layer 1 (upscaling) 
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(config.n_mlp, config.n_embed)               # fully connected layer 2 (downscaling)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embed)                # First Layer Normalization
        self.attn = CausalSelfAttention(config)                 
        self.ln_2 = nn.LayerNorm(config.n_embed)        # Second Layer Normalization
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x
    
class GPT2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embed),                          # token_embeddings
            wpe = nn.Embedding(config.block_size, config.n_embed),                          # position_encoding
            h = nn.ModuleList(Block(config) for _ in range(config.n_layer)),                # represents the transformer block, standard representation as hf transformers
            ln_f = nn.LayerNorm(config.n_embed),                                            # The final linear layer
        )) 

        self.lm_head = nn.Linear(config.n_embed, config.vocab_size, bias = False)

    def forward(self, idx, targets = None):
        B, T = idx.size()                                                                   # Batch size, sequence length
        assert T <= self.config.block_size, f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"
        
        # token and posisition embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)                       # shape (T)
        pos_emb = self.transformer.wpe(pos)                                                 # position embeddings of shape (T, n_embd)
        tok_emb = self.transformer.wte(idx)                                                 # token embeddings of shape (B, T, n_embd)
        x = tok_emb + pos_emb

        # blocks of the transformer
        for block in self.transformer.h:
            x = block(x)

        # final layernorm and classifier
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)                                                            # (B, T, vocab_size)
        loss = None

        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
    
    @classmethod
    def from_pretrained(cls, model_type):
        """Loads pretrained GPT-2 model weights from huggingface"""
        
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embed=768),                # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embed=1024),               # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embed=1280),               # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embed=1600),               # 1558M params
        }[model_type]
        
        config_args['vocab_size'] = 50257
        config_args['block_size'] = 1024
        
        config = GPT2config(**config_args)
        model = GPT2(config)
        
        state_dictionary = model.state_dict()
        sd_keys = state_dictionary.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')]               # discard this mask / buffer, not a param

        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        
        # the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == state_dictionary[k].shape
                with torch.no_grad():
                    state_dictionary[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == state_dictionary[k].shape
                with torch.no_grad():
                    state_dictionary[k].copy_(sd_hf[k])

        return model