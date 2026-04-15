from dataclasses import dataclass
import tiktoken

import torch
import torch.nn as nn
from torch.nn import functional as F

from model import GPT2

num_return_sequences = 5
max_length = 30

model = GPT2.from_pretrained('gpt2')
model.eval()

# prefix tokens
encoding = tiktoken.get_encoding('gpt2')
tokens = encoding.encode("Hello, I'm a Language Model,")
print(tokens)
tokens = torch.tensor(tokens, dtype = torch.long)
x = tokens.unsqueeze(0).repeat(num_return_sequences, 1)

torch.manual_seed(42)
while x.size(1) < max_length:
    with torch.no_grad():
        logits, loss = model(x)                   # (B, T, vocab_size)
        # logits at the last position
        logits = logits[:, -1, :]

        probabilities = F.softmax(logits, dim = -1)

        topK_probs, topK_indices = torch.topk(probabilities, 50, dim = -1)

        ix = torch.multinomial(topK_probs, 1)
        xcol = torch.gather(topK_indices, -1, ix)
        x = torch.cat((x, xcol), dim = 1)

for i in range(num_return_sequences):
    tokens = x[i, :max_length].tolist()
    decoded = encoding.decode(tokens)
    print(">", decoded)