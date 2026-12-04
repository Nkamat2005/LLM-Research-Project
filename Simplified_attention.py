import torch
# creating token embedding .
inputs = torch.tensor(
    [[0.43,0.15,0.89],
     [0.55,0.87,0.66],
     [0.57,0.85,0.64],
     [0.22,0.58,0.33],
     [0.77,0.25,0.10],
     [0.05,0.80,0.55]]
)
# calculating attention scores using dot product of input embeddings.
attention_scores = inputs @ inputs.T
print("Attention scores:\n", attention_scores)

# applying softmax to attention scores to get attention weights.
attention_weights = torch.softmax(attention_scores, dim=-1)
print("\nAttention weights:\n", attention_weights)

# calculating context vectors by multiplying attention weights with input embeddings.
all_context_vecs = attention_weights @ inputs
print("\nAll context vectors:\n", all_context_vecs)