# creating token embedding .
import torch

from dataloader_v1 import create_dataloader_V1

input_ids = torch.tensor([2,3,5,1])
vocab_size = 6
output_dim = 3
torch.manual_seed(123)  # for reproducibility
# creating the embedding layer with vocab_size and output_dim.
embedding_layer = torch.nn.Embedding(vocab_size, output_dim) 
print("Embedding layer weights before training:\n", embedding_layer.weight)

# token embedding
# Read dataset
with open("data/the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
vocab_size = 50257
output_dim = 256
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
max_length = 4
dataloader=create_dataloader_V1(
   raw_text,batch_size=8,max_length=max_length,
    stride=max_length,shuffle=False
)
data_iter=iter(dataloader)
inputs, targets=next(data_iter)
print("token IDs:\n", inputs)
print("\nInput shape:", inputs.shape)  

token_embeddings = token_embedding_layer(inputs)
print("\nToken embeddings shape:", token_embeddings.shape)

#positional embedding
context_length=max_length
positional_embedding_layer = torch.nn.Embedding(context_length, output_dim)
position_embeddings=positional_embedding_layer(torch.arange(max_length))
print("\nPosition embeddings shape:", position_embeddings.shape)
torch.Size([4, 256])

 #input embeddings
 
input_embeddings = token_embeddings + position_embeddings
print("\nInput embeddings shape:", input_embeddings.shape)
