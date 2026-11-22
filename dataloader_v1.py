import torch
import tiktoken

from torch.utils.data import DataLoader
from GPTDatasetV1 import GPTDatasetV1

def create_dataloader_V1(text,batch_size=4,max_length=256,stride=128,shuffle=True,drop_last=True,num_workers=0):
    """
    Create a DataLoader for the GPTDatasetV1.

    Args:
        text (str): The input text to be tokenized and used for training.
        batch_size (int): The number of samples per batch.
        max_length (int): The maximum length of each input sequence.
        stride (int): The stride for the sliding window approach.
        shuffle (bool): Whether to shuffle the dataset.
        drop_last (bool): Whether to drop the last incomplete batch.
        num_workers (int): The number of subprocesses to use for data loading."""
    
    # Initialize the tokenizer using tiktoken library.
    tokenizer = tiktoken.get_encoding("gpt2")

    # Create the GPTDatasetV1 instance.
    dataset = GPTDatasetV1(text, tokenizer, max_length, stride)

    # Create the DataLoader for the dataset.
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)

    return dataloader

with open("data/the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

    print("Pytorch version:", torch.__version__)
    dataloader = create_dataloader_V1(raw_text, batch_size=1, max_length=4, stride=1, shuffle=False)
    data_iter = iter(dataloader)
    first_batch = next(data_iter)
    print("First batch input_ids:", first_batch)
