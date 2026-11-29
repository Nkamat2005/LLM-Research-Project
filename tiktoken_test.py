import importlib.metadata
import tiktoken  # openai tiktoken library for tokenization



# Check that the tiktoken version is correct
print("tiktoken version:", importlib.metadata.version("tiktoken"))

# Check that the GPT-2 encoding is available(BPE)
tokenizer = tiktoken.get_encoding("gpt2")
text =   "Hello , world! This is a test of the GPT-2 tokenizer. Let's see how it tokenizes this text."

integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})

print("Tokenized integers:", integers)

# Decode the integers back to strings
strings = tokenizer.decode(integers)
print("Decoded strings:", strings)
