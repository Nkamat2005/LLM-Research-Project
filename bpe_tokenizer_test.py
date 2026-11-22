import tiktoken  # openai tiktoken library for tokenization

with open("data/the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

    # initalizing the tokenizer using tiktoken library.
    tokenizer = tiktoken.get_encoding("gpt2")

    #converting the words into tokensIds using tiktoken library.
    enc_text=tokenizer.encode(raw_text)

print("Length of dataset in tokens: ", len(enc_text))

enc_sample = enc_text[:50] 

# creating the context and desired output for the first 4 tokens.
context_size = 4
x = enc_sample[:context_size]
y = enc_sample[1:context_size+1]
print(f"x: {x}")
print(f"y:      {y}")

# creating the context and desired output for the first 4 tokens.
for i in range(1,context_size+1):
    context = enc_sample[:i]
    desired = enc_sample[i]
    print(tokenizer.decode(context), "--->", tokenizer.decode([desired]))
