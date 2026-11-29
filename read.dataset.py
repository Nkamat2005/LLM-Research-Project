
# creating a tokens.
with open("data/the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
    print("Length of dataset in characters: ", len(raw_text))
    print(raw_text[:90])

    # converting the words into tokens
    import re
    tokens = re.split(r'([,.:;?_!"()]|--|\s)', raw_text)
    tokens = [item.strip() for item in tokens if item.strip()]
    print("Length of dataset in tokens: ", len(tokens))

    # assigning unique IDs to the tokens.
    all_tokens = sorted(set(tokens))
    vocab_size = len(all_tokens)
    print("Vocabulary size: ", vocab_size)
    vocab = {token: integer for integer, token in enumerate(all_tokens)}

# creating an simpleTokenizerV2.

class SimpleTokenizerV2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    # encoding the text into tokens.
    def encode(self, text): 
        tokens = re.split(r'([,.:;?_!"()]|--|\s)', text)

        tokens = [
            item.strip() for item in tokens if item.strip()
            ]
        tokens = [
        item if item in self.str_to_int 
        else "<|unk|>" for item in tokens
        ]
        ids = [self.str_to_int[s] for s in tokens]
        return ids

    # decoding the tokens into text.
    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])

        # Replace spaces before the specified punctuation marks with no space
        text = re.sub(r'\s([,.:;?_!"()])', r'\1', text)
        return text

# creating the object for simpleTokenizerV2 class and testing the encode method.

tokenizer = SimpleTokenizerV2(vocab)
text = """It's the last he painted , you know," Mrs.Gisburn said with pardonable pride."""
ids = tokenizer.encode(text)
print(ids)
print(tokenizer.decode(ids))  # to check if the decode method is working properly or not.

"""text = "Hello, do you like tea?"  # to check if the words which is not in the vocabulary are handled properly or not.
print(tokenizer.encode(text))"""

# to modify the encode method to handle the words which is not in the vocabulary.

all_tokens = sorted(list(set(tokens)))
all_tokens.extend(["<|endoftext|>", "<|unk|>"])  # adding the special tokens to the vocabulary.

vocab = {token: integer for integer, token in enumerate(all_tokens)}
tokenizer = SimpleTokenizerV2(vocab)

# to check if the tokens which are not listed are handle properly or not.
text1 = "Hello, do you like tea?"
text2 = "In the sunlight terraces of the palace."
text = "<|endoftext|> ".join((text1, text2))

print(text)
tokenizer.encode(text)
tokenizer.decode(tokenizer.encode(text))


len(vocab.items()) # checking the length of the vocabulary after adding the special tokens.
for i, item in enumerate(vocab.items()):
    print(item)
    if i>=50:
        break   
    

