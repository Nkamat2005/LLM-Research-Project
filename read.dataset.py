# creating a tokens . 
with open("data/the-verdict.txt","r",encoding="utf-8") as f:
    raw_text = f.read()
    print("Length of dataset in characters: ", len(raw_text))
    print(raw_text[:90])  

    # converting the words into tokens
    import re
    tokens = re.split(r'([,.:;?_!"()\'] |--|\s)', raw_text)
    tokens=[item.strip() for item in tokens if item.strip() ]
    print("Length of dataset in tokens: ", len(tokens))

    # converting the tokens into the tokens id .
    all_tokens = sorted(set(tokens))
    vocab_size = len(all_tokens)
    print("Vocabulary size: ", vocab_size)