
import string

def custom_tokenizer(text):
    punctuation = ".,!?:;"
    
    # remove punctuation
    for p in punctuation:
        text = text.replace(p, "")
    
    # lowercase
    text = text.lower()
    
    # split by whitespace
    tokens = text.split()
    
    return tokens


text = "Hello, World! NLP is amazing."
print(custom_tokenizer(text))

def wordpiece_tokenize(word, vocab):
    tokens = []
    
    for i in range(len(word), 0, -1):
        prefix = word[:i]
        
        if prefix in vocab:
            tokens.append(prefix)
            
            remaining = word[i:]
            
            if remaining == "":
                return tokens
            
            subword = "##" + remaining
            
            if subword in vocab:
                tokens.append(subword)
                return tokens
    
    return ["[UNK]"]


vocab = ["play", "##ing", "##er", "work"]
word = "playing"

print(wordpiece_tokenize(word, vocab))

from collections import defaultdict

corpus = [
    list("low"),
    list("lower"),
    list("newest"),
    list("widest")
]

pair_freq = defaultdict(int)

# count pairs
for word in corpus:
    for i in range(len(word)-1):
        pair = (word[i], word[i+1])
        pair_freq[pair] += 1

print("Pair Frequencies:", dict(pair_freq))

# find most frequent
best_pair = max(pair_freq, key=pair_freq.get)
print("Most Frequent Pair:", best_pair)

# merge
new_corpus = []

for word in corpus:
    new_word = []
    i = 0
    while i < len(word):
        if i < len(word)-1 and (word[i], word[i+1]) == best_pair:
            new_word.append(word[i] + word[i+1])
            i += 2
        else:
            new_word.append(word[i])
            i += 1
    new_corpus.append(new_word)

print("Updated Corpus:", new_corpus)

def sentencepiece_tokenize(text, vocab):
    
    text = " " + text
    tokens = []
    i = 0
    
    while i < len(text):
        match = None
        
        for v in vocab:
            if text.startswith(v, i):
                if match is None or len(v) > len(match):
                    match = v
        
        if match:
            tokens.append(match)
            i += len(match)
        else:
            tokens.append("[UNK]")
            i += 1
    
    return tokens


vocab = [" deep", " learning", " is", "fun"]
text = "deep learning is fun"

print(sentencepiece_tokenize(text, vocab))

import re

def tokenizer_with_positions(text):
    
    tokens = []
    
    for match in re.finditer(r'\b\w+\b', text):
        token = match.group()
        start = match.start()
        end = match.end()
        
        tokens.append((token, start, end))
    
    return tokens


text = "I love NLP"

for token in tokenizer_with_positions(text):
    print(token)

def wordpiece(word, vocab):
    
    for i in range(len(word), 0, -1):
        prefix = word[:i]
        
        if prefix in vocab:
            tokens = [prefix]
            
            remaining = word[i:]
            
            if remaining:
                sub = "##" + remaining
                
                if sub in vocab:
                    tokens.append(sub)
            
            return tokens
    
    return ["[UNK]"]


def bert_tokenizer(text, vocab):
    
    text = text.lower()
    
    words = text.split()
    
    tokens = ["[CLS]"]
    
    for word in words:
        tokens.extend(wordpiece(word, vocab))
    
    tokens.append("[SEP]")
    
    return tokens


vocab = ["play", "##ing", "football"]

text = "Playing football"

print(bert_tokenizer(text, vocab))    