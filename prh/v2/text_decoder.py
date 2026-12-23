"""Text decoder."""
def decode_tokens(tokens):
    if isinstance(tokens,str): return tokens
    return " ".join(tokens)
