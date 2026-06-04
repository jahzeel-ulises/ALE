import torch
from torch.utils.data import Dataset
from .tokenizer import get_tokenizer
from typing import Union,List

from .audio import (
    FRAMES_PER_SECOND,
    HOP_LENGTH,
    N_FRAMES,
    N_SAMPLES,
    SAMPLE_RATE,
    log_mel_spectrogram,
    pad_or_trim,
)

def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[torch.IntTensor, torch.LongTensor]:
    """
    Returns the tokenized representation of given input string(s)

    Parameters
    ----------
    texts : Union[str, List[str]]
        An input string or a list of input strings to tokenize

    context_length : int
        The context length to use; all CLIP models use 77 as the context length

    truncate: bool
        Whether to truncate the text in case its encoding is longer than the context length

    Returns
    -------
    A two-dimensional tensor containing the resulting tokens, shape = [number of input strings, context_length].
    We return LongTensor when torch version is <1.8.0, since older index_select requires indices to be long.
    """
    if isinstance(texts, str):
        texts = [texts]
    _tokenizer = get_tokenizer(multilingual = True,language="es")
    sot_token = _tokenizer.encode('<|startoftranscript|>',allowed_special={'<|startoftranscript|>','<|endoftext|>','<|pad|>'})[0]
    eot_token = _tokenizer.encode('<|endoftext|>',allowed_special={'<|startoftranscript|>','<|endoftext|>','<|pad|>'})[0]
    pad_token = _tokenizer.encode('<|pad|>',allowed_special={'<|startoftranscript|>','<|endoftext|>','<|pad|>'})[0]
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
    
    result = torch.full((len(all_tokens), context_length),fill_value=pad_token, dtype=torch.long)
    

    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        result[i, :len(tokens)] = torch.tensor(tokens)

    return result

class AudioDataset(Dataset):
    def __init__(self, files_list, sample_rate=16000, n_mels=80):
        #Lista de audios y sample_rate
        self.file_list = files_list
        self.sample_rate = sample_rate
        self.n_mels = n_mels
    
    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        
        #Hacemos la carga del audio
        mel = log_mel_spectrogram(self.file_list[idx],n_mels=80,padding=N_SAMPLES)
        mel_segment = pad_or_trim(mel,N_FRAMES)

        return mel_segment