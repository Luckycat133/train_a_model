"""Past-only repeated-n-gram unlikelihood, disabled unless explicitly weighted.

At logit position t, x[t] is already visible and y[t] is the next token.
For ngram N, match the current last N-1 input tokens to a previously completed
N-gram prefix; its historical last token is a negative unless it is the gold.
All special IDs0..3 reset the candidate history; ignored targets add no loss.
Return SUM of per-position mean negative losses, matching summed CE and the
runner's effective-token gradient normalization across accumulated batches.
This is a local teacher-forced candidate heuristic, not a semantic judge or
an implementation of sequence-level sampled unlikelihood from the paper.
"""
from __future__ import annotations
import math
import re
DEFAULT_REPETITION_WEIGHT=0.0
DEFAULT_REPETITION_NGRAM=4
DEFAULT_REPETITION_WINDOW=64
EOS_TOKEN=3
IGNORE_INDEX=-100
SPECIAL_TOKENS=(0,1,2,3)

# Same character inventory as scripts/classical_eval/panels.py. Do not strip
# punctuation or normalize text before matching: we still need exact n-grams.
_HAN = re.compile(
    r"[〇\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\U00020000-\U0002a6df\U0002a700-\U0002ee5f\U0002f800-\U0002fa1f"
    r"\U00030000-\U0003347f]"
)

def repetition_defaults():
    return dict(repetition_weight=0.0,repetition_ngram=4,repetition_window=64)

def validate_repetition_config(weight,ngram,window):
    if isinstance(weight,bool):raise ValueError('repetition_weight must be finite non-negative')
    weight=float(weight)
    if not math.isfinite(weight):raise ValueError('repetition_weight must be finite')
    if weight<0:raise ValueError('repetition_weight must be non-negative')
    if type(ngram) is not int or ngram<1:raise ValueError('repetition_ngram must be a positive integer')
    if type(window) is not int or window<1:raise ValueError('repetition_window must be a positive integer')
    return weight,ngram,window

def repetition_han_ids(vocab, *, scope, weight, ngram):
    """Resolve the optional filter once, from the verified character vocabulary."""
    if scope == 'all':
        return None
    if scope != 'han_content':
        raise ValueError('repetition_scope must be all or han_content')
    if not weight > 0 or ngram < 3:
        raise ValueError('han_content requires positive repetition_weight and repetition_ngram >= 3')
    ids = frozenset(i for char, i in vocab.items() if i > 3 and _HAN.fullmatch(char))
    if not ids:
        raise ValueError('han_content requires Han characters in the vocabulary')
    return ids


def repetition_candidates(input_ids,target_ids,*,ngram,window,han_ids=None):
    """Return (batch,position,unique negative,position candidate count) tuples.

    Window counts historical tail positions: t-window < j <= t. The history
    never includes a token after t; gold exclusion uses only the current label.
    No full-vocabulary mask is constructed to generate candidates. The stage
    runner supplies the CPU copies from its data window to avoid a CUDA readback.
    Optional han_ids requires at least two Han tokens in the current prefix
    and counts only distinct Han negatives in the per-position denominator.
    """
    validate_repetition_config(0,ngram,window)
    if input_ids.ndim!=2 or target_ids.shape!=input_ids.shape:raise ValueError('matching B,T token arrays required')
    xs=input_ids.detach().cpu().tolist();ys=target_ids.detach().cpu().tolist();pairs=[]
    for b,(seq,targets) in enumerate(zip(xs,ys)):
        history={};start=0
        for t,token in enumerate(seq):
            if token<=3:
                history.clear();start=t+1;continue
            if t-start+1>=ngram:
                prefix=tuple(seq[t-ngram+1:t]) if ngram>1 else ()
                history.setdefault(prefix,{})[token]=t
            if targets[t]<=3 or t-start+1<ngram-1:continue
            prefix=tuple(seq[t-ngram+2:t+1]) if ngram>1 else ()
            negatives=sorted(c for c,last in history.get(prefix,{}).items() if t-window<last<=t and c!=targets[t] and c>3)
            if negatives and han_ids is not None:
                if sum(c in han_ids for c in prefix) < 2:
                    continue
                negatives = [c for c in negatives if c in han_ids]
            pairs.extend((b,t,c,len(negatives)) for c in negatives)
    return pairs

def repetition_loss(logits,input_ids,target_ids,*,ngram,window,han_ids=None):
    import torch

    if logits.ndim!=3 or logits.shape[:2]!=input_ids.shape:raise ValueError('logits B,T,V must match inputs')
    pairs=repetition_candidates(input_ids,target_ids,ngram=ngram,window=window,han_ids=han_ids)
    if not pairs:return logits.reshape(-1)[0].float()*0
    # Candidate rows are emitted in batch/position order. Group them before
    # transfer, without synchronizing a device-side unique or bounds check.
    positions, triples = [], []
    for batch, time, candidate, count in pairs:
        if candidate >= logits.size(-1):
            raise ValueError('candidate outside vocabulary')
        pos = batch * logits.size(1) + time
        if not positions or positions[-1] != pos:
            positions.append(pos)
        triples.append((len(positions) - 1, candidate, count))
    indices = torch.tensor(positions, device=logits.device, dtype=torch.long)
    row, token, counts = torch.tensor(triples, device=logits.device, dtype=torch.long).unbind(1)
    selected = logits.flatten(0, 1).index_select(0, indices).float()

    # -log(1-p) saturates and loses its gradient if p rounds to 1. Split off
    # one maximum per selected row. Only that token can exceed probability 1/2.
    # For it, use softplus(logit - logsumexp(other logits)). For the rest,
    # log1p retains small probabilities even when 1-p would round to 1.
    maximum, argmax = selected.max(dim=1, keepdim=True)
    shifted = selected - maximum.detach()
    top = shifted.gather(1, argmax).squeeze(1)
    mask = torch.arange(logits.size(-1), device=logits.device) == argmax
    rest = shifted.masked_fill(mask, -torch.inf).logsumexp(-1)
    peak_loss = torch.nn.functional.softplus(top - rest)
    is_peak = token == argmax.squeeze(1)[row]
    logp = shifted[row, token] - torch.logaddexp(top, rest)[row]
    # Mask BEFORE log1p so the unused branch also has a finite backward pass.
    other_loss = -torch.log1p(-logp.masked_fill(is_peak, -torch.inf).exp())
    return (torch.where(is_peak, peak_loss[row], other_loss) / counts).sum()
