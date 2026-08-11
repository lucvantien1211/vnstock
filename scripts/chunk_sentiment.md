 Text Chunking and Sentiment Score Calculation

## 1. Text Chunking

Transformer-based models can only process a limited number of tokens in a single forward pass. Therefore, long news articles are divided into smaller segments, called **chunks**, before being passed to the sentiment classification model.

### 1.1 Determining the Maximum Input Length

The maximum input length is obtained from the tokenizer:

\[
L_{\max} = \text{tokenizer.model\_max\_length}
\]

Some tokenizers return an invalid, undefined, or extremely large value for `model_max_length`. In such cases, the maximum length is set to 512 tokens:

```python
model_max_len = getattr(tokenizer, "model_max_length", None)

if not model_max_len or model_max_len <= 0 or model_max_len > 1e6:
    model_max_len = 512
```

### 1.2 Determining the Chunk Size

Two positions are reserved for special tokens, such as `[CLS]` and `[SEP]`. Therefore, the maximum number of content tokens in each chunk is calculated as:

\[
L_{\text{chunk}} = L_{\max} - 2
\]

This is implemented as:

```python
chunk_size = max(1, int(model_max_len) - 2)
```

For example, if the model supports a maximum sequence length of 512 tokens:

\[
L_{\text{chunk}} = 512 - 2 = 510
\]

Each chunk can therefore contain up to 510 content tokens.

### 1.3 Splitting a Document into Chunks

The complete text is first converted into token IDs without adding special tokens:

```python
token_ids = tokenizer.encode(text, add_special_tokens=False)
```

The token IDs are then divided into consecutive, non-overlapping chunks:

```python
chunks = [
    token_ids[i:i + chunk_size]
    for i in range(0, len(token_ids), chunk_size)
]
```

For a document containing \(N\) tokens, the number of chunks is:

\[
K = \left\lceil \frac{N}{L_{\text{chunk}}} \right\rceil
\]

For example, a document containing 1,200 tokens with a chunk size of 510 is divided into:

- Chunk 1: 510 tokens
- Chunk 2: 510 tokens
- Chunk 3: 180 tokens

Each chunk is decoded into text and tokenized again so that the tokenizer can add the required special tokens:

```python
ch_text = tokenizer.decode(
    ch,
    clean_up_tokenization_spaces=True
)

enc = tokenizer(
    ch_text,
    truncation=True,
    max_length=model_max_len,
    return_tensors="pt",
    padding=False
)
```

---

## 2. Sentiment Probability Calculation for Each Chunk

For each chunk, the model produces one logit for each sentiment class:

- Positive
- Neutral
- Negative

The logits are converted into probabilities using the Softmax function:

\[
P_{k,c}
=
\frac{\exp(z_{k,c})}
{\sum_{j=1}^{C}\exp(z_{k,j})}
\]

where:

- \(z_{k,c}\) is the logit of sentiment class \(c\) for chunk \(k\);
- \(C=3\) is the number of sentiment classes;
- \(P_{k,c}\) is the probability of class \(c\) for chunk \(k\).

The calculation is implemented as:

```python
with torch.no_grad():
    out = model(**enc)
    probs = torch.softmax(out.logits, dim=-1).cpu().numpy()[0]
```

Each chunk therefore produces a probability vector:

\[
\mathbf{P}_k =
\left[
P_{k,\text{positive}},
P_{k,\text{neutral}},
P_{k,\text{negative}}
\right]
\]

The probabilities satisfy:

\[
P_{k,\text{positive}}
+
P_{k,\text{neutral}}
+
P_{k,\text{negative}}
= 1
\]

The position of each sentiment class in the probability vector is determined from the model's `config.id2label` mapping. Therefore, the code does not assume that a fixed index always represents a particular sentiment class.

---

## 3. Aggregating Predictions Across Chunks

A long document may contain several chunks, with each chunk producing a separate sentiment probability vector. These predictions must be combined to obtain one sentiment result for the entire document.

The default aggregation method is the **token-length-weighted average**.

The weight of chunk \(k\) is defined as its number of content tokens:

\[
w_k = \text{number of tokens in chunk } k
\]

The final probability of sentiment class \(c\) is:

\[
P_c
=
\frac{
\sum_{k=1}^{K} w_k P_{k,c}
}{
\sum_{k=1}^{K} w_k
}
\]

This is implemented as:

```python
weighted = np.average(
    chunk_preds,
    axis=0,
    weights=chunk_weights
)
```

Longer chunks therefore contribute more to the final prediction than shorter chunks.

The final output for each document contains three probabilities:

\[
P_{\text{positive}},
\quad
P_{\text{neutral}},
\quad
P_{\text{negative}}
\]

with:

\[
P_{\text{positive}}
+
P_{\text{neutral}}
+
P_{\text{negative}}
= 1
\]

### Majority-Vote Aggregation

The code also supports a `majority` aggregation method. Under this method, each chunk votes for the sentiment class with the highest probability:

\[
v_k = \arg\max_c P_{k,c}
\]

The final value for each class is the proportion of chunks that voted for that class. However, this output represents vote proportions rather than the model's averaged probabilities.

The weighted aggregation method is generally used in the notebook:

```python
aggregation_method = "weighted"
```

---

## 4. Sentiment Score Calculation

After obtaining the document-level probabilities, a continuous sentiment score is calculated as the difference between the positive and negative probabilities:

\[
S_i
=
P_{i,\text{positive}}
-
P_{i,\text{negative}}
\]

This is implemented as:

```python
df["sentiment_score"] = df["positive"] - df["negative"]
```

The sentiment score lies in the interval:

\[
-1 \leq S_i \leq 1
\]

Its interpretation is:

- \(S_i > 0\): the document is more positive than negative;
- \(S_i < 0\): the document is more negative than positive;
- \(S_i \approx 0\): the positive and negative probabilities are similar.

### Positive Example

Suppose a news article has the following probabilities:

\[
P_{\text{positive}}=0.70,
\quad
P_{\text{neutral}}=0.20,
\quad
P_{\text{negative}}=0.10
\]

The sentiment score is:

\[
S_i = 0.70 - 0.10 = 0.60
\]

The positive score indicates that the article has a strong positive tendency.

### Negative Example

Suppose another article has:

\[
P_{\text{positive}}=0.15,
\quad
P_{\text{neutral}}=0.25,
\quad
P_{\text{negative}}=0.60
\]

The sentiment score is:

\[
S_i = 0.15 - 0.60 = -0.45
\]

The negative score indicates that the article has a negative tendency.

### Role of the Neutral Probability

The neutral probability is not included directly in the sentiment score formula. However, it still affects the score indirectly because the three probabilities must sum to one.

For example, both of the following cases produce a sentiment score of zero:

\[
0.05 - 0.05 = 0
\]

and:

\[
0.45 - 0.45 = 0
\]

However, the first case is strongly neutral, whereas the second case contains similarly strong positive and negative signals. Therefore, the original positive, neutral, and negative probabilities should be retained alongside the sentiment score.

---

## 5. Daily Sentiment Aggregation

Multiple news articles may be published for the same company on the same day. To obtain a daily sentiment feature, the article-level sentiment scores are averaged by date.

If day \(t\) contains \(n_t\) articles, the daily sentiment score is:

\[
S_t^{\text{daily}}
=
\frac{1}{n_t}
\sum_{i=1}^{n_t} S_{t,i}
\]

where:

- \(S_{t,i}\) is the sentiment score of article \(i\) published on day \(t\);
- \(n_t\) is the number of articles published on day \(t\);
- \(S_t^{\text{daily}}\) is the average daily sentiment score.

A possible implementation is:

```python
daily_sentiment = (
    df.groupby(df["Thời gian"].dt.date)
      .agg({"sentiment_score": "mean"})
      .reset_index()
)
```

After the daily sentiment data are merged with stock-market data, dates without news articles may be assigned a sentiment score of zero:

\[
S_t^{\text{daily}} = 0
\]

In this context, zero means that no new sentiment information was available on that date. It does not necessarily mean that the news sentiment was explicitly neutral.

---

## 6. Processing Summary

The complete sentiment-processing workflow is:

```text
Raw news article
    ↓
Tokenization without special tokens
    ↓
Division into non-overlapping token chunks
    ↓
Sentiment probability prediction for each chunk
    ↓
Token-length-weighted aggregation
    ↓
Positive, neutral, and negative document probabilities
    ↓
Sentiment score = positive probability − negative probability
    ↓
Average article-level scores by date
```