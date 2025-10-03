# Data Schema

## posts.csv
- post_id: str
- subreddit: str
- title: str
- selftext: str
- created_utc: int (unix seconds)
- num_comments: int
- score: int
- upvote_ratio: float
- link_flair_text: str | null
- is_self: bool
- over_18: bool
- stickied: bool
- permalink: str
- url: str | null
- author_hash: str (sha256 anonymized)

## comments_raw.parquet (after crawl, before clean)
- comment_id: str
- post_id: str
- parent_id: str
- body: str
- created_utc: int
- score: int
- depth: int
- is_submitter: bool
- controversiality: int
- edited: bool|int
- distinguished: str|null
- permalink: str
- author_hash: str

## comments.parquet (after clean)
- comment_id, post_id, parent_id
- body_clean: str
- created_utc, score, depth
- author_hash

## labels_to_annotate.csv
- comment_id, post_id, body_clean, created_utc, score
- label: empty (to be filled manually)

## labels_labeled.csv
- comment_id, post_id, body_clean, created_utc, score
- label ∈ {support, oppose, neutral}

## preds.parquet (after inference)
- comment_id, post_id, body_clean, created_utc, score
- pred_label ∈ {support, oppose, neutral}
- pred_proba: float ∈ [0,1]