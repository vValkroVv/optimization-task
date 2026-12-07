# RACE

### Paper

Title: `RACE: Large-scale ReAding Comprehension Dataset From Examinations`

Abstract: https://arxiv.org/abs/1704.04683

RACE is a large-scale reading comprehension dataset with more than 28,000 passages
and nearly 100,000 questions. The dataset is collected from English examinations
in China, which are designed for middle school and high school students. The dataset
can be served as the training and test sets for machine comprehension.

Homepage: https://www.cs.cmu.edu/~glai1/data/race/


### Citation

```
@inproceedings{lai-etal-2017-race,
    title = "{RACE}: Large-scale {R}e{A}ding Comprehension Dataset From Examinations",
    author = "Lai, Guokun  and
      Xie, Qizhe  and
      Liu, Hanxiao  and
      Yang, Yiming  and
      Hovy, Eduard",
    editor = "Palmer, Martha  and
      Hwa, Rebecca  and
      Riedel, Sebastian",
    booktitle = "Proceedings of the 2017 Conference on Empirical Methods in Natural Language Processing",
    month = sep,
    year = "2017",
    address = "Copenhagen, Denmark",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/D17-1082",
    doi = "10.18653/v1/D17-1082",
    pages = "785--794"
}
```

### Groups and Tasks

#### Groups

* Not part of a group yet.

#### Tasks

* `race`
* `race_middle`, `race_high` (group `race_mh`): every question of the RACE-M / RACE-H test set is a separate document (1436 / 3498), loaded from `ehovy/race`. The prompt is the article followed by up to 5 other questions of the same article with their answers and then the target question:
  `Article: ...\n\nQ: ...\nA: ...\n\nQ: <target>\nA:`. Options are scored by log-likelihood, `acc_norm` corresponds to the length-normalized perplexity evaluation of DeepSeek LLM (5-shot RACE-Middle / RACE-High, demonstrations from the same passage) and the Brown et al. setup used by LLaMA. Run these tasks with `num_fewshot: 0`: the demonstrations are already built into the prompt, and the "5-shot" of DeepSeek LLM refers to these same-passage demonstrations. A non-zero `num_fewshot` would prepend whole other articles from the train split and break the comparison with the reference numbers. Fill-in-the-blank questions (`...  _  .`) are kept as is in the `Q: ...\nA: ...` format, as in the DeepSeek LLM prompt; only the legacy `race` task fills the blank with the answer. Reference values (`acc_norm`, middle / high): deepseek-llm-7b-base 63.2 / 46.5, Llama-2-7b 60.7 / 45.8 (DeepSeek LLM, Table 5); LLaMA-7B 61.1 / 46.9 (LLaMA, Table 6).

### Checklist

For adding novel benchmarks/datasets to the library:
* [ ] Is the task an existing benchmark in the literature?
  * [ ] Have you referenced the original paper that introduced the task?
  * [ ] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?


If other tasks on this dataset are already supported:
* [ ] Is the "Main" variant of this task clearly denoted?
* [ ] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [ ] Have you noted which, if any, published evaluation setups are matched by this variant?

### Changelog

- `race` v3.0: fixed how fill-in-the-blank sub-questions are rendered in the context (upstream PR #3716).
- `race_middle`, `race_high` v1.0: added.
