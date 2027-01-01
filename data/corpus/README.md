# HotpotQA demo corpus

The corpus is a bounded sample of the HotpotQA distractor training split, accessed through the [Hugging Face dataset service](https://huggingface.co/datasets/hotpotqa/hotpot_qa). HotpotQA and the processed Wikipedia corpus are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the [original project](https://github.com/hotpotqa/hotpot) and [corpus notice](https://hotpotqa.github.io/).

The importer normalizes whitespace and groups sentences into chunks of at most 1,800 characters. Each chunk includes a link to its Wikipedia article. The adapted corpus is distributed under CC BY-SA 4.0. The original 240 paragraphs are preserved. The expansion adds complete supporting-title groups from training questions until 700 distinct titles are present. `hotpot_questions.jsonl` records the included questions and their supporting chunk IDs. Answers are not included.

HotpotQA is by Zhilin Yang and colleagues, *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*, EMNLP 2018.

From `backend`, `python -m app.rag.import_hotpot --expand-supported 700` extends the existing corpus. The selected rows depend on the upstream dataset revision. Run `python -m app.rag.precompute` to embed missing chunks through the gateway. The command reuses the verified existing vector prefix and resumes from `backend/.cache/precompute.npz` after interruption. This incurs live model usage and requires project approval for more than 20 inputs. The manifest records the model, dimensions and corpus hash.
